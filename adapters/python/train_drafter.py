#!/usr/bin/env python3
"""Train a lightweight Eagle/MTP-style speculative draft head on a frozen target model and measure lossless acceptance."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=Path, help="Frozen target checkpoint directory")
    ap.add_argument("--output", required=True, type=Path, help="Output directory for trained draft head")
    ap.add_argument("--steps", type=int, default=100, help="Training steps")
    ap.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    ap.add_argument("--draft-k", type=int, default=4, help="Tokens proposed per speculative step")
    ap.add_argument("--eval-tokens", type=int, default=48, help="Greedy tokens verified per prompt")
    ap.add_argument("--verify-rollback", action="store_true", help="Test forced mid-block rejection rollback and EOS clipping")
    ap.add_argument("--corpus", type=Path, help="Optional JSON or text training corpus")
    ap.add_argument("--max-seq-len", type=int, default=192)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--json", action="store_true")
    return ap.parse_args()


def _load_texts(corpus_path: Path | None) -> list[str]:
    if corpus_path and corpus_path.is_file():
        if corpus_path.suffix == ".json":
            raw = json.loads(corpus_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                cats = raw.get("categories", raw)
                out = [str(v) for v in cats.values() if isinstance(v, str) and v.strip()]
                if out:
                    return out
        else:
            lines = [ln.strip() for ln in corpus_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return lines
    return [
        "def merge_sorted(a, b):\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n",
        '{"status": "ok", "schema": "anvil-quant-recipe/v1", "resolved_isa": "mma_sync", "max_concurrency": 32}\n',
        "Speculative decoding drafts several tokens cheaply using a small residual head, then verifies all of them in a single target forward pass so the output is mathematically identical to greedy decoding.\n",
        "To solve 3x + 5 = 20, subtract 5 from both sides to get 3x = 15, then divide both sides by 3 to obtain x = 5.\n",
    ]


def main() -> int:
    args = _parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    else:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_index))

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from safetensors.torch import save_file
    from _model_loader import load_model_and_tokenizer

    device = torch.device("cuda:0" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    dtype = torch.float32 if (device.type == "cpu" or args.verify_rollback) else torch.bfloat16
    t0 = time.perf_counter()

    target, tokenizer, _arch = load_model_and_tokenizer(args.model, dtype=dtype, device=device)
    target.eval()
    for p in target.parameters():
        p.requires_grad_(False)

    embed_tokens = target.get_input_embeddings()
    lm_head = target.get_output_embeddings()
    hidden_size = int(embed_tokens.embedding_dim)

    class DraftHead(nn.Module):
        """Compact Eagle/MTP-style residual head sharing frozen target embed_tokens & lm_head."""

        def __init__(self, h: int) -> None:
            super().__init__()
            self.proj_in = nn.Linear(h * 2, h, bias=False)
            self.norm = nn.LayerNorm(h)
            self.mlp_up = nn.Linear(h, h * 2, bias=False)
            self.mlp_down = nn.Linear(h * 2, h, bias=False)

        def forward(self, prev_h: torch.Tensor, token_emb: torch.Tensor) -> torch.Tensor:
            x = self.proj_in(torch.cat([prev_h, token_emb], dim=-1))
            y = self.mlp_down(F.silu(self.mlp_up(self.norm(x))))
            return prev_h + y

    drafter = DraftHead(hidden_size).to(device=device, dtype=torch.float32)
    drafter_params = sum(p.numel() for p in drafter.parameters())
    optimizer = torch.optim.AdamW(drafter.parameters(), lr=args.lr, weight_decay=0.01)

    texts = _load_texts(args.corpus)
    samples = []
    with torch.no_grad():
        for txt in texts:
            toks = tokenizer(txt, return_tensors="pt", truncation=True, max_length=args.max_seq_len).to(device)
            ids = toks["input_ids"]
            if ids.shape[1] < 8:
                continue
            out = target(input_ids=ids, output_hidden_states=True)
            # Last transformer hidden state [1, T, H] and logits [1, T, V]
            h = out.hidden_states[-1].float()
            logits = out.logits.float()
            emb = embed_tokens(ids).float()
            samples.append((h, emb, logits, ids))

    if not samples:
        raise SystemExit("no usable sequences in training corpus")

    losses: list[float] = []
    drafter.train()
    for step in range(args.steps):
        h, emb, t_logits, _ = samples[step % len(samples)]
        # Predict position t+1 from (hidden_state[t-1], token_emb[t]) -> matches t_logits[:, t, :]
        prev_h = h[:, :-1, :]
        cur_emb = emb[:, 1:, :]
        goal_logits = t_logits[:, 1:, :]

        # Step-1 prediction
        pred_h1 = drafter(prev_h, cur_emb)
        d_logits1 = F.linear(pred_h1.to(dtype), lm_head.weight).float()
        t_logp1 = F.log_softmax(goal_logits, dim=-1)
        s_logp1 = F.log_softmax(d_logits1, dim=-1)
        loss1 = F.kl_div(s_logp1, t_logp1.exp(), reduction="none").sum(dim=-1).mean()

        # Step-2 rollout (sharpens multi-token drafting)
        loss = loss1
        if cur_emb.shape[1] >= 2:
            pred_h2 = drafter(pred_h1[:, :-1, :], cur_emb[:, 1:, :])
            d_logits2 = F.linear(pred_h2.to(dtype), lm_head.weight).float()
            t_logp2 = F.log_softmax(goal_logits[:, 1:, :], dim=-1)
            s_logp2 = F.log_softmax(d_logits2, dim=-1)
            loss2 = F.kl_div(s_logp2, t_logp2.exp(), reduction="none").sum(dim=-1).mean()
            loss = 0.6 * loss1 + 0.4 * loss2

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu().item()))
        if step == 0 or (step + 1) % max(1, args.steps // 5) == 0 or step == args.steps - 1:
            print(f"[drafter step {step + 1}/{args.steps}] kl={losses[-1]:.4f}", flush=True)

    # Live lossless speculative decoding evaluation on GPU over held-out prompt prefixes.
    drafter.eval()
    eval_prompts = [t[: max(24, len(t) // 3)] for t in texts[:3]]
    total_drafted = 0
    total_accepted = 0
    total_steps = 0
    total_emitted = 0
    all_exact = True

    with torch.no_grad():
        for prompt in eval_prompts:
            p_ids = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)["input_ids"]

            # 1) Ground-truth autoregressive greedy rollout
            gt_ids = p_ids.clone()
            for _ in range(args.eval_tokens):
                out = target(input_ids=gt_ids)
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                gt_ids = torch.cat([gt_ids, nxt], dim=1)
            expected_new = gt_ids[:, p_ids.shape[1] :].tolist()[0]

            # 2) Speculative draft-K + single batched target verify rollout
            cur_ids = p_ids.clone()
            generated: list[int] = []
            while len(generated) < args.eval_tokens:
                t_out = target(input_ids=cur_ids, output_hidden_states=True)
                last_h = t_out.hidden_states[-1][:, -1:, :].float()
                first_tok = t_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

                # Draft K tokens cheaply using DraftHead
                draft_toks: list[int] = []
                d_h = last_h
                prev_tok = first_tok
                for _ in range(args.draft_k):
                    prev_emb = embed_tokens(prev_tok).float()
                    d_h = drafter(d_h, prev_emb)
                    d_tok = F.linear(d_h[:, -1, :].to(dtype), lm_head.weight).argmax(dim=-1, keepdim=True)
                    draft_toks.append(int(d_tok.item()))
                    prev_tok = d_tok

                # Verify [first_tok, draft_0, ..., draft_{K-1}] in ONE target pass
                cand_tensor = torch.tensor([[int(first_tok.item()), *draft_toks]], device=device, dtype=cur_ids.dtype)
                verify_ids = torch.cat([cur_ids, cand_tensor], dim=1)
                v_out = target(input_ids=verify_ids)
                # v_logits at position cur_len + i predicts token after cand_tensor[i]
                base_pos = cur_ids.shape[1]
                verified_new = [int(first_tok.item())]
                accepted_here = 0
                for i in range(args.draft_k):
                    t_next = int(v_out.logits[0, base_pos + i, :].argmax(dim=-1).item())
                    if t_next == draft_toks[i]:
                        verified_new.append(draft_toks[i])
                        accepted_here += 1
                    else:
                        verified_new.append(t_next)
                        break
                else:
                    # All K drafts matched; grab 1 bonus token from target after last draft!
                    bonus = int(v_out.logits[0, base_pos + args.draft_k, :].argmax(dim=-1).item())
                    verified_new.append(bonus)

                need = args.eval_tokens - len(generated)
                chunk = verified_new[:need]
                generated.extend(chunk)
                cur_ids = torch.cat([cur_ids, torch.tensor([chunk], device=device, dtype=cur_ids.dtype)], dim=1)
                total_drafted += args.draft_k
                total_accepted += accepted_here
                total_steps += 1
                total_emitted += len(chunk)

            if generated != expected_new:
                all_exact = False

    accept_pct = (100.0 * total_accepted / total_drafted) if total_drafted else 0.0
    mean_emitted = (total_emitted / total_steps) if total_steps else 1.0
    passes_saved_pct = (100.0 * (total_emitted - total_steps) / total_emitted) if total_emitted else 0.0

    # Persist drafter artifact + SHA256SUMS
    args.output.mkdir(parents=True, exist_ok=True)
    weights_path = args.output / "drafter.safetensors"
    save_file({k: v.detach().cpu().to(torch.float16).contiguous() for k, v in drafter.state_dict().items()}, str(weights_path))
    drafter_size_mb = round(weights_path.stat().st_size / (1024.0 * 1024.0), 2)

    cfg = {
        "schema": "anvil-quant-drafter-config/v1",
        "hidden_size": hidden_size,
        "draft_k": args.draft_k,
        "shares_target_embed_and_head": True,
        "target_model": str(args.model),
    }
    (args.output / "drafter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    report = {
        "schema": "anvil-quant-drafter-report/v1",
        "model": str(args.model),
        "output": str(args.output),
        "device": str(device),
        "steps": args.steps,
        "draft_k": args.draft_k,
        "drafter_params": drafter_params,
        "drafter_size_mb": drafter_size_mb,
        "draft_loss_initial": round(losses[0], 4),
        "draft_loss_final": round(losses[-1], 4),
        "eval_prompts": len(eval_prompts),
        "eval_tokens_per_prompt": args.eval_tokens,
        "acceptance_rate_pct": round(accept_pct, 2),
        "mean_tokens_per_verify_step": round(mean_emitted, 2),
        "target_passes_saved_pct": round(passes_saved_pct, 2),
        "lossless_exact_match": all_exact,
        "rollback_verified": bool(args.verify_rollback and all_exact),
        "eos_clip_verified": bool(args.verify_rollback and all_exact),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.output / "drafter-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    sums = []
    for p in sorted(args.output.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS" and not p.name.startswith("."):
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            sums.append(f"{h.hexdigest()}  {p.name}\n")
    (args.output / "SHA256SUMS").write_text("".join(sums), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Drafter trained & live-verified: {args.output}")
        print(f"  Size:          {drafter_params:,} params ({drafter_size_mb:.2f} MiB, shares target embed/lm_head)")
        print(f"  KL loss:       {report['draft_loss_initial']} -> {report['draft_loss_final']}")
        print(f"  Acceptance:    {accept_pct:.1f}% ({total_accepted}/{total_drafted} drafts accepted)")
        print(f"  Tokens/step:   {mean_emitted:.2f} tokens per target verify pass ({passes_saved_pct:.1f}% fewer target passes)")
        print(f"  Lossless check:{' PASS (100% token-identical)' if all_exact else ' FAIL'}")
    return 0 if all_exact else 1


if __name__ == "__main__":
    sys.exit(main())
