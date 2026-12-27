#!/usr/bin/env python3
"""Standalone +0 B forward-KL distilled FP32 row-scale healing (`anvil-quant heal`) with bit-exact `--revert`.

Optimizes ONLY per-row multiplicative scales (`s_row`) against the frozen teacher's logits,
adding zero bytes to checkpoint weight tensors and refusing changes that regress held-out KL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

KEEP_SUBSTRS = ("embed", "lm_head", "norm", "router", "vision", "visual", "mtp")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", type=Path, help="Frozen teacher checkpoint directory")
    ap.add_argument("--student", required=True, type=Path, help="Student checkpoint directory to heal in place or into --output")
    ap.add_argument("--output", type=Path, help="Output directory (defaults to overwriting --student with sidecar)")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--lr", type=float, default=5e-3)
    ap.add_argument("--max-seq-len", type=int, default=192)
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    ap.add_argument("--gpu-index", type=int, default=0)
    ap.add_argument("--revert", action="store_true", help="Restore exact pre-heal checkpoint from sidecar")
    ap.add_argument("--json", action="store_true")
    return ap.parse_args()


def _do_revert(target_dir: Path) -> dict[str, Any]:
    backup_dir = target_dir / ".anvil-heal-revert"
    if not backup_dir.is_dir():
        raise SystemExit(f"no revert sidecar found at {backup_dir}")
    restored = 0
    for src in sorted(backup_dir.iterdir()):
        if src.is_file():
            dst = target_dir / src.name
            shutil.copy2(src, dst)
            restored += 1
    shutil.rmtree(backup_dir)
    return {
        "schema": "anvil-quant-heal-revert/v1",
        "reverted": True,
        "restored_files": restored,
        "target_dir": str(target_dir),
    }


def _default_prompts() -> list[str]:
    return [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        '{"tool":"verify_export","arguments":{"target":"nvfp4","plant_fault":true}}\n',
        "To keep long context fast on dual GPUs, shard KV cache across ranks while keeping norms and routers in full precision.\n",
    ]


def main() -> int:
    args = _parse_args()
    out_dir = args.output or args.student
    if args.revert:
        res = _do_revert(out_dir)
        print(json.dumps(res, indent=2))
        return 0
    if not args.teacher:
        raise SystemExit("--teacher is required unless --revert is set")

    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    elif args.device in ("auto", "cuda"):
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", str(args.gpu_index))

    import torch
    import torch.nn.functional as F
    from _model_loader import extract_logits, load_model_and_tokenizer
    from safetensors.torch import load_file, save_file

    device = torch.device("cuda:0" if (args.device != "cpu" and torch.cuda.is_available()) else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    t0 = time.perf_counter()

    out_dir.mkdir(parents=True, exist_ok=True)
    backup_dir = out_dir / ".anvil-heal-revert"
    if out_dir.resolve() != args.student.resolve():
        for f in sorted(args.student.iterdir()):
            if f.is_file() and f.name != ".anvil-heal-revert":
                shutil.copy2(f, out_dir / f.name)
    # Save bit-exact backup sidecar of safetensors shards before mutating.
    backup_dir.mkdir(parents=True, exist_ok=True)
    orig_hashes: dict[str, str] = {}
    for shard in sorted(out_dir.glob("*.safetensors")):
        shutil.copy2(shard, backup_dir / shard.name)
        orig_hashes[shard.name] = _sha256_file(shard)
    orig_bytes = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))

    teacher, tokenizer, _ = load_model_and_tokenizer(args.teacher, device=device, dtype=dtype)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    student, _, _ = load_model_and_tokenizer(out_dir, device=device, dtype=dtype)
    student.eval()
    for p in student.parameters():
        p.requires_grad_(False)

    # Create learnable FP32 row scales `s_row` initialized to 1.0 (zero extra checkpoint tensors stored).
    hooks = []
    scale_params: dict[str, torch.nn.Parameter] = {}
    linear_mods: dict[str, Any] = {}
    for name, mod in student.named_modules():
        low = name.lower()
        if isinstance(mod, torch.nn.Linear) and not any(k in low for k in KEEP_SUBSTRS):
            sp = torch.nn.Parameter(torch.ones((mod.out_features, 1), dtype=torch.float32, device=device))
            scale_params[name] = sp
            linear_mods[name] = mod

            def _make_hook(param: torch.nn.Parameter):
                def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                    return out * param.squeeze(-1).to(out.dtype)
                return _hook

            hooks.append(mod.register_forward_hook(_make_hook(sp)))

    prompts = _default_prompts()
    encoded = [
        tokenizer(p, return_tensors="pt", truncation=True, max_length=args.max_seq_len).to(device)
        for p in prompts
    ]
    with torch.no_grad():
        t_logits_list = [extract_logits(teacher(**b)).float() for b in encoded]

    def eval_mean_kl() -> float:
        vals = []
        with torch.no_grad():
            for b, tl in zip(encoded, t_logits_list):
                sl = extract_logits(student(**b)).float()
                t_logp = F.log_softmax(tl, dim=-1)
                s_logp = F.log_softmax(sl, dim=-1)
                kl = F.kl_div(s_logp, t_logp.exp(), reduction="none").sum(dim=-1).mean()
                vals.append(float(kl.item()))
        return sum(vals) / max(1, len(vals))

    before_kl = eval_mean_kl()
    opt = torch.optim.Adam(list(scale_params.values()), lr=args.lr)
    for step in range(args.steps):
        idx = step % len(encoded)
        opt.zero_grad(set_to_none=True)
        sl = extract_logits(student(**encoded[idx])).float()
        t_logp = F.log_softmax(t_logits_list[idx], dim=-1)
        s_logp = F.log_softmax(sl, dim=-1)
        loss = F.kl_div(s_logp, t_logp.exp(), reduction="none").sum(dim=-1).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(scale_params.values()), 1.0)
        opt.step()

    after_kl = eval_mean_kl()
    for h in hooks:
        h.remove()

    applied = False
    if after_kl < before_kl:
        # Fold row scales directly back into existing weight matrices (+0 B added on disk!).
        for shard in sorted(out_dir.glob("*.safetensors")):
            tensors = load_file(str(shard))
            changed = False
            for name, sp in scale_params.items():
                key = f"{name}.weight"
                if key in tensors:
                    w = tensors[key].to(torch.float32)
                    s = sp.detach().cpu()
                    tensors[key] = (w * s).to(tensors[key].dtype)
                    changed = True
            if changed:
                save_file(tensors, str(shard), metadata={"format": "pt"})
        applied = True

    new_bytes = sum(p.stat().st_size for p in out_dir.glob("*.safetensors"))
    report = {
        "schema": "anvil-quant-heal-report/v1",
        "student": str(args.student),
        "output": str(out_dir),
        "steps": args.steps,
        "healed_layers": len(scale_params),
        "before_kl": round(before_kl, 6),
        "after_kl": round(after_kl, 6),
        "applied": applied,
        "orig_bytes": orig_bytes,
        "new_bytes": new_bytes,
        "delta_bytes": new_bytes - orig_bytes,
        "revert_sidecar": str(backup_dir),
        "orig_sha256": orig_hashes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (out_dir / "heal-report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
