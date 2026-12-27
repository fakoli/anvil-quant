#!/usr/bin/env python3
"""Interactive local prompt smoke-tester and side-by-side Teacher vs. Student chat."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="Local student/model directory")
    parser.add_argument("--compare-teacher", type=Path, help="Optional reference teacher directory")
    parser.add_argument("--prompt", type=str, help="Single prompt (omit for interactive REPL)")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "bfloat16", "float16"),
        default="auto",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--json", action="store_true", help="Emit JSON output in single-prompt mode")
    return parser.parse_args()


def _generate(model: Any, tokenizer: Any, prompt: str, device: Any, max_new_tokens: int) -> dict[str, Any]:
    import torch

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    prompt_len = int(inputs["input_ids"].shape[1])
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    elapsed = time.perf_counter() - t0
    gen_ids = out[0][prompt_len:].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    toks = len(gen_ids)
    return {
        "text": text,
        "new_tokens": toks,
        "elapsed_secs": elapsed,
        "tokens_per_sec": (toks / elapsed) if elapsed > 0 else 0.0,
    }


def main() -> int:
    args = _parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    from _model_loader import load_model_and_tokenizer

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available")

    if args.dtype == "auto":
        load_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    else:
        load_dtype = {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[args.dtype]

    student, tokenizer, _ = load_model_and_tokenizer(args.model, load_dtype, device)

    teacher = None
    if args.compare_teacher:
        teacher, _, _ = load_model_and_tokenizer(args.compare_teacher, load_dtype, device)

    def run_once(raw_prompt: str) -> dict[str, Any]:
        prompt = raw_prompt.replace("\\n", "\n")
        s_res = _generate(student, tokenizer, prompt, device, args.max_new_tokens)
        payload: dict[str, Any] = {
            "prompt": prompt,
            "device": str(device),
            "student": {"model": args.model.name, **s_res},
        }
        if teacher is not None and args.compare_teacher is not None:
            t_res = _generate(teacher, tokenizer, prompt, device, args.max_new_tokens)
            payload["teacher"] = {"model": args.compare_teacher.name, **t_res}
        return payload

    def print_human(res: dict[str, Any]) -> None:
        if "teacher" in res:
            t = res["teacher"]
            print(
                f"\n--- Teacher ({t['model']}, {t['new_tokens']} tok, "
                f"{t['elapsed_secs']:.2f}s, {t['tokens_per_sec']:.1f} tok/s) ---"
            )
            print(t["text"])
        s = res["student"]
        print(
            f"\n--- Student ({s['model']}, {s['new_tokens']} tok, "
            f"{s['elapsed_secs']:.2f}s, {s['tokens_per_sec']:.1f} tok/s) ---"
        )
        print(s["text"])

    if args.prompt is not None:
        res = run_once(args.prompt)
        if args.json:
            print(json.dumps(res, indent=2))
        else:
            print_human(res)
        return 0

    print(f"Loaded {args.model.name} on {device} ({load_dtype}). Type 'quit' or Ctrl-D to exit.")
    while True:
        try:
            line = input("\nprompt> ")
        except EOFError:
            print()
            break
        if line.strip().lower() in ("", "q", "quit", "exit"):
            if line.strip() == "":
                continue
            break
        print_human(run_once(line))
    return 0


if __name__ == "__main__":
    sys.exit(main())
