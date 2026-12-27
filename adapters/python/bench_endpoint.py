#!/usr/bin/env python3
"""Stdlib-only local serving endpoint qualification ($0 API spend): tool calls, coding, reasoning, and concurrency."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ALGO_PROMPT = """Write a self-contained Python 3 module implementing:

```python
def shortest_path_with_vouchers(
    n: int,
    edges: list[tuple[int, int, int]],
    src: int,
    dst: int,
    k: int,
) -> tuple[int, list[int]] | None:
```

Specification:
- Directed graph with vertices `0..n-1`. Each edge `(u, v, w)` has non-negative integer weight `w >= 0`.
- You may use up to `k` vouchers (`k >= 0`). Each voucher replaces an edge cost `w` with `w // 2` (at most one per traversal).
- Return `(min_cost, path)` achieving minimum cost; tie-break by lexicographically smallest vertex sequence `path`.
- Return `None` if unreachable. Handle `src == dst`, `k == 0`, parallel edges, and zero-weight cycles.

Output ONLY a single fenced `python` code block using the standard library.
"""

ALGO_TEST_HARNESS = r'''
import json, unittest
{code}
class TestVouchers(unittest.TestCase):
    def check(self, n, edges, src, dst, k, expected):
        got = shortest_path_with_vouchers(n, edges, src, dst, k)
        if expected is None:
            self.assertIsNone(got)
        else:
            self.assertIsNotNone(got)
            self.assertEqual((int(got[0]), list(got[1])), expected)
    def test_01_src_eq_dst(self): self.check(3, [(0, 1, 5)], 1, 1, 2, (0, [1]))
    def test_02_unreachable(self): self.check(4, [(0, 1, 2), (2, 3, 1)], 0, 3, 5, None)
    def test_03_one_voucher(self): self.check(3, [(0, 1, 7), (1, 2, 7)], 0, 2, 1, (10, [0, 1, 2]))
    def test_04_two_vouchers(self): self.check(3, [(0, 1, 7), (1, 2, 7)], 0, 2, 2, (6, [0, 1, 2]))
    def test_05_parallel(self): self.check(2, [(0, 1, 20), (0, 1, 9), (0, 1, 12)], 0, 1, 1, (4, [0, 1]))
    def test_06_lex_tie(self): self.check(3, [(0, 2, 6), (0, 1, 3), (1, 2, 3)], 0, 2, 0, (6, [0, 1, 2]))
    def test_07_zero_cycle(self): self.check(4, [(0, 1, 0), (1, 0, 0), (1, 2, 0), (2, 3, 5)], 0, 3, 1, (2, [0, 1, 2, 3]))
    def test_08_alloc(self): self.check(4, [(0, 1, 2), (1, 2, 100), (2, 3, 2), (0, 3, 60)], 0, 3, 1, (54, [0, 1, 2, 3]))
res = unittest.TextTestRunner(verbosity=0).run(unittest.defaultTestLoader.loadTestsFromTestCase(TestVouchers))
print("UNITTEST_JSON:" + json.dumps({"tests_run": res.testsRun, "passed": res.testsRun - len(res.failures) - len(res.errors)}))
'''

REASONING_PROBLEMS = [
    {
        "id": "crt",
        "prompt": (
            "Find the smallest positive integer n satisfying:\n"
            "- n ≡ 3 (mod 7)\n- n ≡ 5 (mod 11)\n- n ≡ 9 (mod 13)\n- n ≡ 2 (mod 17)\n\n"
            "End your response with exactly one line: `FINAL_ANSWER: <integer>`"
        ),
        "expected": "6275",
    },
    {
        "id": "bitstring_dp",
        "prompt": (
            "How many binary strings of length 18 contain NEITHER `111` NOR `00`?\n\n"
            "End your response with exactly one line: `FINAL_ANSWER: <integer>`"
        ),
        "expected": "265",
    },
    {
        "id": "divisors_sum",
        "prompt": (
            "Let N = 2^4 * 3^3 * 5^2 * 7 = 75600. Compute the sum of all positive divisors d of N "
            "divisible by 6 and NOT divisible by 25.\n\n"
            "End your response with exactly one line: `FINAL_ANSWER: <integer>`"
        ),
        "expected": "56160",
    },
]


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 300,
) -> tuple[int, dict[str, Any], float]:
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw), time.perf_counter() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"raw": raw[:500]}
        return e.code, body, time.perf_counter() - t0


def _run_chat(base_url: str, model: str, prompt: str, max_tokens: int, seed: int = 42, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if extra:
        body.update(extra)
    status, data, wall_s = _http_json(f"{base_url.rstrip('/')}/v1/chat/completions", body)
    if status != 200:
        return {"ok": False, "status": status, "wall_s": round(wall_s, 3), "error": str(data)[:400]}
    choice = data["choices"][0]
    msg = choice.get("message", {})
    comp_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
    return {
        "ok": True,
        "status": status,
        "wall_s": round(wall_s, 3),
        "finish_reason": choice.get("finish_reason"),
        "completion_tokens": comp_toks,
        "e2e_tok_s": round(comp_toks / wall_s, 2) if wall_s > 0 else 0.0,
        "content": msg.get("content") or "",
    }


def _run_unit_tests(code: str) -> dict[str, Any]:
    harness = ALGO_TEST_HARNESS.replace("{code}", code)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(harness)
        path = tf.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=30)
        for line in proc.stdout.splitlines():
            if line.startswith("UNITTEST_JSON:"):
                return json.loads(line[len("UNITTEST_JSON:") :])
        return {"passed": 0, "tests_run": 0, "error": (proc.stderr or proc.stdout)[-300:]}
    finally:
        Path(path).unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--model", required=True, help="Model alias served by the endpoint")
    ap.add_argument("--label", default="endpoint")
    ap.add_argument("--test-anthropic", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Run tool-call + single reasoning check only")
    ap.add_argument("--stability", action="store_true", help="Run T=0 repeatability, short-prompt collapse, and loop checks")
    ap.add_argument("--concurrency", default="", help="Comma-separated concurrency levels, e.g. 1,4,8")
    ap.add_argument("--only-concurrency", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    res: dict[str, Any] = {"schema": "anvil-quant-bench/v1", "label": args.label, "base_url": args.base_url, "model": args.model}

    if not args.only_concurrency:
        # Tool call check
        tb = {
            "model": args.model,
            "messages": [{"role": "user", "content": "Check GPU memory on node-a using get_gpu_mem."}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_gpu_mem",
                    "description": "Get free GPU memory in MiB.",
                    "parameters": {"type": "object", "properties": {"host": {"type": "string"}}, "required": ["host"]},
                },
            }],
            "tool_choice": "auto",
            "max_tokens": 256,
            "reasoning_effort": "low",
        }
        st, data, dt = _http_json(f"{args.base_url.rstrip('/')}/v1/chat/completions", tb, timeout=120)
        tcs = (data.get("choices", [{}])[0].get("message", {}).get("tool_calls") or []) if st == 200 else []
        res["tool_smoke"] = {"ok": bool(tcs and tcs[0].get("function", {}).get("name") == "get_gpu_mem"), "status": st, "wall_s": round(dt, 3)}

        if args.test_anthropic:
            ab = {"model": args.model, "max_tokens": 64, "messages": [{"role": "user", "content": "Reply with: READY"}]}
            st, data, dt = _http_json(
                f"{args.base_url.rstrip('/')}/v1/messages",
                ab,
                headers={"anthropic-version": "2023-06-01"},
                timeout=120,
            )
            res["anthropic_smoke"] = {"ok": st == 200 and "content" in data, "status": st, "wall_s": round(dt, 3)}

        if not args.quick:
            algo = _run_chat(args.base_url, args.model, ALGO_PROMPT, max_tokens=8192, extra={"reasoning_effort": "low"})
            if algo["ok"]:
                m = re.search(r"```(?:python|py)?\s*\n(.*?)```", algo["content"], re.DOTALL | re.IGNORECASE)
                algo["unit_tests"] = _run_unit_tests(m.group(1) if m else algo["content"])
                algo.pop("content", None)
            res["coding_algo"] = algo

        probs = REASONING_PROBLEMS[:1] if args.quick else REASONING_PROBLEMS
        r_rows = []
        for p in probs:
            r = _run_chat(args.base_url, args.model, p["prompt"], max_tokens=8192, extra={"reasoning_effort": "high"})
            ans = None
            if r["ok"]:
                m = re.search(r"FINAL_ANSWER:\s*(\d+)", r["content"])
                ans = m.group(1) if m else None
                r.pop("content", None)
            r_rows.append({"id": p["id"], "expected": p["expected"], "got": ans, "correct": ans == p["expected"], **r})
        res["reasoning"] = r_rows

    if args.stability:
        stab_extra = {"temperature": 0.0, "reasoning_effort": "none"}
        det_a = _run_chat(args.base_url, args.model, "Reply with the exact word: ANVIL", max_tokens=128, seed=7, extra=stab_extra)
        if not det_a.get("ok") and det_a.get("status") == 400:
            stab_extra = {"temperature": 0.0, "reasoning_effort": "low"}
            det_a = _run_chat(args.base_url, args.model, "Reply with the exact word: ANVIL", max_tokens=256, seed=7, extra=stab_extra)
        det_b = _run_chat(args.base_url, args.model, "Reply with the exact word: ANVIL", max_tokens=256, seed=7, extra=stab_extra)
        hi_probe = _run_chat(args.base_url, args.model, "Hi", max_tokens=256, seed=1, extra=stab_extra)
        rep_ok = det_a.get("ok") and det_b.get("ok") and det_a.get("content", "").strip() == det_b.get("content", "").strip()
        hi_text = hi_probe.get("content", "")
        hi_words = hi_text.split()
        loop_flag = False
        if len(hi_words) >= 8:
            ng = [tuple(hi_words[i : i + 4]) for i in range(len(hi_words) - 3)]
            loop_flag = (1.0 - len(set(ng)) / len(ng)) >= 0.35
        res["stability"] = {
            "t0_repeatable": bool(rep_ok),
            "t0_sample_a": det_a.get("content", "").strip()[:60],
            "t0_sample_b": det_b.get("content", "").strip()[:60],
            "short_prompt_ok": bool(hi_probe.get("ok") and hi_text.strip() and not loop_flag),
            "short_prompt_loop": loop_flag,
        }

    if args.concurrency.strip():
        levels = [int(x) for x in args.concurrency.split(",") if x.strip()]
        prompt = "Output a JSON array of 20 Linux server hardening items with keys id, title, command."
        effort = "none"
        probe = _run_chat(args.base_url, args.model, "Reply OK.", 16, 1, {"reasoning_effort": "none"})
        if not probe["ok"] and probe.get("status") == 400:
            effort = "low"
        c_rows = []
        for c in levels:
            t0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
                outs = [f.result() for f in [ex.submit(_run_chat, args.base_url, args.model, prompt, 512, 100 + i, {"reasoning_effort": effort}) for i in range(c)]]
            wall_s = time.perf_counter() - t0
            ok_n = sum(1 for o in outs if o["ok"])
            toks = sum(o.get("completion_tokens", 0) for o in outs if o["ok"])
            c_rows.append({
                "concurrency": c,
                "reasoning_effort": effort,
                "ok": f"{ok_n}/{c}",
                "wall_s": round(wall_s, 3),
                "aggregate_tok_s": round(toks / wall_s, 2) if wall_s > 0 else 0.0,
            })
        res["concurrency"] = c_rows

    rendered = json.dumps(res, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
    if args.json or not args.out:
        print(rendered, end="")
    else:
        print(f"bench saved: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
