# PRD-006 — True Resumable Runs, Honest GGUF `Q4_0` & Visual HTML Reports

**Target release:** `v0.2.0`
**Status:** Implemented & Verified

## Problem Statement

1. `auto` only wrote `run.json` after Step 5 completed, and `runs resume <id>` only checked `plan_signature` without actually resuming missing or failed stages.
2. `export`, `verify-export`, and `bench` did not update `run.json`, leaving `card --run` with incomplete export/runtime sections.
3. `export --target gguf --bits 4 --execute` silently wrote `model-Q8_0.gguf` because the native writer only supported `Q8_0`/`F16`.
4. Native exporters accumulated every raw shard in RAM simultaneously instead of streaming shard-by-shard.
5. `verify-export` proved only the internal Python decoder, with no optional hook to smoke-verify an actual serving endpoint, and no shareable offline HTML report existed.

## Requirements

- **Stage-by-stage checkpointing & true resume (`commands/auto_flow.rs`):** Persist `run.json` before Step 1 and update it after every stage with measured `elapsed_secs`. `runs resume <id> --execute` skips verified completed stages and runs only missing/incomplete stages.
- **Run ledger linkage (`--run-id` / `--runs-dir`):** Support optional `--run-id` and `--runs-dir` on `export`, `verify-export`, and `bench` so `card --run` and `report --run` reflect export format, exported path, verification metrics, and live endpoint checks.
- **Honest native GGUF `Q4_0` & fail-closed bit check (`export_model.py`, `verify_exports.py`):**
  - Implement true GGML `Q4_0` (`ggml_type = 2`, `18` bytes per 32-weight block: `fp16` scale + 16 packed bytes where low nibble = `0..15` and high nibble = `16..31`, offset `+8`) for `--bits 4`, `Q8_0` for `--bits 8`, and `F16` for `--bits 16`.
  - Fail closed with an actionable message for unsupported native bit-widths (`2`, `3`, `5`, `6` without `--external`).
  - Free each shard dictionary before loading the next in native exporters to avoid double-buffering full checkpoint RAM.
- **Optional live runtime smoke hook (`verify_exports.py`):** Add `--runtime-url` and `--runtime-model` to run a deterministic OpenAI-compatible check against `127.0.0.1` and record `"runtime_verified": true|false`.
- **Self-contained offline HTML reports (`crates/quant-core/src/report.rs`, `anvil-quant report --run <id> --out report.html`):** Render zero-CDN HTML containing summary metrics, inline SVG category KLD bar chart, tested/pending checks, and provenance JSON.

## Acceptance Criteria

- Deleting `eval-report.json` (or marking `eval` pending) on a saved run and invoking `runs resume <id> --execute` skips `calibrate`/`allocate`/`quantize` and completes `eval`.
- `export --target gguf --bits 4 --execute` emits `model-Q4_0.gguf`; `verify-export --target gguf` decodes all `272` tensors cleanly (`passed: true`); `--bits 3` without `--external` fails closed.
- Python unit tests cover `Q4_0` roundtrip accuracy, unsupported GGUF bit rejection, and `verify-export` empty-dir rejection.
- `anvil-quant report --run <id>` produces valid self-contained HTML with zero external assets and zero local paths.
