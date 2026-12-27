# Journey Verification Checklist

End-to-end live verification receipt for all 8 user journeys documented in the [User Manual](user-manual.md), executed against a `SmolLM2-135M-Instruct` proxy checkpoint on an isolated second `sm_120` workstation GPU (`--gpu-index 1`, GPU 0 live inference untouched) and `$0` pay-per-token API spend.

- **Workspace tests:** `62/62` passed (`anvil-quant-cli`: `6`, `anvil-quant-core`: `54`, `anvil-quant-cuda-lab`: `2`, `0` warnings).

- **GPU isolation:** All GPU stages ran with `--gpu-index 1`; live serving endpoint on `http://127.0.0.1:8080/health` remained `{"status":"ok"}`.

- **Scratch hygiene:** All temporary experiment outputs were deleted after capturing metrics.

---

## Defects Found & Fixed During Live Verification

1. **Critical — `verify-export` silently passed empty or nonexistent directories (`adapters/python/verify_exports.py`):**
   When `--exported` did not exist or contained zero matching tensors, `checked_layers == 0` produced `noise_e == 0.0`, `weight_sqnr_db: 999.0`, `mean_kl_divergence: 0.0`, and `passed: true`—even with `--plant-fault`. **Fixed:** now fails closed (exit `1`, `passed: false`, `checked_tensors: 0`) if the path is missing, no tensors decode, or zero tensors match teacher shapes. Re-verified live on both missing and empty directories.

2. **UX — `anvil-quant card --run` left KLD / Top-1 / PPL as `pending` (`crates/cli/src/main.rs`):**
   Even when `run.json` recorded `eval_report_path`, `Commands::Card` did not hydrate those three fields. **Fixed:** parses `eval_report_path` when present and populates `mean_kl`, `top1_pct`, and `ppl`. Re-verified live (`2.15283`, `32.52%`, `120.955`).

3. **Workflow Order — Journey 3 `train-qad` vs. `heal` ordering (`docs/user-manual.md`):**
   Running `train-qad --on-policy` (12-step smoke) *after* `heal` overwrote the fitted FP32 row scales with 3-bit STE fake-quant (`1.29443 -> 2.33963`). Running `heal` *after* `train-qad` immediately recovered KLD (`3.34494 -> 2.36511`, internal `4.070097 -> 0.683901`, `delta_bytes: 0`). Updated Journey 3 to place `train-qad` before the final `+0 B` `heal` pass.

4. **Doc Clarity — Journey 4 `--execute` flag (`docs/user-manual.md`):**
   `anvil-quant export` intentionally defaults to dry-run preview unless `--execute` is passed. Added `--execute` explicitly to Journey 4 export examples so copy-pasted commands produce real packed artifacts.

---

## Journey 1 — Design VRAM + KV Layout (`0` VRAM)

- [x] `preflight --seconds 2 --json` — `ok: true`, `os_page_size_bytes: 4096`, `devices_checked: 2`, `flapping_devices: []`, `aer_fatal_delta: 0`, kernel cmdline hints flagged (`pcie_aspm=off`, `pcie_port_pm=off`).

- [x] `gpu probe` & `gpu doctor` — detected 2× `sm_120` GPUs; marked `gpu=0` `BUSY` and recommended `--device cuda --gpu-index 1`.

- [x] `budget` (`543.6B`, `2.60 bpw`, `TP=2`, `DCP=2`, `96 GiB`) — `weights_gib_per_gpu: 85.27`, `kv_headroom_gib_per_gpu: 6.73`, `estimated_kv_tokens: 7,058,615`, `feasible: true`.

- [x] `recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml --json` — `valid: true`, `resolved_isa: "mma_sync"`, `estimated_kv_tokens: 16,140,390`.

- [x] `plan` (header-only `config.json`) — `GQA`, `30` layers, `hadamard_tp_divisible: true`, `legal_tp_sizes: [1, 2, 3, 4, 6, 12]`, `int8` KV headroom `16,043,755` tokens.

- [x] `inspect-safetensors --json` — `file_count: 1`, `tensor_count: 272`, `total_params: 134,515,008`, `BF16: 272`.

- [x] `inspect-basalt --json` (synthetic `BASALTMF` v2 fixture) — `format_version: 2`, `truncated: false`, `model_name: "Synthetic-Test-NVFP4"`, `architecture: "llama"`, `license: "MIT"`.

## Journey 2 — One-Command Quant, Run Ledger, Comparison, Chat & Model Card

- [x] `auto --run-id j2-hadamard-q4 --target-bpw 4.0 --method hadamard --device cuda --gpu-index 1` — inspected `272` tensors, calibrated `210` layers, clamped to `5.94` eff. bpw floor, quantized in `1.10s` (`SQNR 13.76 dB`), evaluated (`mean_kl: 2.152831`, `DEGRADED`), and persisted `run.json` (`calibrate`, `allocate`, `quantize`, `eval`).

- [x] `runs list` & `runs show j2-hadamard-q4` — returned full `anvil-quant-run/v1` JSON with `plan_signature`.

- [x] `runs resume j2-hadamard-q4 --method hadamard` — succeeded (`signature_verified`).

- [x] `runs resume j2-hadamard-q4 --method rtn` — failed closed (exit non-zero, `plan_signature mismatch`).

- [x] `compare --explain` — rendered table, plain-English scorecard, teacher vs. student samples, and next-step guidance.

- [x] `chat --compare-teacher` — side-by-side single-prompt smoke generation (`student: 40.1 tok/s`, `teacher: 97.3 tok/s`).

- [x] `card --run j2-hadamard-q4` — after fix, hydrated live `Mean KLD: 2.15283`, `Top-1 Token Match: 32.52%`, `Perplexity: 120.955`, zero local paths.

- [x] `runs clean j2-hadamard-q4 --keep-work` — succeeded cleanly.

## Journey 3 — Diagnose & Rescue a Broken 3-Bit Quant

- [x] `quantize --bits 3 --method rtn` — `SQNR 11.63 dB`, `eff_bpw: 5.94`.

- [x] `eval --zero-floor --bisect-top-k 3` — `zero_floor_kl: 0.0`, `mean_kl: 2.51200`, `flip: 71.92%`, `ppl: 182.68`; top culprit `model.layers.0.self_attn.o_proj.weight` (`kld_reduction: 0.1169`, `4.65%`).

- [x] `quantize --bits 3 --method hadamard` + `heal` (`25` steps) — internal KL `3.205927 -> 0.313454` (`delta_bytes: -184`); eval dropped to **`mean_kl: 1.29443` (`-48.5%` vs. RTN), `flip: 52.15%`, `ppl: 50.71`**.

- [x] `heal --revert` — restored bit-exact SHA-256 (`ORIG_SHA == REVERT_SHA`).

- [x] `train-qad --on-policy` (12-step smoke on `rtn-3b`) -> `heal` — `0` grad spikes; short 12-step QAD regressed (`2.51200 -> 3.34494`), then post-QAD `heal` recovered (`3.34494 -> 2.36511`, internal `4.070097 -> 0.683901`, `delta_bytes: 0`).

- [x] `compare --explain` — ranked full rescue ladder cleanly side by side.

## Journey 4 — Multi-Target Export, Fault Injection, Staging & Ed25519 Signing

- [x] `export --execute` + `verify-export` (all 6 native targets, `272` checked tensors each):
  - `nvfp4 --calibrated`: `SQNR 21.96 dB`, `mean_kl: 0.246566`, `top1: 84.50%`, `passed: true`.
  - `mxfp8`: `SQNR 32.05 dB`, `mean_kl: 0.023803`, `top1: 95.35%`, `passed: true`.
  - `mxfp4`: `SQNR 19.04 dB`, `mean_kl: 0.722878`, `top1: 63.57%`, `passed: true`.
  - `fp8`: `SQNR 32.15 dB`, `mean_kl: 0.027090`, `top1: 92.25%`, `passed: true`.
  - `compressed-tensors`: `SQNR 19.50 dB`, `mean_kl: 0.588069`, `top1: 66.67%`, `passed: true`.
  - `gguf` (native v3 `Q8_0`): `SQNR 44.84 dB`, `mean_kl: 0.003808`, `top1: 97.67%`, `passed: true`.

- [x] `verify-export` fail-closed negative tests — rejected missing directory (`exit 1`, `checked_tensors: 0`), empty directory (`exit 1`, `checked_tensors: 0`), and `--plant-fault` (`mean_kl: 18.014218`, `passed: false`, `exit 1`).

- [x] `stage plan --auto-hash` — computed `6` SHA-256 digests in memory with zero `SHA256SUMS` file written to source.

- [x] `stage apply --auto-hash` — staged and verified `6/6` files into clean destination.

- [x] `sign keygen` / `sign sign` / `sign verify` — `verified: true` (`anvil-quant-ed25519-sig/v1`).

- [x] 1-byte tampered `SHA256SUMS` check — rejected fail-closed (`signature verification FAILED: SHA256SUMS digest changed after signing`).

## Journey 5 — Custom SM120 GPU Kernel Authoring & Verification

- [x] `kernel list` — listed built-in `int4_dequant_gemv` and `nvfp4_dequant_gemv`.

- [x] `kernel bench --size 65536 --bits 4 --group-size 64 --json` — CPU reference `SQNR 25.13 dB`, `0.193 ms`.

- [x] `kernel new --name custom_int4_gemv --kind int4-gemv` — generated runnable Triton kernel template.

- [x] `kernel verify` on freshly scaffolded `custom_int4_gemv.py` (`sm_120`, `4096x4096`, `group_size=64`) — `accuracy.passed: true`, **`SQNR: 69.89 dB`**, `max_abs_err: 0.004917`, **`44.16 us` vs. `354.07 us` (`8.02x` speedup, `202.2 GB/s`)**.

## Journey 6 — Speculative Drafter Training & Rollback Verification

- [x] `deps list` — confirmed `bvt` and `solospec` pinned at exact commits from `profiles/upstreams.toml`.

- [x] `train-drafter --steps 30 --draft-k 4 --eval-tokens 24 --verify-rollback` (`gpu1`) — `3.8 MB` head, draft loss `16.8816 -> 6.4507`, `target_passes_saved_pct: 59.72%`, **`lossless_exact_match: true`**, **`rollback_verified: true`**, **`eos_clip_verified: true`**.

## Journey 7 — Deterministic Pre-Cloud Frontier Prep

- [x] `calib build --include-fim --include-multilingual` — `7` rows, `262` active tokens, `raw_text_share: 0.584`, `single_doc_right_padded: true`.

- [x] `calib audit` — `ok: true`, `0` ShareAlike / duplicate / 13-gram / repetition rejections.

- [x] `calib trace --max-rows 4 --max-new-tokens 16` (`gpu1`) — wrote `4` verified teacher rollouts to JSONL.

- [x] `calibrate` (`gpu1`) & `allocate --target-bpw 6.5` — achieved `6.499 bpw` (`hit_floor: false`), **`72.94%` error reduction** vs. uniform `3`-bit (`3`-bit: `47`, `4`-bit: `118`, `6`-bit: `45`).

- [x] `recipe validate profiles/examples/tp2-dcp2-540b-bvt3.toml` — `valid: true`, `resolved_isa: "mma_sync"`.

- [x] `packet create` × `4` (`ptq-sub1hr`, `qad-opd`, `localspark`, `solospec`) — `20 KiB` each (`80 KiB` total), all passed `sha256sum -c SHA256SUMS`.

- [x] `job ptq`, `job qad`, `job drafter` — emitted valid JSON manifests (`0.7–1.6 KiB` each).

## Journey 8 — Live Endpoint Stability & Offline Discovery

- [x] `bench --quick --stability --json` (read-only against live `127.0.0.1:8080`) — `275.98 tok/s` e2e, `t0_repeatable: true` (`"ANVIL"`), `short_prompt_ok: true`, `short_prompt_loop: false`, `crt: 6275` (`correct: true`).

- [x] `explain kld --json` & `explain --list` — offline glossary verified (`70` unique terms).

- [x] `config show` & `models list` — resolved configured operator archive roots cleanly outside Git.

- [x] `wizard --step budget --dry-run < /dev/null` — exited `0`, printed repeatable `anvil-quant budget` command.

- [x] `studio --dry-run` — exited `0`, walked all 4 cockpit steps with two-column confirmation plan.
