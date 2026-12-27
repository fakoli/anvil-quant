# AGENTS.md — Anvil Quant

`anvil-quant` is an MIT-licensed hybrid Rust + CUDA + Python toolkit (`fakoli/anvil-quant`) for quantization budgeting, recipe validation, `.safetensors`/`.basalt` inspection, deduplicated staging, offline evaluation, export verification, and SM120 microkernel experiments.

## Conventions

- **Repository hygiene:** Never commit credentials, personal home paths, GPU UUIDs, host-specific paths, tailnet addresses, or `localhost` URLs. Use `127.0.0.1` and `example.test` in docs, examples, and tests.
- **CPU-first default build, GPU-first architecture:** Keep `cargo test --workspace` green without a CUDA toolkit or GPU driver, while routing quantization and evaluation through pluggable backend seams (`QuantBackend`: `cpu`, `cubecl-cpu`, `cubecl-cuda`; `eval_kld.py`: `--device auto|cpu|cuda`). Gate GPU dependencies behind explicit Cargo features (`cuda-driver`, `cubecl-cpu`, `cubecl-cuda`).
- **Busy-GPU safety interlock:** Default `--gpu-index auto` selects an idle GPU (`<= 2 GiB` used) and refuses to stomp live inference GPUs unless the operator explicitly passes `--force-gpu`. Preserve this guard across all GPU-using commands.
- **Blackwell ISA guard:** Workstation Blackwell (SM120) uses `mma.sync`, not datacenter-only `tcgen05` (SM100/SM103). Keep both `recipe::validate_recipe` and `cuda_lab::classify_compute_capability` consistent with this rule.
- **Modular CLI & embedded zero-friction assets:** Keep `crates/cli/src/main.rs` thin (`args.rs` + `commands/*.rs` + `assets.rs` + `diagnostics.rs` + `gpu_guard.rs` + `studio.rs`). Keep Python adapters and the default calibration corpus embedded via `include_str!` (`assets.rs`) so installed binaries work outside the repo checkout.
- **Fail-closed adapters, verifiers, and CAS:** Keep `adapters/python/*.py` stdlib-only (outside optional `torch`/`safetensors` runtime imports) and dry-run by default (`--execute` opt-in). Verifiers must fail closed when `checked_layers == 0` or input paths are missing/empty; native GGUF export must fail closed on unsupported bit-widths without `--external`; generated `card`/`report` artifacts must sanitize local paths to basenames; and tests must never mutate hardlinked CAS blobs (`crates/quant-core/src/cas.rs`) in place.
- **Offline Studio Web UI:** `anvil-quant studio --web` serves a self-contained offline `127.0.0.1` `Operate`-mode UI following `PRODUCT.md` and `DESIGN.md` (zero external fonts/CDNs, verified at desktop `1280×800` and mobile `390×844` with `0` console errors and `0 px` horizontal overflow).

## Verification

```bash
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo test -p anvil-quant-cuda-lab --features cuda-driver   # on CUDA hosts
cargo test -p anvil-quant-cuda-lab --features cubecl-cpu
python3 -m unittest discover -s adapters/python/tests -v
python3 scripts/check_secrets_and_hygiene.py --self-test
python3 scripts/check_secrets_and_hygiene.py --all --with-gitleaks
```
