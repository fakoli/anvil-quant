# Python Adapters

Thin Python (`>= 3.12`) wrappers invoked automatically by `anvil-quant` (`auto`, `calibrate`, `eval`) or directly by operators.

- `calibrate_sensitivity.py` — one-shot activation-weighted layer sensitivity calibrator (output-relative `NMSE`) emitting `anvil-quant-sensitivity/v1` JSON for `anvil-quant allocate`.
- `eval_kld.py` — offline category-sliced logit KLD, perplexity, top-1/top-5 token-flip rate, 4-gram repetition-loop detector, and `--bisect-top-k` layer KLD attribution debugger. Defaults to `--device auto` (CUDA when available, CPU fallback; pass `--device cpu` to mask CUDA before importing PyTorch).
- `ignition_export.py` — renders an `ignition export` command from a TOML recipe and source/output paths (dry-run by default; `--execute` opts into running).
- `bvt_ptq_job.py` — emits a structured layer-by-layer PTQ calibration and Hessian job manifest JSON.
- `qad_cloud_packet.py` — emits a turnkey `8x H100` cloud QAD/OPD job packet JSON and shell template with an explicit USD budget cap and checksum verification steps.
