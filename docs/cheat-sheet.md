# Pocket Cheat Sheet — Symptom → Command

Keep this page open while quantizing. Every command runs offline with `\$0` API spend.

## Quick Setup (NAS + Hugging Face)

| Goal | Command |
| --- | --- |
| Save NAS / archive roots once (outside Git) | `anvil-quant config init --archive-root <path> --staging-dir <dir>` |
| List models already cached on NAS | `anvil-quant models list --search <name>` |
| Fetch (checks NAS first, else Hugging Face) | `anvil-quant models fetch org/model --dest ./models/base` |
| Stage local folder without a `SHA256SUMS` file | `anvil-quant stage apply --source ./src --dest ./base --auto-hash` |
| Find which GPU is free (`0 MiB` allocated) | `anvil-quant gpu doctor` |

## Symptom → Fix Table

| Symptom | Most Likely Cause | Exact Command | Pass Threshold |
| --- | --- | --- | --- |
| Not sure what `--target-bpw` fits my GPU | Guessing BPW by hand | `anvil-quant auto --input ./base --output ./out --fit-vram 12 --context 32768 --heal --gpu-index 1` | Feasible BPW printed + `GOOD`/`EXCELLENT` |
| Model stuck repeating phrases (`loop=YES`) | Low-bit collapse or 1–2 fragile layers | `anvil-quant eval --teacher ./base --student ./out --bisect-top-k 5 --out bisect.json` | `loop=no` and `ppl_dlt < 1.5` |
| Prose looks okay, code or JSON tool calls break | Category-specific drift hidden by average KLD | `anvil-quant compare --explain ./out/eval-report.json` | `code_kl < 0.05`, `json_kl < 0.05` |
| Need to repair a `CAUTION` / `DEGRADED` run fast | High-outlier projection layers quantized too hard | Re-run with `--heal` (or `--extra-keep <layer>`) | Grade improves to `GOOD`/`EXCELLENT` |
| `4-bit` landed at `5.6` or `6.7` effective BPW | Unquantized BF16 embeddings, norms & group scales | Normal! Check `anvil-quant explain target-bpw` | Smaller model = higher kept-layer floor |
| `target-bpw` clamped above what I asked for | Hit `--min-bits 3` floor | Watch for the `clamped safely` note, or test `--min-bits 2` carefully | `hit_floor` explained clearly |
| Want to spot-check real answers by eye | Static 64-token snippet isn't enough | `anvil-quant chat --model ./out --compare-teacher ./base --device cuda --gpu-index 1` | Coherent code/JSON matching teacher |
| `tcgen05` rejected on workstation Blackwell | SM120 uses `mma.sync`, not datacenter `tcgen05` | `anvil-quant recipe validate <recipe.toml>` | `resolved_isa=MmaSync`, `valid=true` |
| Unsure what a metric means offline | Jargon in report | `anvil-quant explain <term>` (`kld`, `sqnr`, `kurtosis`, `dcp`) | Plain-English summary + analogy |

## Grade Decision Rule

| Grade | Typical `mean_kl` | Next Step |
| --- | --- | --- |
| `EXCELLENT` | `< 0.02` | Pack with `--format packed`, test with `chat`, or lower `--target-bpw` by `0.5`. |
| `GOOD` | `0.02 – 0.15` | Spot-check real prompts with `anvil-quant chat --compare-teacher`. |
| `CAUTION` | `0.15 – 1.0` | Run `--heal` or `--bisect-top-k 5` → `--extra-keep <layer>`. |
| `DEGRADED` | `1.0 – 5.0` or loop | Do not serve. Switch to `--method hadamard` and raise `--target-bpw`. |
| `COLLAPSED` | `>= 5.0` | Unusable. Keep `--min-bits 3` and raise `--target-bpw` / `--fit-vram`. |
