# Interactive Notebooks

Five self-contained, **100% offline** Jupyter notebooks walk you through model quantization and `anvil-quant` step by step—no GPU, no cloud APIs, and no model downloads required.

## Launch Locally

```bash
uv run --no-project --with jupyter --with matplotlib --with numpy --with safetensors \
  jupyter lab notebooks/
```

## Included Notebooks

| Notebook | What You Will Learn |
| --- | --- |
| [`01-quantization-intuition-and-outliers.ipynb`](01-quantization-intuition-and-outliers.ipynb) | Why outliers crush naive RTN rounding, how MSE-optimal clipping and Randomized Walsh-Hadamard Rotation (`D × H`) rescue 3–4 bit quality, and how to read SQNR, kurtosis, and crest factor. |
| [`02-hands-on-anvil-quant-workflow.ipynb`](02-hands-on-anvil-quant-workflow.ipynb) | Live walkthrough of `budget`, `recipe validate`, `inspect-safetensors`, `quantize` (`rtn`/`clip`/`hadamard` + `packed` size check), per-layer SQNR plots, and `explain`. |
| [`03-reading-scorecards-and-fixing-broken-quants.ipynb`](03-reading-scorecards-and-fixing-broken-quants.ipynb) | Interactive teacher-vs-student KLD visualizer (`EXCELLENT` → `COLLAPSED`), live `compare --explain` Tradeoff Scorecards, and the `--bisect-top-k` / `--extra-keep` repair loop. |
| [`04-fix-a-broken-model-challenge.ipynb`](04-fix-a-broken-model-challenge.ipynb) | Hands-on challenge: diagnose a sabotaged outlier layer, apply `hadamard` + `--extra-keep`, and verify SQNR recovery. |
| [`05-kernels-drafters-and-export-verification.ipynb`](05-kernels-drafters-and-export-verification.ipynb) | Fused vs. unfused kernel bandwidth roofline (`SM120` speedups), speculative decoding tokens/step math + lossless greedy proof, and real `verify-export` quality ladder across 5 native formats. |

> All outputs and charts are pre-executed and saved in each notebook so you can read them directly on GitHub or inside your editor before launching Jupyter.
