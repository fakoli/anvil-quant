# Real-World Case Studies

These two reproducible benchmarks show what real quantization tradeoffs look like across a tiny model (`135M`) and a real multi-shard `7B` model—so you can calibrate expectations before spending time on larger runs.

---

## Case Study 1: `SmolLM2-135M-Instruct` — The 2-Bit Cliff & Targeted Layer Repair

**Question:** How low can you push a tiny model, why does effective BPW stay high, and does fixing a single outlier layer really help?

- **Base checkpoint:** `1` shard, `272` BF16 tensors, `134.5M` params (`257 MiB` on disk).
- **Why 4-bit landed at `6.73` eff. BPW:** Kept BF16 embeddings/norms make up `21.1%` of total parameters on a `135M` model—a normal floor that shrinks dramatically on `7B+` models.

| Arm | Method | Bits | Eff. BPW | SQNR | Mean KLD | Flip % | PPL | Grade |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `q8_g64` | `rtn` | 8 | 9.88 | 44.1 dB | 0.00137 | 3.01% | 16.851 | `EXCELLENT` |
| `q4_g64` | `rtn` | 4 | 6.73 | 19.0 dB | 0.34023 | 29.08% | 23.278 | `CAUTION` |
| `q4_hadamard` | `hadamard` | 4 | 6.73 | **20.0 dB** | 0.38005 | 29.51% | **23.034** | `CAUTION` |
| `dp_mix_620` | `rtn` | mix | 6.20 | 12.8 dB | 1.16994 | 53.01% | 50.437 | `DEGRADED` |
| `auto_hadamard_620` | `hadamard` | mix | 6.20 | **14.8 dB** | **1.01996** | **43.84%** | **46.984** | `DEGRADED` |
| `q3_g64` | `rtn` | 3 | 5.94 | 11.6 dB | 2.51921 | 72.35% | 183.509 | `DEGRADED` |
| `q3_hadamard` | `hadamard` | 3 | 5.94 | **13.8 dB** | **2.15283** | **67.48%** | **120.955** | `DEGRADED` |
| `q3_g64_targeted` | `rtn` | 3 | 5.97 | 11.6 dB | 2.39820 | 72.21% | 164.254 | `DEGRADED` |
| `q2_g64` | `rtn` | 2 | 5.15 | 2.8 dB | 13.31452 | 100.00% | 6,466,775 | `COLLAPSED` |

**Lessons learned:**

- **One layer matters:** `--bisect-top-k 5` flagged `model.layers.0.self_attn.o_proj.weight` (`kurtosis=23.02`, only `0.25%` of params). Protecting just that tensor (`+0.03 bpw`) matched the exact predicted drop (`2.519 → 2.398` KLD, `-19.25` PPL points).
- **DP mixed precision rescues 3-bit:** Moving from uniform 3-bit (`5.94 bpw`) to DP mixed precision (`6.20 bpw`) cut KLD by **`53.6%`** and perplexity by **`3.6×`**.
- **2-bit symmetric RTN collapses:** Every single top-1 token flipped (`100%`), which is why `anvil-quant` defaults to `--min-bits 3`.

---

## Case Study 2: `allenai/Olmo-3-1025-7B` — Real Multi-Shard Compression & Hadamard Win

**Question:** How does `anvil-quant` perform on a real `7.30B` multi-shard model (`14G` BF16)?

- **Base checkpoint:** `3` shards, `355` BF16 tensors, `7.30B` params (`14G` on disk; kept layers drop to `11.3%`).
- **Disk savings (`--format packed`):** `14G` → **`4.1G`** (`4,184.5 MiB`, **`3.33×` smaller**), with `model.safetensors.index.json` rewritten cleanly (`579` entries: `224` `.qweight`, `224` `.scales`, `131` kept BF16).

| Arm | Method | Bits | Eff. BPW | SQNR | Mean KLD | p95 KLD | Flip % | PPL (Δ) | `code` KL | Loop | Grade |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `q4_rtn` | `rtn` | 4 | 5.57 | 19.2 dB | 0.02558 | 0.08189 | 7.83% | 10.118 (+0.164) | 0.0144 | no | `GOOD` |
| `q4_hadamard` | `hadamard` | 4 | 5.57 | **20.0 dB** | **0.01955** | **0.06161** | **6.23%** | **10.065 (+0.111)** | **0.0088** | no | **`EXCELLENT`** |
| `q3_hadamard` | `hadamard` | 3 | 4.69 | 13.8 dB | 0.10084 | 0.31641 | 13.19% | 11.149 (+1.195) | 0.0596 | no | `GOOD` |
| `q3_hadamard_asym` | `hadamard-asym` | 3 | 4.91 | 15.3 dB | 0.06007 | 0.21427 | 10.72% | 10.145 (+0.192) | 0.0309 | no | `GOOD` |
| **`q3_gptq`** | **`gptq`** | **3** | **4.91** | **12.5 dB** | **0.00632** | **0.01522** | **2.90%** | **9.979 (+0.025)** | **0.0047** | **no** | **`EXCELLENT`** |
| `auto_hadamard_48` | `hadamard` | mix | 4.80 | 14.1 dB | 0.09350 | 0.30634 | 12.75% | 11.184 (+1.230) | 0.0560 | no | `GOOD` |
| `auto_hadamard_40` | `hadamard` | mix | 4.69 | 13.7 dB | 0.10084 | 0.31641 | 13.19% | 11.149 (+1.195) | 0.0596 | no | `GOOD` |

**Lessons learned:**

- **Hessian error compensation transforms 3-bit:** `q3_gptq` (`4.91` eff. bpw) achieved **`mean_kl = 0.00632`** (`16×` lower than `q3_hadamard` and `3×` lower than `q4_hadamard`!), **`97.1%` #1 word agreement**, **`coding KLD = 0.0047`**, and **PPL delta `+0.025`**, even though raw weight SQNR (`12.5 dB`) looked lower than `q3_hadamard_asym` (`15.3 dB`)—proving output-space preservation beats weight-space fidelity.
- **Hadamard shines when you want pure CPU speed:** At identical `5.57` eff. BPW in ~39 seconds on CPU, switching from `rtn` to `hadamard` upgraded 4-bit from **`GOOD` → `EXCELLENT`** and cut coding KLD by **`38.9%`**.
- **3-bit asymmetric beats symmetric:** `hadamard-asym` unlocked all 8 integer levels instead of 7, cutting 3-bit KLD by **`40.4%`** and coding KLD by **`48.2%`** with zero extra compute time.
- **BPW floor clarity:** Requesting `4.00 bpw` clamped safely at the `4.69 bpw` floor (`--min-bits 3` + kept BF16 layers); `anvil-quant auto` now explicitly prints that floor explanation.

---

## Case Study 3: `Qwen/Qwen3.5-9B` — Multimodal VLM + Linear-Attention Hybrid

- **Base checkpoint:** `4` shards, `760` tensors, `9.65B` params (`Qwen3_5ForConditionalGeneration`, classified automatically as `multimodal_vlm`).
- **Vision tower protection:** `333` vision tensors kept untouched at full precision (`0` quantized).
- **4-bit `hadamard_asym` result:** `eff_bpw=7.76`, `sqnr=21.31 dB`, `mean_kl=0.06941`, `p95_kl=0.24616`, `flip=11.01%`, `ppl=7.137 (+0.231)`, `code_kl=0.0271`, `loop=no`, **`GOOD`**.
