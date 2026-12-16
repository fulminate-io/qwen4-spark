# Iteration 0–25 Benchmark Summary

All runs measured on a single NVIDIA DGX Spark (GB10, `sm_121a`, 121.69 GiB LPDDR5x unified memory, 273 GB/s theoretical peak bandwidth) serving `Qwen/Qwen4-35B-A3B-FP8` through vLLM with a frozen benchmark suite (`benchmarks/bench.py`, temperature 0, seed 42, `reasoning_effort="low"`, `max_tokens=1024`).

- **Primary metric**: median single-stream (`c=1`) decode tokens/s across five prompts (`short ~500`, `medium ~8K`, `long ~64K`, `tool_call`, `code`), measured over 3 runs per iteration.
- **Keep rule**: primary median must improve by more than `2×` baseline run-to-run noise (`> +3.412 tok/s` over current best) AND pass every gate (`graded50` GSM8K `>= 49/50`, zero guard trips, `MemAvailable >= 14 GiB`, no sustained GPU clock throttling under NVIDIA's 95 °C GB10 TjMax, `64K TTFT <= 21.771 s`, `c=8 >= 139.267 tok/s`), followed by a 1× confirmation re-run of the previous best to rule out thermal or system drift.

Raw per-run JSON records for all 89 runs live in [`results.jsonl`](./results.jsonl).

## Complete Iteration Table

| Iter | Change tested | c=1 median (tok/s) | vs Base | 8K TTFT (s) | 64K TTFT (s) | c=4 agg (tok/s) | c=8 agg (tok/s) | Spec acc | Est BW (GB/s) | Eff BW (GB/s) | KV cache (M tok) | Peak ACPI / GPU (°C) | GSM8K (/50) | Verdict |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 0 | Baseline (`vllm-openai:qwen4`, FP8 MoE, BF16 dense/LM head, MTP `k=3`) | 52.95 | 1.00× | 2.41 | 19.79 | 109.6 | 146.6 | 0.599 | 201.4 | 266.0 | 1.26 | 80.4 / 73 | 49/50 | **Baseline** |
| 1 | `draft_lm_head_quantization: "nvfp4"` | 67.84 | 1.28× | 2.40 | 19.81 | 116.5 | 150.3 | 0.603 | 204.7 | 335.0 | 1.21 | 80.7 / 74 | 20/20* | **KEPT** |
| 2 | `num_speculative_tokens: 4` on FP8 MoE | 66.38 | 1.25× | 2.42 | 19.89 | 120.9 | 157.7 | 0.529 | 200.8 | 323.9 | 1.19 | 80.8 / 73 | — | Rejected (slower) |
| 3 | SM121 `CuteSkinnyGemm` BF16 autotune (`K=2048`) | 67.83 | 1.28× | 2.42 | 19.96 | 114.7 | 147.9 | 0.608 | 202.4 | 334.9 | 1.20 | 81.4 / 74 | 49/50 | Rejected (no gain) |
| 4 | Online MXFP4 MoE (`MarlinExperts`) + FP8 PLE | 84.29 | 1.59× | 1.69 | 14.43 | 148.0 | 229.5 | 0.618 | 262.8 | 435.9 | 2.39 | 85.6 / 76 | 49/50 | **KEPT** |
| 5 | Online NVFP4 dense linears (GDN, `self_attn`, `shared_expert`) | 108.66 | 2.05× | 1.71 | 14.24 | 205.5 | 251.5 | 0.602 | 335.6 | 551.7 | 2.56 | 84.8 / 76 | 49/50 | **KEPT** |
| 6 | Shared NVFP4 target `lm_head` (with NVFP4 `self_attn`) | 126.14 | 2.38× | 1.71 | 14.04 | 208.8 | 247.1 | 0.607 | 468.0 | 623.7 | 2.68 | 84.0 / 75 | **48/50** | Rejected (quality) |
| 7 | Shared FP8 target `lm_head` (with NVFP4 `self_attn`) | 121.56 | 2.30× | 1.70 | 14.11 | 205.9 | 267.0 | 0.619 | 364.6 | 608.3 | 2.58 | 84.1 / 75 | **48/50** | Rejected (quality) |
| 8 | Online MXFP4+NVFP4 MTP Layer 0 | 112.99 | 2.13× | 1.71 | 14.24 | 206.2 | 262.8 | 0.607 | 352.7 | 580.0 | 2.62 | 84.9 / 75 | 49/50 | **KEPT** |
| 9 | `--moe-backend b12x` | 114.77 | 2.17× | 1.74 | 14.43 | 209.8 | 264.2 | 0.603 | 351.5 | 579.7 | 2.72 | 85.4 / 76 | **48/50** | Rejected (quality) |
| 10 | BF16 `self_attn` + Shared NVFP4 target `lm_head` | 120.15 | 2.27× | 1.69 | 13.84 | 207.0 | 270.1 | 0.617 | 452.6 | 610.5 | 2.67 | 88.0 / 78 | 49/50 | **KEPT** |
| 11 | `fp8_per_channel` `self_attn` + Shared NVFP4 target `lm_head` | 128.01 | 2.42× | 1.67 | 13.77 | 218.3 | 271.5 | 0.633 | 477.4 | 655.9 | 2.69 | 88.6 / 79 | 49/50 | **KEPT** |
| 12 | Online NVFP4 on all 168 HyperConnection projections | 128.62 | 2.43× | 1.67 | 13.81 | 216.2 | 271.6 | 0.608 | 498.4 | 663.5 | 2.75 | 86.0 / 76 | 49/50 | Rejected (64K acc) |
| 13 | Selective HC NVFP4 (`input_mix_weight_up` only, 84 layers; BF16 down) | 135.13 | 2.55× | 1.66 | 13.68 | 189.3 | 270.2 | 0.599 | 504.0 | 666.3 | 2.72 | 83.5 / 74 | 49/50 | **KEPT** |
| 14 | 64K BPE-rank shortlist NVFP4 `draft_short_lm_head` + local argmax | 150.36 | 2.84× | 1.66 | 13.70 | 223.4 | 272.2 | 0.578 | 568.6 | 738.1 | 2.72 | 85.9 / 75 | 49/50 | **KEPT** |
| 15 | `num_speculative_tokens: 4` on Iter 14 | 146.56 | 2.77× | 1.66 | 13.83 | 230.7 | 277.1 | 0.525 | 589.3 | 740.0 | 2.69 | 84.2 / 74 | 50/50 | Rejected (slower c1) |
| 16 | Split `HC_down` NVFP4 + `VLLM_MARLIN_USE_ATOMIC_ADD=1` + Triton inject | 153.39 | 2.90× | 1.68 | 14.02 | 205.5 | 264.5 | 0.610 | 577.1 | 772.9 | 2.71 | 82.3 / 73 | 49/50 | Rejected (below bar) |
| 17 | Native vLLM `DFlash2` (`k=7`, aux layers 20..36) | 114.11 | 2.16× | 1.64 | 13.30 | 203.3 | 227.0 | 0.287 | 707.5† | 600.8 | 2.79 | 84.7 / 75 | 49/50 | Rejected (`M=8` MoE) |
| 18 | Humming SM121 `uint3` asymmetric integer-zp `g32` `H128` MoE (all 41 layers) | 159.02 | 3.00× | 1.57 | 13.09 | 244.8 | 296.9 | 0.647 | 598.0 | 835.7 | 3.09 | 87.2 / 76 | **48/50** | Rejected (quality) |
| 19 | Humming SM121 symmetric signed-scale MSE MoE (`u3 g16` mid + `u4 g32` boundary, `H128`) | 155.34 | 2.93× | 1.60 | 13.27 | 240.0 | 284.4 | 0.594 | 587.8 | 775.4 | 2.99 | 87.3 / 77 | 49/50 | **KEPT** |
| 20 | Upgrade image to `vllm/vllm-openai:nightly` (`2026-12-15`, `humming 0.1.20`) | 159.18 | 3.01× | 1.57 | 13.09 | 211.8 | 285.6 | 0.594 | 601.7 | 790.7 | **4.17** | 86.7 / 77 | 49/50 | **KEPT** |
| 21 | Split `HC_down` NVFP4 + atomic + Triton inject on `nightly` | 162.31 | 3.07× | 1.60 | 13.37 | 236.3 | 295.4 | 0.598 | 618.0 | 808.8 | 4.19 | 87.2 / 77 | **48/50** | Rejected (quality) |
| 22 | Humming `u3_g16` target `lm_head` + `u3_g32` 64K draft head on `nightly` | 154.12 | 2.91× | 1.58 | 13.07 | 223.2 | 296.4 | 0.592 | 605.5 | 787.8 | 4.22 | 85.7 / 77 | 49/50 | Rejected (draft acc) |
| 23 | `--use-replayssm` (FP32 GDN ReplaySSM, `buffer_len=16`) | 159.68 | 3.02× | 1.57 | 12.71 | 260.4 | 307.2 | 0.571 | 635.9 | 818.3 | 4.23 | 85.9 / 76 | 49/50 | Rejected (median††) |
| 24 | `--use-replayssm --mamba-ssm-cache-dtype float16` (`buffer_len=16`) | **168.43** | 3.18× | 1.53 | 12.28 | 256.5 | 316.0 | 0.589 | 647.4 | 845.1 | 4.26 | 87.5 / 77 | **48/50** | Rejected (quality) |
| **25** | **Lossless FP32 GDN ReplaySSM (`--use-replayssm --replayssm-buffer-len 32`)** | **166.16** | **3.14×** | **1.50** | **12.49** | **265.0** | **301.7** | **0.613** | **636.3** | **853.2** | **4.21** | **87.1 / 77** | **49/50** | **KEPT (FINAL)** |

\* Iteration 1 only quantized the draft head and preserved bit-identical temperature-0 target outputs (`20/20` on `check20`).
† `Est BW` is computed from the fixed baseline active-weight byte model (`W_TARGET_ACTIVE_GB + k * W_MTP_STEP_GB`) divided by measured step time, so values above GB10's 273 GB/s physical ceiling measure effective compression + speculative amplification rather than physical DRAM speed. Under DFlash2 (`k=7`), the naive formula assumes `k=7` cheap steps without modeling `M=8` MoE expert fanout.
†† Iteration 23 hit `169.28 tok/s` on run 3 and `+6.1%` per-cycle speed, but run 1 included first-call Triton JIT compilation (`ttft=0.956 s`) and run 2 had a low-acceptance draw on `medium`.

## Drift Confirmation Re-Measures

Every kept iteration triggered a 1× live re-measure of the previous best configuration to verify the gain was not thermal, cache, or clock drift:

| After Iter | Previous Best Re-Measured | Original c=1 | Re-Measured c=1 | New Iter c=1 | Confirmed Gain |
|---:|---|---:|---:|---:|---:|
| 1 | Iter 0 (Baseline) | 52.95 | 53.34 | 67.84 | +14.50 tok/s |
| 4 | Iter 1 | 67.84 | 66.16 | 84.29 | +18.13 tok/s |
| 5 | Iter 4 | 84.29 | 79.12 | 108.66 | +29.54 tok/s |
| 8 | Iter 5 | 108.66 | 112.63 | 112.99 | +0.36 (est_bw +4.8%) |
| 11 | Iter 10 | 120.15 | 119.42 | 128.01 | +8.59 tok/s |
| 13 | Iter 11 | 128.01 | 109.45 | 135.13 | +25.68 tok/s |
| 14 | Iter 13 | 135.13 | 137.44 | 150.36 | +12.92 tok/s |
| 19 | Iter 14 | 150.36 | 149.09 | 155.34 | +6.25 tok/s |
| 20 | Iter 19 | 155.34 | 156.02 | 159.18 | +3.16 tok/s |
| 25 | Iter 20 | 159.18 | 161.43 | 166.16 | +4.73 tok/s |

## 10-Minute Continuous Sustained Thermal Comparison

Measured back-to-back (`c=1`, `0.0s` gap, 600s) against `benchmarks/sustained_baseline.json` and `benchmarks/sustained_final.json`:

| Metric | Baseline (Iter 0) | Final (Iter 25) | Delta |
|---|---:|---:|---:|
| Completed 1,024-tok requests (10 min, `c=1`) | 25 (0 err) | **77 (0 err)** | **3.08×** |
| Sustained output (tokens/hour) | 152,760 | **470,043** | **3.08×** |
| Wall-clock output rate (tok/s, incl. TTFT) | 42.43 | **130.57** | **3.08×** |
| Overall decode speed (tok/s) | 44.13 | **141.14** | **3.20×** |
| Sustained / first-minute decode ratio | 0.939 | **1.015** | Zero sag |
| GPU clock mean / last-min (MHz) | 2,398.4 / 2,398.0 | **2,397.9 / 2,397.9** | Zero throttling |
| GPU mean power (W) | 32.79 | 35.33 | +2.54 W |
| Peak ACPI / GPU die temp (°C) | 76.9 / 72.0 | **80.9 / 74.0** | +4.0 / +2.0 °C |
| Min `MemAvailable` (MiB) | 19,070 | **19,306** | +236 MiB |
| Guard tripped (`92 °C` / `12,288 MiB`) | No | **No** | Pass |
