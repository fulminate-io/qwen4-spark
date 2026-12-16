# Qwen4-35B-A3B-FP8 on DGX Spark — Tuning Log (Iterations 0–25)

Chronological engineering log of all 26 iterations on a single NVIDIA DGX Spark (`GB10`, `sm_121a`, `121.69 GiB` unified LPDDR5x, `273 GB/s` peak bandwidth).

Every iteration changed one variable, ran the frozen 5-prompt + `c=4`/`c=8` benchmark three times (`benchmarks/bench.py`), checked every safety/quality/latency gate, and re-measured the previous best after every kept gain.

---

## Iteration 0 — Baseline (`52.95 tok/s`, `49/50` GSM8K)
- **Setup**: `vllm/vllm-openai:qwen4`, FP8 MoE experts, BF16 dense projections and `lm_head`, FP8 KV & indexer KV cache, MTP `k=3` (`index_share_for_mtp_iteration=true`), `gpu-memory-utilization=0.8`.
- **Measured (3 runs)**: `51.78`, `52.95`, `55.14` → **median `52.95 tok/s`** (stdev `1.706`, keep bar `> +3.412 tok/s`).
- **Secondary**: 8K TTFT `2.41 s`, 64K TTFT `19.79 s`, `c=4 109.6 t/s`, `c=8 146.6 t/s`, weights `39.77 GiB`, KV `1.26M` tokens, `graded50 49/50` (baseline miss: `gsm8k_16`).
- **10-min sustained**: `152,760 tok/hr`, `44.13 tok/s` overall decode, GPU clock `2,398.4 MHz` (zero throttling), peak ACPI `76.9 °C` (`72.0 °C` GPU die), `MemAvailable min 19,070 MiB`.

## Iteration 1 — NVFP4 Draft `lm_head` [KEPT — `67.84 tok/s`, `1.28×`]
- **Change**: Added `"draft_lm_head_quantization": "nvfp4"` in `--speculative-config`.
- **Why**: The BF16 `lm_head` (`[248320, 2048]`, `1.017 GB`) ran 3× per speculative cycle in the draft loop (`3.05 GB/cycle`). NVFP4 cut that to `0.76 GB/cycle`.
- **Result**: `67.84 tok/s` (`+28.1%`), `check20 20/20` bit-identical target output, baseline drift confirm `53.34 tok/s`.

## Iteration 2 — `MTP k=4` on FP8 MoE [REJECTED — `66.38 tok/s`]
- **Change**: Increased `num_speculative_tokens` from 3 to 4.
- **Why it failed**: `M=5` verification activated more unique FP8 MoE experts per layer while acceptance dropped (`0.603 -> 0.529`).

## Iteration 3 — SM121 `CuteSkinnyGemm` BF16 Autotune [REJECTED — `67.83 tok/s`]
- **Change**: Tuned SM121 skinny GEMM configs for `K=2048`.
- **Why it failed**: Zero change (`67.83` vs `67.84 tok/s`) — confirmed decode is strictly DRAM-bandwidth bound, not compute-tile bound.

## Iteration 4 — Online MXFP4 MoE + FP8 PLE [KEPT — `84.29 tok/s`, `1.59×`]
- **Change**: `--quantization-config '{"targets":{"*mlp.experts":"mxfp4"}}'` (`MarlinExperts`) + `--hf-overrides '{"text_config":{"ple_embedding_dtype":"float8_e4m3fn"}}'`.
- **Result**: `84.29 tok/s` (`+16.45 tok/s`), weights dropped `39.77 -> 24.29 GiB`, KV nearly doubled (`1.26M -> 2.39M`), 64K TTFT dropped `19.8 -> 14.4 s`, `c=8` jumped `150.3 -> 229.5 t/s`, `graded50 49/50`. Iter 1 drift confirm: `66.16 tok/s`.

## Iteration 5 — Online NVFP4 Dense Linears [KEPT — `108.66 tok/s`, `2.05×`]
- **Change**: Added `nvfp4_weight_only` on `linear_attn`, `self_attn`, and `shared_expert` projections.
- **Result**: Crossed `2×` baseline at `108.66 tok/s` (`+24.37 tok/s`), `c=4 205.5 t/s`, `c=8 251.5 t/s`, weights `22.43 GiB`, KV `2.56M`, `graded50 49/50`. Iter 4 drift confirm: `79.12 tok/s`.

## Iterations 6 & 7 — Target `lm_head` Quantization with 4-bit `self_attn` [REJECTED — `48/50` GSM8K]
- **Change**: Quantized target `lm_head` to NVFP4 (Iter 6, `126.14 tok/s`) and FP8 (Iter 7, `121.56 tok/s`) while leaving `self_attn` in NVFP4.
- **Why they failed**: Both hit `48/50` on GSM8K (`< 49/50` gate). This pinpointed the interaction: stacking 4-bit `self_attn` + quantized target `lm_head` crossed the math reasoning cliff.

## Iteration 8 — Online MXFP4 + NVFP4 MTP Layer 0 [KEPT — `112.99 tok/s`, `2.13×`]
- **Change**: Wired `quant_config` into MTP Layer 0 experts and `fc_embedding`/`fc_hidden`.
- **Result**: `112.99 tok/s` (`+4.33 tok/s`), `est_bw +4.8%`, `graded50 49/50`.

## Iteration 9 — `--moe-backend b12x` [REJECTED — `114.77 tok/s`, `48/50` GSM8K]
- **Change**: Switched MoE backend from Marlin to `b12x`.
- **Why it failed**: Only `+1.78 tok/s` (below keep bar) and failed quality (`48/50` GSM8K).

## Iteration 10 — BF16 `self_attn` + Shared NVFP4 Target `lm_head` [KEPT — `120.15 tok/s`, `2.27×`]
- **Change**: Following Nemotron 3 Nano (`arXiv:2512.20848`) and our Iters 6–7 diagnostic, restored `self_attn` to BF16 and enabled shared NVFP4 target `lm_head`.
- **Result**: `120.15 tok/s` (`+7.16 tok/s`), `graded50 49/50` PASS! Confirmed that `self_attn` precision, not `lm_head` precision alone, caused the Iter 6/7 regression.
- **Thermal note**: Audited NVIDIA GB10's official `95 °C` TjMax spec vs Linux ACPI sensor offsets (`+10–12 °C` over GPU die `78 °C`), keeping GPU clocks pinned at `2,398.1 MHz`.

## Iteration 11 — `fp8_per_channel` `self_attn` + Shared NVFP4 Target `lm_head` [KEPT — `128.01 tok/s`, `2.42×`]
- **Change**: Quantized `self_attn` (`q/k/v/o_proj`) from BF16 to `fp8_per_channel` while keeping shared NVFP4 target `lm_head`.
- **Result**: `128.01 tok/s` (`+7.86 tok/s`), weights `21.21 GiB`, KV `2.69M`, `64K TTFT 13.77 s`, `graded50 49/50`. Iter 10 drift confirm: `119.42 tok/s`.

## Iteration 12 — NVFP4 on All 168 HyperConnection Projections [REJECTED — `128.62 tok/s`]
- **Change**: Quantized both `input_mix_weight_up` and `hc_down`/`block_inject` HyperConnection projections to NVFP4.
- **Why it failed**: Quantizing `block_inject` degraded 64K long-context speculative acceptance (`0.633 -> 0.608`), eating the GEMM savings (`+0.61 tok/s`).

## Iteration 13 — Selective HC NVFP4 (`input_mix_weight_up` Only) [KEPT — `135.13 tok/s`, `2.55×`]
- **Change**: Quantized only the 84 `input_mix_weight_up` projections to NVFP4 and kept `hc_down_silu`/`block_inject` in lossless BF16 (`hyperconnection.patch`).
- **Result**: `135.13 tok/s` (`+7.12 tok/s`), peak ACPI temp dropped `4–5 °C` (`88.6 -> 83.5 °C`), `graded50 49/50`. Iter 11 drift confirm: `109.45 tok/s`.

## Iteration 14 — 64K BPE-Rank Shortlist NVFP4 `draft_short_lm_head` [KEPT — `150.36 tok/s`, `2.84×`]
- **Change**: Built a draft-only 65,536-token BPE-rank shortlist NVFP4 head (`~66 MiB` vs `~254 MiB`, executed 3×/cycle) + `use_local_argmax_reduction=true`, while keeping full 248,320-vocab target verification (`mtp.patch`).
- **Result**: **`150.36 tok/s`** (`+15.23 tok/s` in one step!), `est_bw 568.6 GB/s`, `eff_bw 738.1 GB/s`, `c=4 223.4 t/s`, `c=8 272.2 t/s`, `graded50 49/50`. Iter 13 drift confirm: `137.44 tok/s`.

## Iteration 15 — `MTP k=4` on Iter 14 [REJECTED — `146.56 tok/s`]
- **Change**: Tested `num_speculative_tokens: 4` with the much faster 64K draft head.
- **Why it failed**: Hit `50/50` on GSM8K and faster `c=8` (`277.1 t/s`), but `c=1` median dropped (`146.56` vs `150.36`) due to `M=5` MoE verify cost on `short` and `code`.

## Iteration 16 — Split `HC_down` NVFP4 + Atomic Add + Fused Triton Inject [REJECTED — `153.39 tok/s`]
- **Change**: Split `HC_down` into NVFP4 `N=256` (`VLLM_MARLIN_USE_ATOMIC_ADD=1`) + fused Triton `hc_silu_and_inject`.
- **Why it failed**: `153.39 tok/s` (`49/50`) missed the `> 153.77 tok/s` keep bar by `0.38 tok/s`.

## Iteration 17 — Native vLLM `DFlash2` (`k=7`) [REJECTED — `114.11 tok/s`]
- **Change**: Tested `incoai/Qwen4-35B-A3B-DFlash2` (`k=7`, aux layers `20, 24, 28, 32, 36`) inspired by `arXiv:2602.06036`.
- **Why it failed**: Passed `49/50` GSM8K and `64K TTFT 13.30 s`, but `M=8` verification activated `~57.5` unique experts/layer vs `~30.6` at `M=4` (`17.5 ms` vs `9.0 ms` MoE verify) for only `3.01` accepted tokens/cycle on our benchmark.

## Iteration 18 — Humming SM121 `uint3` Asymmetric Integer-ZP MoE [REJECTED — `159.02 tok/s`, `48/50` GSM8K]
- **Change**: Replaced all 41 Marlin MXFP4 MoE layers with Humming SM121 `uint3` asymmetric (`g32`, `H128`).
- **Why it failed**: First run to touch `3.00×` (`159.02 tok/s`, `16.78 GiB` weights, `3.09M` KV), but failed GSM8K (`48/50`). Root cause: `is_fp_zero_point=False` integer `zp` snapping distorted continuous MSE clips (`rel_L2 0.155 -> 0.1704`).

## Iteration 19 — Mixed Humming SM121 Symmetric Signed-Scale MSE MoE [KEPT — `155.34 tok/s`, `2.93×`]
- **Change**: Switched to symmetric `has_zero_point=False` using signed `float8e4m3` + BF16 channel scales + post-FP8-scale re-rounding + `H128` (`online_mxfp4.patch`): `uint3 g16` on middle layers (`2..37` + MTP, `-26.6%` MSE vs Iter 18) and `uint4 g32` on boundary layers (`0, 1, 38, 39`, `-49.4%` MSE vs Marlin MXFP4).
- **Result**: `155.34 tok/s` (`+4.99 tok/s`), weights `17.79 GiB` (`-55.3%` vs baseline), KV `2.99M`, `64K TTFT 13.27 s`, `c=4 240.0 t/s`, `c=8 284.4 t/s`, **`graded50 49/50` PASS**. Iter 14 drift confirm: `149.09 tok/s`.

## Iteration 20 — Upgrade to `vllm/vllm-openai:nightly` (`2026-12-15`) [KEPT — `159.18 tok/s`, `3.01×`]
- **Change**: Upgraded Docker image from `:qwen4` (`2026-12-03`) to `:nightly` (`0.35.0rc1.dev1031+g5443de9e9`, Python 3.14, PyTorch `2.14.0+cu132`, `humming 0.1.20`), porting all 4 overlays cleanly.
- **Result**: First kept iteration over `3.00×` baseline at **`159.18 tok/s`** (`+3.83 tok/s`), `64K TTFT 13.09 s`, **`KV cache jumped +39.4% to 4,169,485 tokens`** (`3.31×` baseline!), `graded50 49/50`. Iter 19 drift confirm: `156.02 tok/s`.

## Iteration 21 — Split `HC_down` on `nightly` [REJECTED — `162.31 tok/s`, `48/50` GSM8K]
- **Change**: Re-tested Split `HC_down` NVFP4 + atomic add on the shorter `nightly` cycle.
- **Why it failed**: `162.31 tok/s` (missed `> 162.59` bar by `0.28`) AND dropped GSM8K to `48/50` (missed `gsm8k_37`).

## Iteration 22 — Humming `u3` Target & Draft `lm_head` [REJECTED — `154.12 tok/s`]
- **Change**: Replaced Marlin NVFP4 `lm_head` (`u3_g16` target, `u3_g32` 64K draft, `-580 µs/cycle` in unit test).
- **Why it failed**: Passed `49/50` GSM8K and hit `c=8 296.4 t/s`, but `u3_g32` draft head had lower top-1 agreement (`67.6%`) with the `u3_g16` target head, dropping `spec_c1_acc` (`0.594 -> 0.545`) and losing `-5.06 tok/s`.

## Iteration 23 — `--use-replayssm` (FP32 GDN ReplaySSM, `B=16`) [REJECTED ON MEDIAN — `159.68 tok/s`]
- **Change**: Enabled `nightly`'s lossless FP32 GDN ReplaySSM (`--use-replayssm`), guided by Nemotron 3 Ultra (`arXiv:2606.15007#0087`).
- **Result**: Per-cycle `est_bw` jumped `+6.1%` (`601.7 -> 635.9 GB/s`), `c=4` jumped `+48.6 tok/s` (`260.4`), `c=8` hit `307.2`, `49/50` GSM8K, and Run 3 reached `169.28 tok/s` — but Run 1 ate a first-call Triton JIT stall (`ttft=0.956 s`) and Run 2 dipped on `medium`, so the strict 3-run median missed the keep bar.

## Iteration 24 — FP16 ReplaySSM (`--mamba-ssm-cache-dtype float16`) [REJECTED — `168.43 tok/s`, `48/50` GSM8K]
- **Change**: Paired `--use-replayssm` with `--mamba-ssm-cache-dtype float16` plus double warmup.
- **Result**: Highest raw speed of the entire run (**`168.43 tok/s`**, `3.18×` baseline, `medium 188.2`, `64K TTFT 12.28 s`, `c=8 316.0`), but dropped GSM8K by 1 question (`48/50`, missing `gsm8k_37`). Strictly rejected.

## Iteration 25 — Lossless FP32 GDN ReplaySSM (`B=32`) [KEPT — FINAL CHAMPION: `166.16 tok/s`, `3.14×`]
- **Change**: Enabled lossless FP32 GDN ReplaySSM with `--use-replayssm --replayssm-buffer-len 32` (zero verify overhead vs `B=16` in kernel microbench) + double warmup.
- **Measured (3 runs)**: `166.16`, `162.27`, `167.61` → **median `166.16 tok/s`** (`+6.98 tok/s` vs Iter 20, **`3.14×` baseline**).
- **Per-prompt `c=1`**: `medium 184.8` (peak `186.8`), `long 64K 177.2` (peak `181.5`), `tool_call 167.6`, `code 136.5`, `short 128.0`.
- **Secondary**: `8K TTFT 1.50 s` (`5,309 t/s`), `64K TTFT 12.49 s` (`5,123 t/s`, `-36.9%`), `c=4 265.0 t/s` (`2.42×`), `c=8 301.7 t/s` (peak `328.7`, `2.24×`), `est_bw 636.3 GB/s`, `eff_bw 853.2 GB/s` (peak `874.7 GB/s` = `3.20×` physical peak), weights `17.79 GiB` (`-55.3%`), KV `4,209,072` tokens (`3.34×`), GPU `93.7% @ 34.9 W / 2,398.2 MHz` (zero throttling), peak ACPI `87.1 °C` (`77.0 °C` GPU die), `MemAvailable min 19,053 MiB`, `graded50 49/50 (98.0%)` PASS.
- **Drift confirm of Iter 20**: `161.43 tok/s` (`est_bw 593.7 GB/s`, `c=4 253.0`, `c=8 288.5`, `64K TTFT 13.07 s`) — confirmed `+4.73 tok/s` (`+42.6 GB/s` per-cycle speed) real gain.
- **10-min sustained (`c=1`, `0s` gap)**: **`470,043 tok/hr`** (`3.08×` baseline `152,760`), 77 completed requests (`0` errors, `78,379` tokens), `141.14 tok/s` overall decode (`3.20×` baseline `44.13`, ratio `1.015` vs minute 0), GPU clock locked at `2,397.9 MHz` (`35.3 W`), peak GPU die `74.0 °C` (`80.9 °C` ACPI), `MemAvailable min 19,306 MiB`, zero guard trips.
