# GB10 Hardware Physics & Bottleneck Math

Everything that worked (and everything that failed) across 26 tuning iterations of `Qwen/Qwen4-35B-A3B-FP8` on NVIDIA DGX Spark comes down to four physical numbers on the GB10 SoC (`sm_121a`):

- **Unified memory pool**: `121.69 GiB` LPDDR5x shared between CPU and GPU (`124,607 MiB` Linux total).
- **Peak memory bandwidth**: `273 GB/s` theoretical (~`220–245 GB/s` real sustained across mixed kernels).
- **GPU sustained boost clock**: `2,398 MHz` (~`32–35 W` during `c=1` decode, `~49–66 W` during `c=8` / prefill).
- **Thermal envelope**: NVIDIA GB10 `TjMax = 95 °C` (die throttle onset ~`87–95 °C`); Linux ACPI thermal zones read `+10–12 °C` hotter than `nvidia-smi` GPU die temperature (`77 °C` GPU die ≈ `87–88 °C` hottest ACPI zone).

## 1. Why Single-Stream Decode Is Pure Memory Traffic

In baseline `Qwen/Qwen4-35B-A3B-FP8` with `MTP k=3` (`M = 4` tokens verified per speculative cycle), `mean_accepted_length ≈ 2.80` tokens per cycle. At `52.95 tok/s`, one speculative cycle takes **~`52.9 ms`**.

Where do those `52.9 ms` go on a `273 GB/s` bus?

1. **Unquantized BF16 `lm_head` (`[248320, 2048]`) = `1.017 GB` per pass**:
   - Executed `3×` in MTP draft (`3.05 GB`) + `1×` in target verify (`1.02 GB`) = **`4.07 GB/cycle`** (`~17 ms` — almost one-third of the entire cycle!).
   - Quantizing the draft head to NVFP4 (Iter 1) cut `2.29 GB/cycle` (`52.9 -> 67.8 tok/s`).
   - Quantizing the shared target head to NVFP4 (Iter 10/11) cut another `763 MB/cycle`.
   - Truncating the *draft-only* head to the top 65,536 BPE token IDs (Iter 14) shrank each draft pass from `~254 MiB` to `~66 MiB`, cutting another `~564 MB/cycle` (`135.1 -> 150.4 tok/s`).

2. **Routed MoE experts (`40` target layers + `1` MTP layer, `256` experts/layer, `top-8`)**:
   - Under `M = 4` speculative verification, 4 tokens draw independent `top-8` expert sets. Expected unique experts per layer:
     $$E_{\text{unique}}(M) = 256 \cdot \left(1 - \left(\frac{248}{256}\right)^M\right)$$
   - At `M = 1`: `8.0` unique experts/layer.
   - At `M = 4` (`MTP k=3`): **`~30.6` unique experts/layer** (`~1,224` expert reads per target verify!).
   - Compressing MoE from FP8 (`~0.79 MB/expert`) to Marlin MXFP4 (`~0.42 MB/expert`, Iter 4) and then to Humming SM121 `uint3` symmetric `g16` on middle layers (`~0.33 MB/expert`, Iter 19) brought MoE verify time down from `~20 ms` to **`~6.7 ms`**.

3. **Dense projections (GDN linear attention, self-attention, shared experts, HyperConnections)**:
   - Baseline kept all dense projections in BF16 (~`1.5 GB/cycle`).
   - Online NVFP4 on GDN, `shared_expert`, MTP `fc`, and the 84 `input_mix_weight_up` HC matrices (Iters 5, 8, 13) plus `fp8_per_channel` on `self_attn` (Iter 11) cut dense weight traffic by nearly `3.5×` while keeping GSM8K at `49/50`.

4. **GDN recurrent SSM speculative rollback traffic**:
   - Qwen4-35B-A3B has 30 Gated Delta-Net (GDN) linear-attention layers, each holding an FP32 recurrent state matrix (`2.1 MB/layer` = `63 MB` across 30 layers).
   - Standard speculative rollback copies intermediate state tensors for each draft step (`M = 4`), writing **`~252 MB/cycle`** of redundant FP32 DRAM traffic.
   - Enabling `vllm/vllm-openai:nightly`'s lossless FP32 `--use-replayssm --replayssm-buffer-len 32` (Iter 25) replaces those intermediate writes with one periodic `h0` checkpoint plus compact token replays, cutting `~1.0–1.2 ms/cycle` (`159.2 -> 166.2 tok/s`, `c=4 +53 tok/s`, `c=8 +16–43 tok/s`) with bit-exact FP32 recurrence.

At **Iteration 25 (`166.16 tok/s`, `mean_len = 2.84`)**, total speculative cycle time is down from **`52.9 ms` to `~17.1 ms`** (`~15.7 ms` on `medium` at `185 tok/s`):
- Routed MoE verify (`40` layers, mixed Humming `u3 g16` / `u4 g32`): `~6.7 ms`
- Dense linears + HyperConnections + GDN ReplaySSM + QSA attention: `~5.2 ms`
- Target NVFP4 `lm_head` (`[248320, 2048]`): `~1.3 ms`
- MTP `k=3` draft loop (`3×` MTP layer + `3×` 64K shortlist NVFP4 head): `~2.5 ms`
- Python/CUDA-graph launch & sampling overhead: `~1.4 ms`

## 2. Why DFlash2 (`k=7`) Lost on GB10 Despite Beating MTP on Datacenter GPUs

In Iteration 17 we built and benchmarked native vLLM `DFlash2` (`incoai/Qwen4-35B-A3B-DFlash2`, block length `k=7`, `M=8` tokens verified per pass). Literature (`arXiv:2602.06036`) measured `2.3–2.4×` speedup for DFlash over autoregressive decode on datacenter GPUs with `3.35–8 TB/s` HBM.

On GB10 (`273 GB/s` LPDDR5x), `DFlash2` dropped `c=1` decode from `150.4 tok/s` to **`114.1 tok/s`** (`-24.1%`). The occupancy formula explains why immediately:
- At `M = 4` (`MTP k=3`): `~30.6` unique experts/layer → `~9.0 ms` MoE verify (Marlin MXFP4).
- At `M = 8` (`DFlash2 k=7`): **`~57.5` unique experts/layer** → **`~17.5 ms` MoE verify** (`+8.5 ms` per cycle!).
- DFlash2's measured `mean_accepted_length` on our 5-prompt benchmark was `3.01–3.05` (overall `3.76`), only `+10%` more tokens per cycle than MTP `k=3`'s `2.73–2.84`, while nearly doubling MoE weight bandwidth!

On HBM3e GPUs where `M=8` MoE verify is still compute/launch-bound, `k=7` wins easily. On a `273 GB/s` unified-memory bus, `M=8` MoE fanout hits a hard bandwidth wall.

## 3. Why Symmetric Signed-Scale MSE `uint3` Fixed the 3-Bit Quality Cliff

In Iteration 18, naive Humming `uint3` asymmetric (`g32`, `H128`) hit `159.0 tok/s` (`3.00×`) but failed GSM8K (`48/50`). Instrumenting the actual Layer 10 weights (`scripts/microbench/verify_humming_sym_mse.py`) uncovered two root causes:
1. Humming's `is_fp_zero_point=False` kernel snaps the continuous per-group zero-point `lo` to an integer `zp ∈ [0..7]`. Computing MSE-optimal continuous `(lo, hi)` and then snapping `zp` silently broke the grid alignment and raised relative L2 error from `0.155` to **`0.1704`**.
2. Even with optimal integer `zp`, boundary MoE layers (`0, 1, 38, 39`) sit right next to embeddings and output logits and amplify 3-bit rounding noise.

Switching to **symmetric `has_zero_point=False` with signed `float8e4m3` + BF16 channel scales** fixed both:
- Because `float8e4m3` is signed, its sign bit is free! For an unsigned 3-bit grid centered at `4`, a positive scale maps `{0..7}` to `[-4..+3]` and a negative scale maps `{0..7}` to `[-3..+4]`, letting every group of 16 weights pick the sign that minimizes L2 error on its largest outlier without storing a zero-point!
- Re-rounding `q` *after* quantizing the group scale to `float8e4m3` eliminates scale-quantization mismatch (`kernel vs dequantized` error verified at `0.00297`).
- Result on real Layer 10 weights: middle layers (`u3 g16 H128`) dropped to **`rel_L2 = 0.1455` (`cos = 0.98935`, `-26.6%` MSE vs Iter 18)** at `167.4 µs/L`, while keeping the 4 boundary layers (`0, 1, 38, 39`) in `u4 g32 H128` (`rel_L2 = 0.0838`, `cos = 0.99648`, `-49.4%` MSE vs Marlin MXFP4) restored GSM8K cleanly to **`49/50`**.

## 4. Thermal Reality on DGX Spark

An early rule of thumb assumed `90 °C` on Linux ACPI `/sys/class/thermal/thermal_zone*/temp` meant thermal throttling. Telemetry proved otherwise:
- Across all 89 benchmark runs, `nvidia-smi` GPU die temperature peaked at **`74–79 °C`** while the hottest ACPI zone read **`84–88.9 °C`** (a consistent `+10–12 °C` sensor offset).
- GPU boost clock stayed pinned at **`2,398.0–2,398.6 MHz`** (zero drops across every benchmark run) at `32–35 W` during single-stream decode — well below NVIDIA's `95 °C` GB10 `TjMax`.
- The host watchdog (`guard.py`, `guard-maxc.txt = 92 °C` ACPI, `12,288 MiB` `MemAvailable` floor) tripped only once across 26 iterations — during an uncooled back-to-back CUDA graph capture right after heavy load, which a 45-second `< 65 °C` cool-down in `scripts/reload.sh` eliminated completely.
