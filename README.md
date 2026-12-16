# qwen4-spark

Scripts, vLLM patches, microbenchmarks, and 26 iterations of measured telemetry for serving [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) on an **NVIDIA DGX Spark** (GB10 `sm_121a`, 121.69 GiB unified LPDDR5x, 273 GB/s peak bandwidth).

Starting from stock `vllm/vllm-openai:qwen4` at **52.95 tok/s** median single-stream decode, this setup reaches **166.16 tok/s (`3.14×`)** while shrinking loaded weights from `39.77 GiB` to `17.79 GiB` (`-55.3%`), expanding GPU KV cache capacity from `1.26M` to `4.21M` tokens (`3.34×`), cutting 64K time-to-first-token by `36.9%`, and matching baseline GSM8K accuracy (`49/50`).

## Before vs. After (NVIDIA DGX Spark, GB10)

| Metric | Stock Baseline (Iter 0) | Tuned Final (Iter 25) | Change |
|---|---:|---:|---:|
| **Median `c=1` decode** (5-prompt suite) | **52.95 tok/s** | **166.16 tok/s** | **3.14×** (`+213.8%`) |
| `c=1` decode on 8K `medium` / 64K `long` | 53.0 / 51.0 tok/s | 184.8 / 177.2 tok/s | 3.49× / 3.47× |
| 8K prompt TTFT / prefill | 2.41 s / 3,311 t/s | 1.50 s / 5,309 t/s | -37.6% TTFT |
| 64K prompt TTFT / prefill | 19.79 s / 3,233 t/s | 12.49 s / 5,123 t/s | -36.9% TTFT |
| Aggregate output at `c=4` (8K prompt) | 109.6 tok/s | 265.0 tok/s | 2.42× |
| Aggregate output at `c=8` (8K prompt) | 146.6 tok/s | 301.7 tok/s (peak 328.7) | 2.06×–2.24× |
| Loaded model weights | 39.77 GiB | 17.79 GiB | -55.3% |
| GPU KV cache capacity (`gpu-util=0.8`) | 1,259,532 tokens | 4,209,072 tokens | 3.34× |
| GPU boost clock / die temp (`c=1` decode) | 2,398.1 MHz / 73 °C | 2,398.2 MHz / 77 °C | Zero throttling |
| Peak Linux ACPI temp / min `MemAvailable` | 80.4 °C / 19.1 GiB | 87.1 °C / 19.1 GiB | Guard clear (`92 °C`) |
| 10-min sustained output (`c=1`, `0s` gap) | 152,760 tok/hr (25 reqs) | 470,043 tok/hr (77 reqs) | **3.08×** (ratio 1.015) |
| 50-question GSM8K gate (`temp=0`) | 49 / 50 (98%) | 49 / 50 (98%) | Matched baseline |

Over a continuous 10-minute run (`benchmarks/sustained_final.json`), GPU boost clock stayed locked at `2,397.9 MHz` (`35.3 W`), peak GPU die temperature reached `74.0 °C` (`80.9 °C` Linux ACPI), and sustained decode averaged `141.14 tok/s` (`1.015×` minute-0 speed) with zero throttling and `19.3 GiB` minimum `MemAvailable`.

![Iteration 0 to 25 decode throughput progression on NVIDIA DGX Spark](docs/figures/fig1-decode-climb.svg)

## What Changed (Five Orthogonal Pieces)

1. **Mixed Humming SM121 Symmetric Signed-Scale MSE MoE (`patches/online_mxfp4.patch`)**: Replaces Marlin MXFP4 MoE on `sm_121a` with Hadamard-128 (`H128`) + MSE-optimal symmetric quantization using signed `float8e4m3` + BF16 channel scales. Middle layers (`2..37` + `mtp.layers.40`) use `uint3` `g16` (the free FP8 sign bit selects `[-4..3]` vs `[-3..4]` per group without integer zero-point snapping); the four boundary layers (`0, 1, 38, 39`) stay in `uint4` `g32` to protect output quality.
2. **Selective Online Dense Quantization (`serve-vllm.sh`, `patches/model.patch`, `patches/hyperconnection.patch`)**: Online NVFP4 on GDN linear attention, shared experts, MTP projections, the shared target `lm_head`, and the 84 `input_mix_weight_up` HyperConnection matrices; `fp8_per_channel` on `self_attn` and FP8 PLE embeddings; lossless BF16 on `hc_down_silu` / `block_inject`.
3. **64K BPE-Rank Shortlist NVFP4 Draft Head (`patches/mtp.patch`)**: Truncates the *draft-only* MTP `lm_head` (`3×` per cycle) to the first 65,536 BPE token IDs (`~66 MiB` vs `~254 MiB`) with `use_local_argmax_reduction=true`, while keeping full 248,320-token target verification exact.
4. **Upstream `vllm/vllm-openai:nightly` (`2026-12-15`, `humming 0.1.20`)**: Brings exact-size PLE tables, shared MTP embeddings, `SupportsReplaySSM`, and `+39.4%` more KV cache headroom (`4.21M` tokens).
5. **Lossless FP32 GDN ReplaySSM (`--use-replayssm --replayssm-buffer-len 32`)**: Eliminates `~252 MB/cycle` of intermediate FP32 speculative rollback state writes across Qwen4's 30 Gated Delta-Net layers while keeping recurrence arithmetic exact in FP32.

## Quickstart

### Prerequisites
- NVIDIA DGX Spark (GB10, `sm_121a`) with Docker + NVIDIA Container Toolkit
- Pre-downloaded `Qwen/Qwen4-35B-A3B-FP8` in `~/.cache/huggingface` (or set `HF_HUB_OFFLINE=0` to pull on first start)
- `vllm/vllm-openai:nightly` image (patches tested against `0.35.0rc1.dev1031+g5443de9e9`, `2026-12-15`, `arm64`, Python 3.14, PyTorch `2.14.0+cu132`, `humming 0.1.20`)
- Standard `patch` utility on host (used by `scripts/apply_patches.py`)

### 1. Pull the vLLM image and generate the 4 patched overlays

```bash
docker pull vllm/vllm-openai:nightly
./scripts/apply_patches.py
```

`apply_patches.py` extracts the four upstream files from your local Docker image, applies `patches/*.patch`, syntax-checks each file with `ast.parse()`, and writes `patched/` (gitignored).

### 2. Launch the server

```bash
./serve-vllm.sh
```

By default this starts container `qwen4-vllm` on `127.0.0.1:8104` under the host thermal & `MemAvailable` watchdog (`guard.py`, `92 °C` ACPI limit, `12,288 MiB` memory floor). Useful overrides:

```bash
# Serve on all interfaces with an API key, skipping drop_caches
PUB=0.0.0.0:8104 VLLM_API_KEY=your-secret DROP_CACHES=0 ./serve-vllm.sh

# Run stock unpatched vLLM for an A/B comparison
USE_PATCHES=0 USE_REPLAYSSM=0 QUANT_CFG=none HF_OVERRIDES=none \
  SPEC_CFG='{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}' \
  ./serve-vllm.sh
```

> **Note on cold-start Triton JIT**: Run two short warmup requests after container startup (`benchmarks/bench.py --mode warmup` twice) before measuring latency; the first request compiles the `gdn_replayssm` Triton kernel.

### 3. Run the benchmark & GSM8K gate

```bash
# Generate local prompts_bench.json, prompts_check20.json, prompts_graded50.json
python3 benchmarks/build_datasets.py --model Qwen/Qwen4-35B-A3B-FP8

# Warmup + benchmark + 50-question GSM8K gate + 10-minute sustained thermal run
python3 benchmarks/bench.py --mode warmup
python3 benchmarks/bench.py --mode warmup
python3 benchmarks/bench.py --mode bench --label my_run --record
python3 benchmarks/bench.py --mode graded50 --label my_run
python3 benchmarks/bench.py --mode sustained --label my_run --duration 600
```

## Honest Caveats & What Did Not Work

- **Evaluation scope**: Our per-iteration quality gate was a fixed 50-question GSM8K slice at `temperature=0` (`49/50`), not a full MMLU/GPQA/SWE-bench evaluation. Weight quantization changes exact temperature-0 token sequences (`check20` diverged as expected from Iter 4 onward). If your workload is unusually sensitive to 3-bit MoE quantization, pass `HUMMING_U3_MOE=0` (Marlin MXFP4) or `HUMMING_U4_LAYERS=$(seq -s, 0 39)` (Humming `uint4 g32` on all 40 target layers) to `./serve-vllm.sh` without editing any patches.
- **Patches are pinned to a nightly snapshot**: `patches/*.patch` target `vllm/vllm-openai:nightly` (`0.35.0rc1.dev1031+g5443de9e9`, `2026-12-15`). Upstream vLLM moves quickly on `qwen4_exp`; if a future nightly rejects a hunk, `apply_patches.py` stops loudly and leaves the freshly extracted upstream file in `patched/orig/`.
- **Major dead ends documented in full**:
  - **DFlash2 (`k=7`, Iter 17)** dropped `c=1` decode from `150.4` to `114.1 tok/s` (`-24.1%`) because verifying `M=8` tokens reads `~57.5` unique experts/layer vs `~30.6` at `M=4` on GB10's `273 GB/s` bus.
  - **Naive asymmetric `uint3` MoE (Iter 18)** hit `159.0 tok/s` but failed GSM8K (`48/50`) due to integer zero-point snapping distorting continuous MSE clips.
  - **FP16 ReplaySSM cache (Iter 24)** hit our highest raw speed (`168.43 tok/s`, `3.18×`) but dropped GSM8K by 1 question (`48/50`).
  - **Split `HC_down` NVFP4 (Iter 21)** and **3-bit draft `lm_head` (Iter 22)** failed on quality (`48/50`) and draft/target argmax mismatch (`-5.1 tok/s`) respectively.

## Repository Layout

- [`serve-vllm.sh`](serve-vllm.sh) — Tuned Iteration 25 Docker launcher with optional host watchdog
- [`guard.py`](guard.py) — Host thermal & `MemAvailable` watchdog (`docker kill` on breach)
- [`scripts/apply_patches.py`](scripts/apply_patches.py) — Extracts upstream vLLM files from your Docker image and applies `patches/`
- [`scripts/reload.sh`](scripts/reload.sh) — Thermal cool-down + reload wrapper with load-time metadata
- [`scripts/microbench/`](scripts/microbench/) — Isolated GB10 cold-DRAM kernel & real-weight quantization accuracy scripts
- [`patches/`](patches/) — The 4 unified patches (`model`, `hyperconnection`, `mtp`, `online_mxfp4`) and rationale
- [`benchmarks/`](benchmarks/) — `bench.py`, `build_datasets.py`, raw 89-run `results.jsonl`, sustained thermal JSONs, and [`summary.md`](benchmarks/summary.md)
- [`docs/`](docs/) — [`tuning-log.md`](docs/tuning-log.md), [`hardware-physics.md`](docs/hardware-physics.md), and [`arxiv-papers-notes.md`](docs/arxiv-papers-notes.md)

## Research Workflow Credit

Several key hypotheses in this run — periodic SSM state checkpointing (`arXiv:2606.15007`), self-attention quantization sensitivity (`arXiv:2512.20848`), Hadamard outlier suppression (`arXiv:2607.24653`, `arXiv:2602.15763`), and testing DFlash2 (`arXiv:2602.06036`) — came from querying a local `knowledge` graph populated from arXiv using [`fulminate-io/knowledge-collector-arxiv`](https://github.com/fulminate-io/knowledge-collector-arxiv). See [`docs/arxiv-papers-notes.md`](docs/arxiv-papers-notes.md) for what transferred to GB10 and what broke.

## License

Apache 2.0 — see [`LICENSE`](LICENSE).
