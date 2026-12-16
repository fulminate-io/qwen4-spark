# vLLM Nightly Overlay Patches

These four unified patches are built against `vllm/vllm-openai:nightly` (`0.35.0rc1.dev1031+g5443de9e9`, `2026-12-15`, native `arm64`, Python 3.14, PyTorch `2.14.0+cu132`, `humming 0.1.20`).

Run `../scripts/apply_patches.py` to extract the four upstream files from your local Docker image, apply each patch, syntax-check them with `ast.parse()`, and write the resulting files into `../patched/` for read-only bind-mounting by `../serve-vllm.sh`.

| Patch | Upstream file under `vllm/` | Diff size | Purpose |
|---|---|---|---|
| `model.patch` | `models/qwen4_exp/nvidia/model.py` | `+5 / -3` | Pass `quant_config` into `GatedResidual` (HyperConnection) modules and quantize the shared target `ParallelLMHead` to online NVFP4 (`lm_head_quant_method("nvfp4")`). |
| `hyperconnection.patch` | `models/qwen4_exp/nvidia/hyperconnection.py` | `+54 / -32` | Enable online `nvfp4_weight_only` on the 84 `input_mix_weight_up` HyperConnection projections while keeping `hc_down_silu` / `block_inject` in lossless BF16 (quantizing `down`/`inject` regressed long-context acceptance and broke the GSM8K gate). |
| `mtp.patch` | `models/qwen4_exp/nvidia/mtp.py` | `+52 / -2` | Add a 64K BPE-rank shortlist NVFP4 `draft_short_lm_head` (`[65536, 2048]`, `~66 MiB` vs `~254 MiB` full 248K vocab) for the MTP draft head (executed 3 times per speculative cycle) while keeping target verification on the full 248,320-token vocabulary. Intercepts `lm_head.weight` before upstream's skip list so the shortlist head populates cleanly alongside shared target weights. |
| `online_mxfp4.patch` | `model_executor/layers/quantization/online/mxfp4.py` | `+264 / -0` | Replace Marlin MXFP4 MoE on GB10 (`sm_121a`) with Humming SM121 symmetric signed-scale MSE quantization + Hadamard-128 (`H128`) rotation: 36 middle MoE layers (`layers.2..37`) plus `mtp.layers.40` use `uint3` symmetric (`has_zero_point=False`) `group_size=16` with signed `float8e4m3` + BF16 channel scales (exploiting the free FP8 sign bit to pick `[-4..3]` vs `[-3..4]` per group + post-FP8-scale re-rounding); the 4 boundary layers (`layers.0, 1, 38, 39`) use `uint4` symmetric `group_size=32` `H128`. |

## Why each patch exists

- **Target `lm_head` (`model.patch`)**: Upstream `Qwen4Exp` supports `draft_lm_head_quantization: "nvfp4"` for the draft head only, leaving the target `lm_head` (`[248320, 2048]`, `1.017 GB` in BF16) unquantized. Pairing FP8 `self_attn` with NVFP4 `lm_head` cut ~`763 MB` per speculative verify step while staying at `49/50` on GSM8K.
- **Selective HyperConnection quantization (`hyperconnection.patch`)**: Quantizing all 168 HC projections hurt 64K acceptance (`iter12`). Restricting NVFP4 to the 84 `input_mix_weight_up` projections kept `hc_down_silu` lossless and added `+7.1 tok/s` while lowering peak board temperature by 4-5 °C (`iter13`).
- **64K shortlist draft head (`mtp.patch`)**: With `MTP k=3`, the draft head runs three times per verify cycle. Because Qwen's BPE tokenizer assigns lower token IDs to more frequent tokens, truncating the *draft-only* head to the first 65,536 IDs cuts `~564 MB/cycle` of LPDDR5x reads and saves `~2.1 ms/cycle` (`+15.2 tok/s`, `iter14`) with zero effect on target verification vocabulary or output distribution correctness.
- **Mixed symmetric Humming SM121 MoE (`online_mxfp4.patch`)**: Naive asymmetric `uint3` with integer zero-point snapping (`is_fp_zero_point=False`) introduced `rel_L2 = 0.1704` and dropped GSM8K to `48/50` (`iter18`). Symmetric signed-scale MSE with `H128` plus `uint4` boundary layers cut MoE quantization MSE by `26.6%` on middle layers and `49.4%` on boundary layers, kept GSM8K at `49/50`, shrunk total weights to `17.79 GiB` (`-55.3%` vs baseline), and unlocked `4.21M` KV cache tokens (`iter19`-`iter25`).
