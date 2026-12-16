# How the arXiv Papers Graph Steered the Tuning Loop

During this 26-iteration tuning run, whenever a change hit a quality cliff or plateaued, we queried a local `knowledge` graph populated from arXiv papers using [`fulminate-io/knowledge-collector-arxiv`](https://github.com/fulminate-io/knowledge-collector-arxiv).

`knowledge-collector-arxiv` downloads arXiv papers, chunks them into indexed sections with equations and tables preserved, and loads them into a `papers` graph family so an agent or engineer can run hybrid BM25 + semantic searches over specific quantization, speculative decoding, and SSM architecture details instead of guessing from memory.

Four papers in that graph directly shaped our experiments — three produced major wins, and one produced our most instructive negative result.

## 1. Nemotron 3 Ultra (`arXiv:2606.15007`) — Periodic SSM Checkpointing & Boundary Precision

**What the papers graph surfaced (`#0082`, `#0083`, `#0084`, `#0087`):**
- In hybrid attention + Mamba/GDN architectures, keeping recurrent SSM states in FP32 becomes a significant DRAM traffic bottleneck at short-to-medium context lengths (up to ~64K tokens).
- Section `#0087` (Table 16) introduced **periodic SSM cache checkpointing** (replaying from a checkpoint instead of materializing intermediate rollback states) and measured that naive FP16 RTN state quantization lost `1.07%` accuracy, whereas periodic checkpointing recovered almost all of it (`0.03%` drop).
- Sections `#0082`–`#0084` showed that keeping attention layers and boundary MoE layers at higher precision, plus replacing absmax block scaling with MSE-optimal per-block scaling, recovered `+1.62%` benchmark accuracy under aggressive low-bit quantization.

**How we tested it on Qwen4 + GB10:**
- **Boundary precision + MSE per-block scaling (Iter 19)**: Directly guided our mixed Humming SM121 design — `uint4 g32` on boundary MoE layers (`0, 1, 38, 39`) and MSE-optimal symmetric signed-scale `uint3 g16` on middle layers (`2..37` + MTP), recovering GSM8K from `48/50` (Iter 18) back to `49/50` while cutting weights to `17.79 GiB`.
- **Periodic SSM checkpointing / ReplaySSM (Iters 23–25)**: Led us to discover and enable `vllm/vllm-openai:nightly`'s `--use-replayssm` for Qwen4's 30 GDN layers.
  - **What didn't transfer (Iter 24)**: Pairing ReplaySSM with `--mamba-ssm-cache-dtype float16` hit our highest raw speed (`168.43 tok/s`, `3.18×` baseline) but dropped GSM8K by one question (`48/50`, missing `gsm8k_37`), showing that Qwen4's GDN recurrence under our already-quantized 3-bit MoE + NVFP4 dense stack could not afford the extra FP16 state rounding error.
  - **What did transfer (Iter 25)**: Lossless **FP32 ReplaySSM with `buffer_len=32`** eliminated `~252 MB/cycle` of speculative rollback state writes while keeping exact FP32 recurrence, delivering **`166.16 tok/s`** (`3.14×` baseline), **`+53 tok/s` at `c=4`**, **`+16–43 tok/s` at `c=8`**, and **`49/50` GSM8K**.

## 2. Nemotron 3 Nano (`arXiv:2512.20848`) — Self-Attention Quantization Sensitivity

**What the papers graph surfaced (`#0036`):**
- Among all linear blocks in a hybrid MoE model, `self_attn` (`q_proj`, `k_proj`, `v_proj`, `o_proj`) is disproportionately sensitive to 4-bit quantization compared to GDN/Mamba blocks and FFN experts.

**How we tested it on Qwen4 + GB10:**
- Independently explained our Iters 6–7 dead end: quantizing target `lm_head` to NVFP4 or FP8 while `self_attn` was already in NVFP4 dropped GSM8K to `48/50`.
- Raising `self_attn` back to BF16 (Iter 10) and then `fp8_per_channel` (Iter 11) unlocked the shared NVFP4 target `lm_head` (`-763 MB/cycle`) cleanly at `49/50` GSM8K, jumping from `113.0` to **`128.0 tok/s`**.

## 3. Kimi K3 (`arXiv:2607.24653`) & GLM-5 (`arXiv:2602.15763`) — Hadamard Outlier Suppression for Low-Bit MoE

**What the papers graph surfaced (`2607.24653#0037`, `2602.15763#0055`):**
- Combining 4-bit/sub-4-bit MoE expert quantization with Hadamard rotation (`QuaRot` / block Hadamard) suppresses channel outliers before per-group scaling while keeping non-expert layers at higher precision.

**How we tested it on Qwen4 + GB10:**
- Guided our choice of `H128` block-Hadamard rotation in Humming SM121 (`online_mxfp4.patch`), verified directly on Qwen4 Layer 10 real weights (`verify_humming_sym_mse.py`) where `H128` + symmetric signed-scale MSE cut relative L2 error to `0.1455` (`uint3 g16`) and `0.0838` (`uint4 g32`).

## 4. DFlash (`arXiv:2602.06036`) — The Most Valuable Negative Result

**What the papers graph surfaced (`#0030`):**
- Block-diffusion speculative drafting (DFlash) measured `2.3–2.4×` decoding speedup on Qwen3.5-35B-A3B compared to `1.6–1.7×` for standard MTP on datacenter GPUs.

**How we tested it on Qwen4 + GB10 (Iter 17):**
- We pulled `incoai/Qwen4-35B-A3B-DFlash2` and wired native vLLM DFlash2 (`k=7`, aux layers `20, 24, 28, 32, 36`).
- It passed GSM8K (`49/50`) and ran cleanly, **but dropped `c=1` decode from `150.4` to `114.1 tok/s` (`-24.1%`)**.
- Why the paper result inverted on Spark: on a `273 GB/s` bus, verifying `M=8` tokens forces `~57.5` unique experts/layer vs `~30.6` at `M=4`, doubling MoE DRAM reads (`17.5 ms` vs `9.0 ms`) for only `+10%` more accepted tokens per cycle (`3.01` vs `2.73`).

## Takeaway

The papers graph did not hand us copy-paste flags. It handed us **mechanisms** to test against GB10's physical numbers — and testing them under fixed gates separated the mechanisms that matched our `273 GB/s` bus (boundary precision, Hadamard MSE scaling, FP32 ReplaySSM) from the ones that depended on datacenter HBM bandwidth or unquantized headroom (DFlash2 `k=7`, FP16 SSM cache).
