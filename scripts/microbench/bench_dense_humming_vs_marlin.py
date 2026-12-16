import time
import torch
from humming import ops, dtypes
from humming.config import GemmType
from humming.forward import humming_forward
from humming.schema.humming import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_layer_config, transform_humming_tensors
from humming.utils.weight import quantize_weight
from humming.tune import get_heuristics_config

# 1) Check nightly NVFP4 KV cache & GDN SSM cache dtype support
print("=== NIGHTLY CAPABILITY CHECKS ===")
from pathlib import Path
import vllm
vllm_root = Path(vllm.__file__).parent
qsa_txt = (vllm_root / "models/qwen4_exp/nvidia/qsa.py").read_text()
print("qsa nvfp4 mentions:", [l.strip() for l in qsa_txt.splitlines() if "nvfp4" in l.lower() or "cake" in l.lower()][:12])
from vllm.config.cache import QUANTIZED_MAMBA_SSM_DTYPES, MambaSSMDType
print("QUANTIZED_MAMBA_SSM_DTYPES:", QUANTIZED_MAMBA_SSM_DTYPES, "MambaSSMDType:", MambaSSMDType)
# Check GDN (gated delta net) kernel for float16 / stochastic rounding / quantized ssm support
for p in sorted((vllm_root / "model_executor/layers/mamba").rglob("*.py")):
    t = p.read_text(errors="ignore")
    if "stochastic" in t.lower() or "int8" in t.lower() or "ssm_state_dtype" in t.lower():
        hits = [l.strip() for l in t.splitlines() if any(k in l.lower() for k in ("stochastic", "quantized_mamba", "int8", "mamba_ssm_cache_dtype"))][:4]
        if hits:
            print(f"  {p.name}: {hits}")

# 2) Cold-DRAM Dense GEMM benchmark: Marlin NVFP4 vs Humming SM121 (u4_g32, u3_g16, u3_g32)
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import init_distributed_environment, initialize_model_parallel
from vllm.model_executor.layers.quantization.online.lm_head import lm_head_quant_method
from types import SimpleNamespace
vcfg = VllmConfig()
vcfg.model_config = SimpleNamespace(dtype=torch.bfloat16, is_moe=False)
with set_current_vllm_config(vcfg):
    init_distributed_environment(1, 0, "tcp://127.0.0.1:29512", 0)
    initialize_model_parallel(1, 1)

print("\n=== COLD-DRAM DENSE GEMM: MARLIN NVFP4 vs HUMMING SM121 (M=1, M=4) ===")
in_schema = HummingInputSchema(a_dtype=dtypes.bfloat16)
locks = torch.zeros(4 * 1024 * 1024, dtype=torch.int32, device="cuda")

shapes = [
    ("lm_head",       248320, 2048, [4],    1, 1),
    ("draft_short",    65536, 2048, [1],    3, 3),
    ("hc_down_256",      256, 8192, [4],    80, 4),
    ("hc_up_8192",      8192,  256, [4],    80, 4),
    ("lin_attn_qkv",    8192, 2048, [4],    30, 3),
    ("shared_gu",       1024, 2048, [4],    40, 4),
]

for sname, N, K, ms, mult_count, n_banks in shapes:
    # Build Marlin NVFP4 banks
    marlin_layers = []
    with set_current_vllm_config(vcfg):
        for _ in range(n_banks):
            qm = lm_head_quant_method("nvfp4")
            mod = torch.nn.Module()
            mod.tp_size = 1
            mod.params_dtype = torch.bfloat16
            mod.input_size_per_partition = K
            mod.output_size_per_partition = N
            qm.create_weights(mod, K, [N], K, N, torch.bfloat16)
            mod.weight = torch.nn.Parameter(torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02, requires_grad=False)
            qm.process_weights_after_loading(mod)
            marlin_layers.append((qm, mod))

    # Time Marlin NVFP4
    for M in ms:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        for i in range(6):
            qm, mod = marlin_layers[i % n_banks]
            _ = qm.apply(mod, x)
        torch.cuda.synchronize()
        iters = 40 if N > 100000 else 120
        t0 = time.perf_counter()
        for i in range(iters):
            qm, mod = marlin_layers[i % n_banks]
            _ = qm.apply(mod, x)
        torch.cuda.synchronize()
        us_marlin = (time.perf_counter() - t0) * 1e6 / iters
        bytes_nvfp4 = N * K * 4.5 / 8.0
        gbps_marlin = bytes_nvfp4 / (us_marlin * 1e3)
        print(f"{sname:14s} [{N:6d}x{K:4d}] M={M} | Marlin NVFP4: {us_marlin:7.1f}us ({mult_count:2d}x={us_marlin*mult_count/1000:5.2f}ms, {gbps_marlin:5.1f}GB/s)", end="")

        # Compare Humming variants (with H128 if K>=128)
        for hname, dt_str, gs, hbs in [
            ("u4g32", "uint4", 32, 128),
            ("u3g16", "uint3", 16, 128),
            ("u3g32", "uint3", 32, 128),
        ]:
            try:
                w_schema = HummingWeightSchema(
                    b_dtype=dt_str, bs_dtype="float8e4m3",
                    weight_scale_group_size=gs, weight_scale_2_type="channel",
                    has_zero_point=False, is_fp_zero_point=False, hadamard_block_size=hbs,
                )
                lc = prepare_layer_config(shape_n=N, shape_k=K, weight_schema=w_schema, input_schema=in_schema, pad_n_to_multiple=256, pad_k_to_multiple=128, torch_dtype=torch.bfloat16)
                hbanks = []
                for _ in range(n_banks):
                    rw = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * 0.02
                    q, sc, _, s2 = quantize_weight(rw, w_schema.b_dtype, dtypes.float8e4m3, gs, has_zero_point=False, weight_scale_2_type="channel", pack=True)
                    hbanks.append(transform_humming_tensors(lc, {"weight": q, "weight_scale": sc, "weight_scale_2": s2.to(torch.bfloat16)}))
                cfg = get_heuristics_config(lc, shape_m=M, gemm_type=GemmType.DENSE)
                out = torch.empty(M, N, device="cuda", dtype=torch.bfloat16)
                cc = {"gemm_type": "dense"}
                def run_h(bi):
                    t = hbanks[bi]
                    xr = ops.process_input(x, hadamard_block_size=hbs)[0] if hbs > 1 else x
                    humming_forward(lc, inputs=xr, weight=t["weight"], weight_scale=t["weight_scale"], weight_scale_2=t["weight_scale_2"], outputs=out, locks=locks, compute_config=cc, tuning_config=cfg)
                for i in range(6): run_h(i % n_banks)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for i in range(iters): run_h(i % n_banks)
                torch.cuda.synchronize()
                us_h = (time.perf_counter() - t0) * 1e6 / iters
                print(f" | {hname}: {us_h:6.1f}us ({us_h*mult_count/1000:5.2f}ms)", end="")
                del hbanks
            except Exception as e:
                print(f" | {hname}: ERR({type(e).__name__}:{str(e)[:40]})", end="")
        print()
    del marlin_layers
    torch.cuda.empty_cache()
