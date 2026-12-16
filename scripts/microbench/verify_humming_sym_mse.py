import glob, json, os, time
import torch
from humming import ops, dtypes
from humming.config import GemmType
from humming.forward import humming_forward
from humming.schema.humming import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_layer_config, transform_humming_tensors
from humming.utils.weight import dequantize_weight
from humming.tune import get_heuristics_config
from safetensors import safe_open
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

model_dir = "/root/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots"
snap = sorted(glob.glob(os.path.join(model_dir, "*")))[-1]
idx = json.load(open(os.path.join(snap, "model.safetensors.index.json")))["weight_map"]

def load_fp8_tensor(key):
    s_key = f"{key}_scale_inv"
    with safe_open(os.path.join(snap, idx[key]), framework="pt", device="cuda") as f:
        w = f.get_tensor(key)
    with safe_open(os.path.join(snap, idx[s_key]), framework="pt", device="cuda") as f:
        s = f.get_tensor(s_key)
    N, K = w.shape
    return (w.float().view(N // 128, 128, K // 128, 128) * s.float().view(N // 128, 1, K // 128, 1)).view(N, K).to(torch.bfloat16)

l10_keys = [k for k in idx if "layers.10.mlp.experts" in k and not k.endswith("_scale_inv")]
pref = sorted(l10_keys)[0].split(".experts.")[0] + ".experts"
g_list, u_list, d_list = [], [], []
for e in range(32):
    g_list.append(load_fp8_tensor(f"{pref}.{e}.gate_proj.weight"))
    u_list.append(load_fp8_tensor(f"{pref}.{e}.up_proj.weight"))
    d_list.append(load_fp8_tensor(f"{pref}.{e}.down_proj.weight"))
w13_real = torch.cat([torch.stack(g_list), torch.stack(u_list)], dim=1).contiguous()
w2_real = torch.stack(d_list).contiguous()

def hadamard_mat(n, device="cuda"):
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / (n ** 0.5)).to(torch.bfloat16)

H128 = hadamard_mat(128)
def rot_h128(w):
    E, N, K = w.shape
    return (w.view(E, N, K // 128, 128) @ H128.T).view(E, N, K).contiguous()

def quant_mse_sym_fp8c(w, bits, gs, allow_neg=True, requant_q=True):
    """Exact MSE-optimal uint{bits} symmetric with signed float8e4m3 + BF16 channel scale."""
    E, N, K = w.shape
    mid = float(1 << (bits - 1))   # 4.0 for u3, 8.0 for u4
    qmax = float((1 << bits) - 1)  # 7.0 for u3, 15.0 for u4
    pos_max = mid - 1.0            # 3.0 for u3, 7.0 for u4
    neg_max = mid                  # 4.0 for u3, 8.0 for u4
    g = w.float().reshape(-1, gs)
    wmin = g.amin(dim=-1, keepdim=True)
    wmax = g.amax(dim=-1, keepdim=True)
    best_err = torch.full((g.shape[0], 1), float("inf"), device=w.device)
    best_q = torch.zeros_like(g)
    best_sc = torch.ones((g.shape[0], 1), device=w.device)
    signs = (1.0, -1.0) if allow_neg else (1.0,)
    ratios = (0.60, 0.66, 0.72, 0.77, 0.82, 0.86, 0.90, 0.94, 0.97, 1.00) if bits == 3 else (0.76, 0.82, 0.88, 0.92, 0.96, 1.00)
    for sgn in signs:
        if sgn > 0:
            s_max = torch.maximum(-wmin / neg_max, wmax / pos_max).clamp(min=1e-12)
        else:
            s_max = torch.maximum(-wmin / pos_max, wmax / neg_max).clamp(min=1e-12)
        for r in ratios:
            sc = sgn * r * s_max
            q = (g / sc + mid).round().clamp(0.0, qmax)
            err = (g - (q - mid) * sc).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
            best_sc = torch.where(better, sc, best_sc)
    ws_f32 = best_sc.reshape(E, N, K // gs)
    ws2 = torch.maximum(ws_f32.abs().amax(-1) / 448.0, ws_f32.abs().mean(-1)).clamp(min=1e-12)
    ws_fp8 = (ws_f32 / ws2.unsqueeze(-1)).to(torch.float8_e4m3fn)
    ws2_bf = ws2.to(torch.bfloat16)
    if requant_q:
        sc_eff = (ws_fp8.float() * ws2_bf.float().unsqueeze(-1)).reshape(-1, 1)
        sc_safe = torch.where(sc_eff.abs() < 1e-12, torch.full_like(sc_eff, 1e-12), sc_eff)
        best_q = (g / sc_safe + mid).round().clamp(0.0, qmax)
    q_i32 = best_q.to(torch.int32).reshape(E, N, K)
    return q_i32, ws_fp8, ws2_bf

in_schema = HummingInputSchema(a_dtype=dtypes.bfloat16)
w13_h = rot_h128(w13_real)
w2_h = rot_h128(w2_real)

for name, bits, gs, allow_neg in [
    ("u3_sym_g16_fp8_c_neg", 3, 16, True),
    ("u3_sym_g16_fp8_c_pos", 3, 16, False),
    ("u3_sym_g32_fp8_c_neg", 3, 32, True),
    ("u4_sym_g32_fp8_c_neg", 4, 32, True),
    ("u4_sym_g64_fp8_c_neg", 4, 64, True),
]:
    dt_str = f"uint{bits}"
    dt = dtypes.DataType.from_str(dt_str)
    q13, s13, s2_13 = quant_mse_sym_fp8c(w13_h, bits, gs, allow_neg=allow_neg, requant_q=True)
    dq13 = dequantize_weight(q13, s13, None, s2_13, dt, packed=False)
    rel13 = (dq13.float() - w13_h.float()).norm() / w13_h.float().norm()
    cos13 = torch.nn.functional.cosine_similarity(dq13.float().flatten(), w13_h.float().flatten(), dim=0).item()
    neg_frac = (s13.float() < 0).float().mean().item()

    # Verify EXACT kernel numerical accuracy vs PyTorch dequant matmul (including H128 input rotation!)
    w_schema = HummingWeightSchema(
        b_dtype=dt_str, bs_dtype="float8e4m3",
        weight_scale_group_size=gs, weight_scale_2_type="channel",
        has_zero_point=False, is_fp_zero_point=False, hadamard_block_size=128,
    )
    lc = prepare_layer_config(shape_n=1024, shape_k=2048, weight_schema=w_schema, input_schema=in_schema, num_experts=32, pad_n_to_multiple=256, pad_k_to_multiple=128, torch_dtype=torch.bfloat16)
    q13_packed = ops.pack_weight(q13, bits)
    t13 = transform_humming_tensors(lc, {"weight": q13_packed, "weight_scale": s13, "weight_scale_2": s2_13})

    M, TOPK = 4, 8
    x = torch.randn(M, 2048, device="cuda", dtype=torch.bfloat16)
    topk_ids = torch.arange(M * TOPK, device="cuda", dtype=torch.int32).view(M, TOPK) % 32
    cfg = get_heuristics_config(lc, shape_m=M * TOPK, gemm_type=GemmType.INDEXED)
    bm = cfg["block_shape"][0]
    sorted_ids, expert_ids, num_tokens = moe_align_block_size(topk_ids, bm, 32)
    out = torch.empty(M * TOPK, 1024, device="cuda", dtype=torch.bfloat16)
    locks = torch.zeros(4 * 1024 * 1024, dtype=torch.int32, device="cuda")
    x_rot = ops.process_input(x, hadamard_block_size=128)[0]
    humming_forward(
        lc, inputs=x_rot, weight=t13["weight"], weight_scale=t13["weight_scale"], weight_scale_2=t13["weight_scale_2"],
        outputs=out, locks=locks, sorted_ids=sorted_ids, expert_ids=expert_ids, num_tokens_padded=num_tokens,
        top_k=TOPK, valid_shape_m=M * TOPK, compute_config={"gemm_type": "indexed"}, tuning_config=cfg,
    )
    # Reference: x_rot @ dq13[e].T
    ref = torch.empty_like(out)
    for m in range(M):
        for k_i in range(TOPK):
            e = topk_ids[m, k_i].item()
            ref[m * TOPK + k_i] = (x_rot[m:m+1].float() @ dq13[e].float().T).to(torch.bfloat16).squeeze(0)
    kern_err = (out.float() - ref.float()).norm() / ref.float().norm()
    # Also check vs unquantized real weight: x @ w13_real[e].T
    ref_orig = torch.empty_like(out)
    for m in range(M):
        for k_i in range(TOPK):
            e = topk_ids[m, k_i].item()
            ref_orig[m * TOPK + k_i] = (x[m:m+1].float() @ w13_real[e].float().T).to(torch.bfloat16).squeeze(0)
    e2e_err = (out.float() - ref_orig.float()).norm() / ref_orig.float().norm()
    print(f"{name:22s} | w13 L2={rel13:.4f} cos={cos13:.5f} neg_sc={neg_frac:.2f} | KERN_VS_DEQ={kern_err:.5f} | KERN_VS_ORIG={e2e_err:.4f} | bm={bm} cfg={cfg}")

# Now time exact HummingIndexedExperts tuning_config (with tuning_config PASSED!) on full 256 experts x 3 banks
print("\n=== FULL 256-EXPERT COLD-DRAM TIMING WITH TUNING_CONFIG PASSED ===")
E_FULL, K, N, TOPK, N_BANKS = 256, 2048, 512, 8, 3
for name, dt_str, gs, has_zp in [
    ("u3_asym_g32_intzp(I18)", "uint3", 32, True),
    ("u3_sym_g32_fp8_c",       "uint3", 32, False),
    ("u3_sym_g16_fp8_c",       "uint3", 16, False),
    ("u4_sym_g32_fp8_c",       "uint4", 32, False),
    ("u4_sym_g64_fp8_c",       "uint4", 64, False),
]:
    w_schema = HummingWeightSchema(
        b_dtype=dt_str, bs_dtype="float8e4m3",
        weight_scale_group_size=gs, weight_scale_2_type="channel",
        has_zero_point=has_zp, is_fp_zero_point=False, hadamard_block_size=128,
    )
    lc13 = prepare_layer_config(shape_n=2*N, shape_k=K, weight_schema=w_schema, input_schema=in_schema, num_experts=E_FULL, pad_n_to_multiple=256, pad_k_to_multiple=128, torch_dtype=torch.bfloat16)
    lc2 = prepare_layer_config(shape_n=K, shape_k=N, weight_schema=w_schema, input_schema=in_schema, num_experts=E_FULL, pad_n_to_multiple=256, pad_k_to_multiple=128, torch_dtype=torch.bfloat16)
    from humming.utils.weight import quantize_weight
    banks = []
    for _ in range(N_BANKS):
        rw13 = torch.randn(E_FULL, 2*N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        rw2 = torch.randn(E_FULL, K, N, device="cuda", dtype=torch.bfloat16) * 0.02
        q13, sc13, zp13, s2_13 = quantize_weight(rw13, w_schema.b_dtype, dtypes.float8e4m3, gs, has_zero_point=has_zp, weight_scale_2_type="channel", pack=True)
        q2, sc2, zp2, s2_2 = quantize_weight(rw2, w_schema.b_dtype, dtypes.float8e4m3, gs, has_zero_point=has_zp, weight_scale_2_type="channel", pack=True)
        d13 = {"weight": q13, "weight_scale": sc13, "weight_scale_2": s2_13.to(torch.bfloat16)}
        if zp13 is not None: d13["zero_point"] = zp13
        d2 = {"weight": q2, "weight_scale": sc2, "weight_scale_2": s2_2.to(torch.bfloat16)}
        if zp2 is not None: d2["zero_point"] = zp2
        banks.append((transform_humming_tensors(lc13, d13), transform_humming_tensors(lc2, d2)))

    locks = torch.zeros(4 * 1024 * 1024, dtype=torch.int32, device="cuda")
    res = {}
    for M in [4, 32, 2048]:
        x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.randint(0, E_FULL, (M, TOPK), device="cuda", dtype=torch.int32)
        cfg13 = get_heuristics_config(lc13, shape_m=M * TOPK, gemm_type=GemmType.INDEXED)
        cfg2 = get_heuristics_config(lc2, shape_m=M * TOPK, gemm_type=GemmType.INDEXED)
        s13, e13, n13 = moe_align_block_size(topk_ids, cfg13["block_shape"][0], E_FULL)
        s2, e2, n2 = moe_align_block_size(topk_ids, cfg2["block_shape"][0], E_FULL)
        out13 = torch.empty(M * TOPK, 2 * N, device="cuda", dtype=torch.bfloat16)
        mid = torch.empty(M * TOPK, N, device="cuda", dtype=torch.bfloat16)
        out2 = torch.empty(M * TOPK, K, device="cuda", dtype=torch.bfloat16)
        cc = {"gemm_type": "indexed"}
        def run_one(bi):
            t13, t2 = banks[bi]
            xr = ops.process_input(x, hadamard_block_size=128)[0]
            humming_forward(lc13, inputs=xr, weight=t13["weight"], weight_scale=t13["weight_scale"], zero_point=t13.get("zero_point"), weight_scale_2=t13["weight_scale_2"], outputs=out13, locks=locks, sorted_ids=s13, expert_ids=e13, num_tokens_padded=n13, top_k=TOPK, valid_shape_m=M*TOPK, compute_config=cc, tuning_config=cfg13)
            mr = ops.process_input(mid, hadamard_block_size=128)[0]
            humming_forward(lc2, inputs=mr, weight=t2["weight"], weight_scale=t2["weight_scale"], zero_point=t2.get("zero_point"), weight_scale_2=t2["weight_scale_2"], outputs=out2, locks=locks, sorted_ids=s2, expert_ids=e2, num_tokens_padded=n2, top_k=1, valid_shape_m=M*TOPK, compute_config=cc, tuning_config=cfg2)
        for i in range(6): run_one(i % N_BANKS)
        torch.cuda.synchronize()
        iters = 60 if M <= 32 else 15
        t0 = time.perf_counter()
        for i in range(iters): run_one(i % N_BANKS)
        torch.cuda.synchronize()
        res[M] = (time.perf_counter() - t0) * 1e6 / iters
    print(f"{name:24s} | M4={res[4]:6.1f}us (40x={res[4]*0.04:5.2f}ms) | M32={res[32]:6.1f}us | M2048={res[2048]:6.1f}us")
    del banks
    torch.cuda.empty_cache()
