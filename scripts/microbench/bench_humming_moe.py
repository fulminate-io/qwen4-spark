import glob, json, os, time
import torch
import humming
from humming import ops, dtypes
from humming.schema.humming import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_layer_config, transform_humming_tensors
from humming.utils.weight import quantize_weight, dequantize_weight, encode_e5m3_scale
from humming.config import GemmType
from humming.forward import humming_forward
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
    if s_key in idx:
        with safe_open(os.path.join(snap, idx[s_key]), framework="pt", device="cuda") as f:
            s = f.get_tensor(s_key)
        if w.ndim == 3:
            w, s = w[:32], s[:32]
            E, N, K = w.shape
            wf = w.float().view(E, N // 128, 128, K // 128, 128)
            sf = s.float().view(E, N // 128, 1, K // 128, 1)
            return (wf * sf).view(E, N, K).to(torch.bfloat16)
        else:
            N, K = w.shape
            wf = w.float().view(N // 128, 128, K // 128, 128)
            sf = s.float().view(N // 128, 1, K // 128, 1)
            return (wf * sf).view(N, K).to(torch.bfloat16)
    return (w[:32] if w.ndim == 3 else w).to(torch.bfloat16)

l10_keys = [k for k in idx if "layers.10.mlp.experts" in k and not k.endswith("_scale_inv")]
print("Sample L10 expert keys:", sorted(l10_keys)[:6])
stacked_w13 = [k for k in l10_keys if "gate_up_proj" in k]
if stacked_w13:
    w13_real = load_fp8_tensor(stacked_w13[0])
    w2_real = load_fp8_tensor([k for k in l10_keys if "down_proj" in k][0])
else:
    g_list, u_list, d_list = [], [], []
    pref = sorted(l10_keys)[0].split(".experts.")[0] + ".experts"
    for e in range(32):
        g_list.append(load_fp8_tensor(f"{pref}.{e}.gate_proj.weight"))
        u_list.append(load_fp8_tensor(f"{pref}.{e}.up_proj.weight"))
        d_list.append(load_fp8_tensor(f"{pref}.{e}.down_proj.weight"))
    w13_real = torch.cat([torch.stack(g_list), torch.stack(u_list)], dim=1).contiguous()
    w2_real = torch.stack(d_list).contiguous()
print(f"Loaded real L10 weights: w13={tuple(w13_real.shape)}, w2={tuple(w2_real.shape)}")

def hadamard_mat(n, device="cuda"):
    H = torch.tensor([[1.0]], device=device)
    while H.shape[0] < n:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    return (H / (n ** 0.5)).to(torch.bfloat16)

H128 = hadamard_mat(128)
def rot_h128(w):
    E, N, K = w.shape
    return (w.view(E, N, K // 128, 128) @ H128.T).view(E, N, K).contiguous()

w13_h = rot_h128(w13_real)
w2_h = rot_h128(w2_real)

# 1) Probe exact dequant levels of humming dtypes
print("\n=== PROBE HUMMING QUANT/DEQUANT LEVELS ===")
g = torch.randn(1, 64, 32, device="cuda", dtype=torch.bfloat16)
for dt_str, has_zp, fp_zp in [
    ("uint3", True, False),
    ("uint3", True, True),
    ("uint3", False, False),
    ("int3", False, False),
    ("float3e0m2", False, False),
    ("uint4", False, False),
    ("float4e2m1", False, False),
]:
    try:
        dt = dtypes.DataType.from_str(dt_str)
        q, sc, zp, _ = quantize_weight(g, dt, dtypes.bfloat16, 32, has_zero_point=has_zp, is_fp_zero_point=fp_zp)
        dq = dequantize_weight(q, sc, zp, None, dt, packed=False)
        rel = (dq.float() - g.float()).norm() / g.float().norm()
        uvals = torch.unique(q).tolist()
        # Check normalized dequant values for row 0
        norm_dq = sorted(set([round(x, 3) for x in (dq[0, 0].float() / sc[0, 0, 0].float()).tolist()]))
        print(f"{dt_str:11s} zp={str(has_zp):5s} fpzp={str(fp_zp):5s} | rel={rel:.4f} | q_uniq={uvals} | dq/sc[0]={norm_dq}")
    except Exception as e:
        print(f"{dt_str:11s} zp={str(has_zp):5s} fpzp={str(fp_zp):5s} | ERR: {e}")

# 2) Test TRUE MSE clipping vs minmax on real w13_h and w2_h
def mse_clip_sym(w, gs, levels_half):
    # Symmetric clipping: clamp to [-c, +c] minimizing MSE against symmetric grid
    E, N, K = w.shape
    g = w.float().reshape(-1, gs)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    best_err = torch.full((g.shape[0], 1), float("inf"), device=w.device)
    best_c = amax.clone()
    for r in (0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00):
        c = r * amax
        sc = c / levels_half
        # mid-riser symmetric: e.g. for uint3 sym levels are -3.5..+3.5 -> shift by +3.5, round, -3.5
        if levels_half == 3.5:
            q = (g.clamp(-c, c) / sc + 3.5).round().clamp(0.0, 7.0) - 3.5
        elif levels_half == 7.5:
            q = (g.clamp(-c, c) / sc + 7.5).round().clamp(0.0, 15.0) - 7.5
        else:
            q = (g.clamp(-c, c) / sc).round().clamp(-levels_half, levels_half)
        err = (g - q * sc).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_c = torch.where(better, c, best_c)
    return g.clamp(-best_c, best_c).to(w.dtype).reshape(E, N, K)

def mse_clip_asym_fpzp(w, gs):
    E, N, K = w.shape
    g = w.float().reshape(-1, gs)
    wmin = g.amin(dim=-1, keepdim=True)
    wmax = g.amax(dim=-1, keepdim=True)
    mid = 0.5 * (wmin + wmax)
    half = 0.5 * (wmax - wmin)
    best_err = torch.full((g.shape[0], 1), float("inf"), device=w.device)
    best_lo = wmin.clone()
    best_hi = wmax.clone()
    for r in (0.68, 0.74, 0.80, 0.86, 0.92, 0.96, 1.00):
        lo = mid - r * half
        hi = mid + r * half
        sc = ((hi - lo) / 7.0).clamp(min=1e-12)
        q = ((g.clamp(lo, hi) - lo) / sc).round().clamp(0.0, 7.0)
        err = (g - (q * sc + lo)).pow(2).sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_lo = torch.where(better, lo, best_lo)
        best_hi = torch.where(better, hi, best_hi)
    return g.clamp(best_lo, best_hi).to(w.dtype).reshape(E, N, K)

def quant_direct_mse_intzp_u3(w, gs, sc_dt, ws2_type):
    """Exact MSE-optimal uint3 asymmetric with INTEGER zp in {0..7}, matching humming dequant (q - zp) * sc."""
    E, N, K = w.shape
    g = w.float().reshape(-1, gs)
    wmin = g.amin(dim=-1, keepdim=True)
    wmax = g.amax(dim=-1, keepdim=True)
    best_err = torch.full((g.shape[0], 1), float("inf"), device=w.device)
    best_q = torch.zeros_like(g)
    best_sc = torch.ones((g.shape[0], 1), device=w.device)
    best_zp = torch.zeros((g.shape[0], 1), device=w.device)
    # Try integer zp in {2, 3, 4, 5} and scale ratios covering min/max
    for zp_val in (2.0, 3.0, 4.0, 5.0):
        # Required scale to cover both sides without clipping:
        s_neg = (-wmin / max(zp_val, 1.0)).clamp(min=0.0)
        s_pos = (wmax / max(7.0 - zp_val, 1.0)).clamp(min=0.0)
        s_max = torch.maximum(s_neg, s_pos).clamp(min=1e-12)
        for r in (0.68, 0.74, 0.80, 0.86, 0.92, 0.96, 1.00):
            sc = r * s_max
            q = (g / sc + zp_val).round().clamp(0.0, 7.0)
            err = (g - (q - zp_val) * sc).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
            best_sc = torch.where(better, sc, best_sc)
            best_zp = torch.where(better, torch.full_like(best_zp, zp_val), best_zp)
    q_i32 = best_q.to(torch.int32).reshape(E, N, K)
    zp_i32 = best_zp.to(torch.int32).reshape(E, N, K // gs)
    ws_f32 = best_sc.reshape(E, N, K // gs)
    ws2 = None
    if ws2_type == "channel":
        ws2 = torch.maximum(ws_f32.abs().amax(-1) / 448.0, ws_f32.abs().mean(-1))
        ws = (ws_f32 / ws2.unsqueeze(-1)).to(torch.float8_e4m3fn)
        ws2 = ws2.to(torch.bfloat16)
    elif sc_dt == dtypes.bfloat16:
        ws = ws_f32.to(torch.bfloat16)
    elif sc_dt == dtypes.float8e5m3:
        ws = encode_e5m3_scale(ws_f32)
    return q_i32, ws, zp_i32, ws2

def quant_direct_mse_sym_u3(w, gs, sc_dt, ws2_type, allow_neg=True):
    """Exact MSE-optimal uint3 symmetric (levels (q-4)*sc, optionally negative sc -> [-3..4])."""
    E, N, K = w.shape
    g = w.float().reshape(-1, gs)
    wmin = g.amin(dim=-1, keepdim=True)
    wmax = g.amax(dim=-1, keepdim=True)
    best_err = torch.full((g.shape[0], 1), float("inf"), device=w.device)
    best_q = torch.zeros_like(g)
    best_sc = torch.ones((g.shape[0], 1), device=w.device)
    signs = (1.0, -1.0) if allow_neg else (1.0,)
    for sgn in signs:
        if sgn > 0:
            s_max = torch.maximum(-wmin / 4.0, wmax / 3.0).clamp(min=1e-12)
        else:
            s_max = torch.maximum(-wmin / 3.0, wmax / 4.0).clamp(min=1e-12)
        for r in (0.64, 0.70, 0.76, 0.82, 0.88, 0.94, 1.00):
            sc = sgn * r * s_max
            q = (g / sc + 4.0).round().clamp(0.0, 7.0)
            err = (g - (q - 4.0) * sc).pow(2).sum(dim=-1, keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_q = torch.where(better, q, best_q)
            best_sc = torch.where(better, sc, best_sc)
    q_i32 = best_q.to(torch.int32).reshape(E, N, K)
    ws_f32 = best_sc.reshape(E, N, K // gs)
    ws2 = None
    if ws2_type == "channel":
        ws2 = torch.maximum(ws_f32.abs().amax(-1) / 448.0, ws_f32.abs().mean(-1))
        ws = (ws_f32 / ws2.unsqueeze(-1)).to(torch.float8_e4m3fn)
        ws2 = ws2.to(torch.bfloat16)
    elif sc_dt == dtypes.bfloat16:
        ws = ws_f32.to(torch.bfloat16)
    elif sc_dt == dtypes.float8e5m3:
        ws = encode_e5m3_scale(ws_f32)
    return q_i32, ws, None, ws2

print("\n=== REAL QWEN4 L10 ACCURACY + COLD-DRAM GB10 SPEED (M=4, 32, 2048) ===")
E_FULL, K, N = 256, 2048, 512
TOPK = 8
N_BANKS = 3
in_schema = HummingInputSchema(a_dtype=dtypes.bfloat16)

# First check direct integer-zp MSE accuracy on L10!
q13, s13, zp13, s2_13 = quant_direct_mse_intzp_u3(w13_h, 32, dtypes.float8e4m3, "channel")
dq13 = dequantize_weight(q13, s13, zp13, s2_13, dtypes.uint3, packed=False)
q2, s2, zp2, s2_2 = quant_direct_mse_intzp_u3(w2_h, 32, dtypes.float8e4m3, "channel")
dq2 = dequantize_weight(q2, s2, zp2, s2_2, dtypes.uint3, packed=False)
print(f"DIRECT MSE int_zp u3 g32 fp8_c | w13 L2={((dq13.float()-w13_h.float()).norm()/w13_h.float().norm()).item():.4f} cos={torch.nn.functional.cosine_similarity(dq13.float().flatten(), w13_h.float().flatten(), dim=0).item():.5f} | w2 L2={((dq2.float()-w2_h.float()).norm()/w2_h.float().norm()).item():.4f} cos={torch.nn.functional.cosine_similarity(dq2.float().flatten(), w2_h.float().flatten(), dim=0).item():.5f}")
for gs_t in (32, 16):
    q13s, s13s, _, s2_13s = quant_direct_mse_sym_u3(w13_h, gs_t, dtypes.float8e4m3, "channel", allow_neg=True)
    dq13s = dequantize_weight(q13s, s13s, None, s2_13s, dtypes.uint3, packed=False)
    q2s, s2s, _, s2_2s = quant_direct_mse_sym_u3(w2_h, gs_t, dtypes.float8e4m3, "channel", allow_neg=True)
    dq2s = dequantize_weight(q2s, s2s, None, s2_2s, dtypes.uint3, packed=False)
    print(f"DIRECT MSE sym_neg u3 g{gs_t:2d} fp8_c| w13 L2={((dq13s.float()-w13_h.float()).norm()/w13_h.float().norm()).item():.4f} cos={torch.nn.functional.cosine_similarity(dq13s.float().flatten(), w13_h.float().flatten(), dim=0).item():.5f} | w2 L2={((dq2s.float()-w2_h.float()).norm()/w2_h.float().norm()).item():.4f} cos={torch.nn.functional.cosine_similarity(dq2s.float().flatten(), w2_h.float().flatten(), dim=0).item():.5f}")

def eval_config(name, dt_str, sc_str, gs, has_zp, fp_zp, ws2_type, use_h128=True, clip_mode="none"):
    dt = dtypes.DataType.from_str(dt_str)
    sc_dt = dtypes.DataType.from_str(sc_str)
    w13_in = w13_h if use_h128 else w13_real
    w2_in = w2_h if use_h128 else w2_real

    def quant_dequant(w):
        if clip_mode == "asym_fpzp":
            wc = mse_clip_asym_fpzp(w, gs)
        elif clip_mode == "sym_u3":
            wc = mse_clip_sym(w, gs, 3.5)
        elif clip_mode == "sym_f3":
            wc = mse_clip_sym(w, gs, 3.0)
        elif clip_mode == "sym_u4":
            wc = mse_clip_sym(w, gs, 7.5)
        else:
            wc = w
        q, sc, zp, s2 = quantize_weight(
            wc, dt, sc_dt, gs,
            has_zero_point=has_zp, is_fp_zero_point=fp_zp,
            weight_scale_2_type=ws2_type, pack=False,
        )
        if s2 is not None and s2.dtype == torch.float32:
            s2 = s2.to(torch.bfloat16)
        dq = dequantize_weight(q, sc, zp, s2, dt, packed=False)
        rel = (dq.float() - w.float()).norm() / w.float().norm()
        cos = torch.nn.functional.cosine_similarity(dq.float().flatten(), w.float().flatten(), dim=0).item()
        return rel.item(), cos

    try:
        r13, c13 = quant_dequant(w13_in)
        r2, c2 = quant_dequant(w2_in)
    except Exception as e:
        print(f"{name:30s} | QUANT ERR: {e}")
        return

    try:
        w_schema = HummingWeightSchema(
            b_dtype=dt_str,
            bs_dtype=sc_str,
            weight_scale_group_size=gs,
            weight_scale_2_type=ws2_type,
            has_zero_point=has_zp,
            is_fp_zero_point=fp_zp,
            hadamard_block_size=128 if use_h128 else 0,
        )
        if not w_schema.is_compatible_with(in_schema, torch.bfloat16):
            print(f"{name:30s} | INCOMPATIBLE SCHEMA | w13 L2={r13:.4f} cos={c13:.5f} | w2 L2={r2:.4f} cos={c2:.5f}")
            return

        lc13 = prepare_layer_config(shape_n=2*N, shape_k=K, weight_schema=w_schema, input_schema=in_schema, num_experts=E_FULL, pad_n_to_multiple=256, pad_k_to_multiple=128, torch_dtype=torch.bfloat16)
        lc2 = prepare_layer_config(shape_n=K, shape_k=N, weight_schema=w_schema, input_schema=in_schema, num_experts=E_FULL, pad_n_to_multiple=256, pad_k_to_multiple=128, torch_dtype=torch.bfloat16)

        banks = []
        for _ in range(N_BANKS):
            rw13 = torch.randn(E_FULL, 2 * N, K, device="cuda", dtype=torch.bfloat16) * 0.02
            rw2 = torch.randn(E_FULL, K, N, device="cuda", dtype=torch.bfloat16) * 0.02
            q13, sc13, zp13, s2_13 = quantize_weight(rw13, w_schema.b_dtype, sc_dt, gs, has_zero_point=has_zp, is_fp_zero_point=fp_zp, weight_scale_2_type=ws2_type, pack=True)
            q2, sc2, zp2, s2_2 = quantize_weight(rw2, w_schema.b_dtype, sc_dt, gs, has_zero_point=has_zp, is_fp_zero_point=fp_zp, weight_scale_2_type=ws2_type, pack=True)
            if s2_13 is not None and s2_13.dtype == torch.float32: s2_13 = s2_13.to(torch.bfloat16)
            if s2_2 is not None and s2_2.dtype == torch.float32: s2_2 = s2_2.to(torch.bfloat16)
            d13 = {"weight": q13, "weight_scale": sc13}
            if zp13 is not None: d13["zero_point"] = zp13
            if s2_13 is not None: d13["weight_scale_2"] = s2_13
            d2 = {"weight": q2, "weight_scale": sc2}
            if zp2 is not None: d2["zero_point"] = zp2
            if s2_2 is not None: d2["weight_scale_2"] = s2_2
            t13 = transform_humming_tensors(lc13, d13)
            t2 = transform_humming_tensors(lc2, d2)
            banks.append((t13, t2))

        timings = {}
        for M in [4, 32, 2048]:
            x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16)
            topk_ids = torch.randint(0, E_FULL, (M, TOPK), device="cuda", dtype=torch.int32)
            cfg13 = get_heuristics_config(lc13, shape_m=M * TOPK, gemm_type=GemmType.INDEXED)
            bm13 = cfg13["block_shape"][0]
            cfg2 = get_heuristics_config(lc2, shape_m=M * TOPK, gemm_type=GemmType.INDEXED)
            bm2 = cfg2["block_shape"][0]
            sorted_ids13, expert_ids13, num_tokens13 = moe_align_block_size(topk_ids, bm13, E_FULL)
            sorted_ids2, expert_ids2, num_tokens2 = moe_align_block_size(topk_ids, bm2, E_FULL)
            out13 = torch.empty(M * TOPK, 2 * N, device="cuda", dtype=torch.bfloat16)
            mid = torch.empty(M * TOPK, N, device="cuda", dtype=torch.bfloat16)
            out2 = torch.empty(M * TOPK, K, device="cuda", dtype=torch.bfloat16)

            from humming.config import ActivationType
            act_val = next((a.value for a in ActivationType if "glu" in a.value.lower() or "silu" in a.value.lower()), None)
            cc_idx = {"gemm_type": "indexed"}
            locks = torch.zeros(4 * 1024 * 1024, dtype=torch.int32, device="cuda")
            def run_one(bi):
                t13, t2 = banks[bi]
                x_in = ops.process_input(x, hadamard_block_size=128)[0] if use_h128 else x
                humming_forward(
                    lc13,
                    inputs=x_in,
                    weight=t13["weight"],
                    weight_scale=t13.get("weight_scale"),
                    zero_point=t13.get("zero_point"),
                    weight_scale_2=t13.get("weight_scale_2"),
                    outputs=out13,
                    locks=locks,
                    sorted_ids=sorted_ids13, expert_ids=expert_ids13, num_tokens_padded=num_tokens13,
                    top_k=TOPK, valid_shape_m=M * TOPK, compute_config=cc_idx,
                )
                if act_val is not None:
                    mid_in = ops.process_input(out13, outputs=mid, activation_type=act_val, hadamard_block_size=128 if use_h128 else None)[0]
                else:
                    mid_in = ops.process_input(mid, hadamard_block_size=128)[0] if use_h128 else mid
                humming_forward(
                    lc2,
                    inputs=mid_in,
                    weight=t2["weight"],
                    weight_scale=t2.get("weight_scale"),
                    zero_point=t2.get("zero_point"),
                    weight_scale_2=t2.get("weight_scale_2"),
                    outputs=out2,
                    locks=locks,
                    sorted_ids=sorted_ids2, expert_ids=expert_ids2, num_tokens_padded=num_tokens2,
                    top_k=1, valid_shape_m=M * TOPK, compute_config=cc_idx,
                )

            for i in range(6): run_one(i % N_BANKS)
            torch.cuda.synchronize()
            iters = 60 if M <= 32 else 15
            t0 = time.perf_counter()
            for i in range(iters): run_one(i % N_BANKS)
            torch.cuda.synchronize()
            timings[M] = (time.perf_counter() - t0) * 1e6 / iters

        print(f"{name:30s} | M4={timings[4]:6.1f}us (40x={timings[4]*0.04:5.2f}ms) M32={timings[32]:6.1f}us M2048={timings[2048]:6.1f}us | w13 L2={r13:.4f} cos={c13:.5f} | w2 L2={r2:.4f} cos={c2:.5f}")
    except Exception as e:
        print(f"{name:30s} | KERNEL ERR: {type(e).__name__}: {str(e)[:120]} | w13 L2={r13:.4f} cos={c13:.5f} | w2 L2={r2:.4f} cos={c2:.5f}")
    finally:
        torch.cuda.empty_cache()

configs = [
    ("u3_asym_g32_fp8_c_intzp(I18)", "uint3",      "float8e4m3", 32, True,  False, "channel", True, "asym_fpzp"),
    ("u3_sym_g32_fp8_c",             "uint3",      "float8e4m3", 32, False, False, "channel", True, "none"),
    ("u3_sym_g32_bf16",              "uint3",      "bfloat16",   32, False, False, None,      True, "none"),
    ("u3_sym_g16_fp8_c",             "uint3",      "float8e4m3", 16, False, False, "channel", True, "none"),
    ("u3_sym_g16_bf16",              "uint3",      "bfloat16",   16, False, False, None,      True, "none"),
    ("u3_fpzp_g32_fp8_c",            "uint3",      "float8e4m3", 32, True,  True,  "channel", True, "asym_fpzp"),
    ("u3_fpzp_g64_bf16",             "uint3",      "bfloat16",   64, True,  True,  None,      True, "asym_fpzp"),
    ("u4_sym_g64_bf16",              "uint4",      "bfloat16",   64, False, False, None,      True, "sym_u4"),
    ("u4_sym_g32_fp8_c",             "uint4",      "float8e4m3", 32, False, False, "channel", True, "sym_u4"),
    ("u4_sym_g64_fp8_c",             "uint4",      "float8e4m3", 64, False, False, "channel", True, "sym_u4"),
    ("f4e2m1_g32_e8m0_h128",         "float4e2m1", "float8e8m0", 32, False, False, None,      True, "none"),
]
for c in configs:
    eval_config(*c)
