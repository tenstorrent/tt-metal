# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PREFILL cost model for Qwen4-35B-A3B on the QB2 (4 Blackhole chips, 1x4 ring). CPU only, stdlib only, a PLAN not a measurement.

Per layer type (GDN, QSA, MoE, HC) and per chunk of M tokens (= U users x Tc tokens per user): FLOPs, DRAM bytes, comm bytes per chip, and a time
= max(compute, DRAM stream) per matmul + elementwise bytes + GDN scan (chunk_gated_delta_rule device-time model) + collectives (ring model).
Tags in the constants: [M] measured on this box, [R] read from the repo (tech report / measured sibling), [C] computed, [E] estimate.

Parallelism options (all keep the decode TP4 / EP4 / TP2xDP2 WEIGHT layout unless stated):
  A   TP4 + EP4, residual replicated, one all-reduce [M,2048] per sub-block (the decode design carried over)
  B   A with a SEQUENCE-SHARDED residual (Megatron sequence parallel): HC read/write on M/4 tokens per chip, the all-reduce becomes
      reduce-scatter (mixer/MoE out) + all-gather (HC-read output x). Same weights, same bytes on the links, 0 extra DRAM
  C2  SP4 everywhere: GDN/QSA/shared-expert weights replicated per chip (+~1 GiB), tokens sharded; routed experts stay EP4 (all-gather x, reduce-scatter out)
  C1  C2 with ALL 256 experts replicated per chip (+14.8 GiB), no MoE collective
Stacks (how well the ops are built): S0 = port of main's qwen38 slab recipe (stock ops, 128-token moe_compute calls, unfused HC/glue), calibrated
against the measured Qwen3.8 QB2 TP4 passes; S1 = planned (fused HC/glue, large-call MoE); S2 = roofline bound at measured peaks (unattainable).

Run: env -u TT_VISIBLE_DEVICES python prefill_cost_model.py   -> b6/prefill_cost_model.{json,txt}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

OUT = Path("/home/ttuser/ssinghal/qwen4_program/b6")
ROUTING = OUT / "prefill_routing.json"

# ------------------------------------------------------------------------------------------------ model dims
QWEN4 = dict(
    H=2048,
    L=40,
    n_gdn=30,
    n_qsa=10,
    E=256,
    K=8,
    I=512,
    S=4,
    R=256,
    hv=32,
    hqk=16,
    d=128,
    qh=16,
    kvh=2,
    qd=256,
    idx_h=4,
    idx_d=128,
    vocab=248320,
    gdn_cols_chip=3136,
    qsa_cols_chip=5248,
    expert_bytes_chip=132.1e6,
    hc_bytes_sub=8.9e6,
    gdn_in_full=26.9e6,
    gdn_out_full=8.9e6,
    qsa_proj_full=21.4e6,
    qsa_out_full=8.9e6,
    shared_full=3.34e6,
    gdn_in_chip=6.824e6,
    gdn_out_chip=2.2286e6,
    qsa_proj_chip=11.42e6,
    qsa_out_chip=4.457e6,
    shared_chip=0.836e6,
    shared_I_chip=128,
    router_bytes=1.05e6,
    experts_chip=64,
)
# Qwen3.8-Flash-Next (the measured sibling on this box type): 48 layers (36 GDN + 12 QSA), hidden 2560, GDN 16 qk / 48 v heads, QSA 24 q / 2 kv heads,
# 512 experts top-10 inter 640 (EP4: 128 per chip), shared 640 (TP4: 160 per chip), hc rank 320   [R: qwen38_flash_next/config.py]
QWEN38 = dict(
    H=2560,
    L=48,
    n_gdn=36,
    n_qsa=12,
    E=512,
    K=10,
    I=640,
    S=4,
    R=320,
    hv=48,
    hqk=16,
    d=128,
    qh=24,
    kvh=2,
    qd=256,
    idx_h=4,
    idx_d=128,
    vocab=248320,
    gdn_cols_chip=None,
    qsa_cols_chip=None,
    shared_I_chip=160,
    experts_chip=128,
)
for _m in (
    QWEN38,
):  # derived per-chip bytes (bf8 dense 1.0625 B, bfp4 experts 0.5625 B, ring padding x1.166 as measured for Qwen4: 132.1 / 113.2)
    H = _m["H"]
    _m["gdn_cols_chip"] = 32 * math.ceil(
        (2 * 512 + 1536 + 1536 + 32) / 32
    )  # q|k|v|z + a,b (per chip: 4 qk, 12 v heads x128)
    _m["qsa_cols_chip"] = 32 * math.ceil((_m["qh"] // 4 * 512 + 2 * 256 + 4 * 128 + 128) / 32)
    _m["gdn_in_chip"] = H * _m["gdn_cols_chip"] * 1.0625
    _m["gdn_out_chip"] = 1536 * H * 1.0625
    _m["qsa_proj_chip"] = H * _m["qsa_cols_chip"] * 1.0625
    _m["qsa_out_chip"] = (_m["qh"] // 4) * 256 * H * 1.0625
    _m["shared_chip"] = 3 * H * _m["shared_I_chip"] * 1.0625
    _m["expert_bytes_chip"] = _m["experts_chip"] * 3 * H * _m["I"] * 0.5625 * 1.166
    _m["hc_bytes_sub"] = (4 * H * (_m["R"] + 32) + _m["R"] * 4 * H) * 2.0
    _m["router_bytes"] = H * _m["E"] * 2.0

# ------------------------------------------------------------------------------------------------ hardware (per chip) and constants
HW = dict(
    bw_dense=474e9,  # [M] b1/PEAKS: stock DRAM-sharded pipeline matmul, bfp8, >= 71 MB (445 at 8.9 MB)
    bw_expert=446e9,  # [M] b2-experts: 3.97 us per 1.769 MB expert in moe_compute
    bw_elt=460e9,  # [M] b1/PEAKS: custom stream 511.5, read+write mix 463
    tf_dense=140.0,  # TFLOP/s bf16 act x bfp8 weight HiFi2 [M] 162 (no fp32 acc, prefill 2D config, M=4096 K=N=4096) / 125 (fp32 acc); x0.86 for K=2048 shapes [E]
    tf_hc=90.0,  # TFLOP/s HC GEMVs K=8192 N=288 and K=256 N=8192 (narrow) [E]
    tf_sdpa=60.0,  # TFLOP/s causal flash attention head_dim 256 [E] (no measurement; head_dim 256 on BH untested)
    r_eff=100.0,  # TFLOP/s expert_rows ring kernel when many rows per expert, bfp4 LoFi [E] (measured 2D LoFi 275; kernel at 1 row tile: stream-bound)
    link_ar=(
        4.4 + 3.9 * 2,
        86e9,
        0.88e-6,
    ),  # all_reduce ring N=4: fixed us, bytes/s, calibration vs measured 15.38 us @128 KB [R] CCL_bandwidth.md
    link_rs=(1.3 + 2.1 * 2, 82e9, 0.0),
    link_ag=(3.7 + 1.6 * 2, 95e9, 0.0),
    prog_floor_us=5.4,  # [M] b0 floor_add 5.36
    scan_chain_us=3.2,  # [R] test_chunk_gdn_fused_geometry: QB2 fused receiver step, Vtl=2 (2.63 + per-head slope)
    scan_item_us=0.264 * 1.10,  # [R] amortised us per (head, 32-token chunk) at BH=32: 540 us / (32 x 64), +10 % margin
    scan_fill_us=21.4,  # [R] fill A
    sdpa_ctx_cap=2051,
)
STACKS = {
    # hc_kb: DRAM KB per token per HC sub-block (read+write of the 4 x 2048 residual and the intermediates); gdn_kb / qsa_kb / moe_kb elementwise glue;
    # prog: programs per layer (floor 5.4 us each); moe: 'stock128' = 128-token moe_compute calls, 'large' = one weight pass per chunk; g_amort: sparse-sdpa gather sharing
    "S0": dict(
        hc_kb=190.0,
        gdn_kb=100.0,
        qsa_kb=90.0,
        moe_kb=60.0,
        prog=150,
        moe="stock128",
        moe_cap=128,
        g_amort=1.0,
        tf_scale=1.0,
        fused_scan=True,
    ),
    "S1": dict(
        hc_kb=56.0,
        gdn_kb=40.0,
        qsa_kb=40.0,
        moe_kb=30.0,
        prog=45,
        moe="large",
        moe_cap=2048,
        g_amort=8.0,
        tf_scale=1.0,
        fused_scan=True,
    ),
    "S2": dict(
        hc_kb=36.0,
        gdn_kb=16.0,
        qsa_kb=16.0,
        moe_kb=8.0,
        prog=0,
        moe="large",
        moe_cap=8192,
        g_amort=16.0,
        tf_scale=1.4,
        fused_scan=True,
    ),
}

ROUTE = json.loads(ROUTING.read_text()) if ROUTING.exists() else None


def routing(n_tokens: int, kind: str = "mixed"):
    """(unique experts of 256 [real text], busiest-chip unique experts of 64, busiest/mean routed rows) for a call of n tokens; interpolates the
    measured real-text curve, extrapolates with the saturation curve of the last two points; 'consecutive' (one prompt) scales by the measured
    54-token ratio (0.72 unique)."""
    pts = [(int(k.split("_")[1]), v) for k, v in ROUTE.items() if k.startswith("mixed_")]
    pts.sort()

    def interp(key):
        xs = [math.log(n) for n, _ in pts]
        ys = [v[key] for _, v in pts]
        x = math.log(max(n_tokens, 1))
        if x <= xs[0]:
            return ys[0] * n_tokens / pts[0][0] if key != "row_imb" else ys[0]
        if x >= xs[-1]:
            return ys[
                -1
            ]  # beyond 1728 tokens: saturated at the 1728 value (215.7/256 unique) -- optimistic for A, fine for the bound
        for i in range(1, len(xs)):
            if x <= xs[i]:
                f = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
                return ys[i - 1] + f * (ys[i] - ys[i - 1])

    u, a, imb = interp("uniq256"), interp("A_busiest"), interp("row_imb")
    if kind == "consecutive":
        r = ROUTE["consecutive_54"]["uniq256"] / ROUTE["mixed_54"]["uniq256"]
        r = r + (1 - r) * min(1.0, n_tokens / 1728.0) ** 0.5  # tends to 1 as many prompts / long chunks mix
        u, a = u * r, a * r
    return u, a, imb


def ring(kind: str, nbytes: float) -> float:
    """us for a collective on the 1x4 ring; nbytes = bytes of the FULL tensor per chip (all_reduce / reduce_scatter input, all_gather output)."""
    fixed, bw, cal = HW["link_" + kind]
    if kind == "ar":
        return fixed + 1.5 * nbytes / bw * 1e6 + cal * 1e6
    if kind == "rs":
        return fixed + 0.75 * nbytes / bw * 1e6
    return fixed + 3 * (nbytes / 4) / bw * 1e6  # ag


def mm(flops, wbytes, abytes, tf, hw=HW, m_eff=None):
    """(us, compute us, stream us): a streaming matmul = max(compute, DRAM bytes). m_eff derates the matrix engine at small M [E]."""
    eff = 1.0 if m_eff is None else m_eff / (m_eff + 64.0)
    tc = flops / (tf * 1e12 * eff) * 1e6
    tb = (wbytes + abytes) / hw["bw_dense"] * 1e6
    return max(tc, tb), tc, tb


def scan_us(dims, users, tc, shard=1, heads=None):
    """chunk_gated_delta_rule (fused, chunk 32): time for `users` users x `tc` tokens, `heads` value heads per user on this chip."""
    heads = heads if heads is not None else dims["hv"] // 4
    nc = max(1, tc // 32)
    bh = users * heads
    waves = math.ceil(bh / 32)
    bhw = min(bh, 32)
    chain = HW["scan_fill_us"] + 0.34 * bhw + (nc - 1) * HW["scan_chain_us"]
    prod = bhw * nc * HW["scan_item_us"]
    return waves * (max(chain, prod) + 4.0)


def dense_ctx(pos0, tc):
    """average attended context of the tokens of a chunk starting at pos0 (dense causal, capped by the 2051-token QSA budget)"""
    return min(HW["sdpa_ctx_cap"], pos0 + tc / 2.0)


def layer_costs(dims, stack, opt, U, tc, pos0, hw=HW):
    """per-layer-type cost of ONE chunk (U users x tc tokens, first token at position pos0), per chip (the busiest chip), us unless noted.
    Returns dict type -> dict(parts), parts in us plus bytes / flops for the table."""
    st = STACKS[stack]
    H = dims["H"]
    M = U * tc
    sp_res = opt in ("B", "C1", "C2")  # token-sharded residual / HC
    full_sp = opt in ("C1", "C2")
    m_hc = M / 4 if sp_res else M
    m_mix = M / 4 if full_sp else M  # tokens through the mixer matmuls on this chip
    tfs = st["tf_scale"]
    out = {}

    # ---- HC read + write, per sub-block (2 per layer)
    hc_fl = 2 * m_hc * (4 * H * dims["R"] + dims["R"] * 4 * H + 4 * H * 4)
    t_hc, _, _ = mm(hc_fl, dims["hc_bytes_sub"], st["hc_kb"] * 1e3 * m_hc, hw["tf_hc"] * tfs, hw, m_hc)
    out["HC"] = dict(t_sub_us=t_hc, flops=hc_fl, dram=dims["hc_bytes_sub"] + st["hc_kb"] * 1e3 * m_hc)

    # ---- comm per sub-block (mixer out + MoE out)
    pay = M * H * 2.0  # bf16 [M, H] per chip
    if opt == "A":
        comm_sub = ring("ar", pay)
    elif opt == "B":
        comm_sub = ring("rs", pay) + ring("ag", pay)
    else:
        comm_sub = 0.0

    # ---- GDN layer
    f_in = 2 * m_mix * H * (dims["gdn_cols_chip"] if not full_sp else dims["gdn_cols_chip"] * 4)
    w_in = dims["gdn_in_chip"] if not full_sp else dims["gdn_in_full"]
    f_out = 2 * m_mix * (dims["hv"] // (1 if full_sp else 4)) * dims["d"] * H
    w_out = dims["gdn_out_chip"] if not full_sp else dims["gdn_out_full"]
    t_in, tc_in, tb_in = mm(
        f_in, w_in, m_mix * (H + dims["gdn_cols_chip"] * (4 if full_sp else 1)) * 2, hw["tf_dense"] * tfs, hw, m_mix
    )
    t_out, tc_out, tb_out = mm(
        f_out,
        w_out,
        m_mix * ((dims["hv"] // (1 if full_sp else 4)) * dims["d"] + H) * 2,
        hw["tf_dense"] * tfs,
        hw,
        m_mix,
    )
    elt = st["gdn_kb"] * 1e3 * m_mix * (4 if full_sp else 1) / hw["bw_elt"] * 1e6
    if full_sp:  # all 32 v heads on M/4 tokens; one user spans the 4 shards: chains serialise (prep runs in parallel)
        if U >= 4:
            t_scan = scan_us(dims, U // 4 if U >= 4 else 1, tc, heads=dims["hv"])
        else:
            t_scan = scan_us(dims, 1, max(tc // 4, 32), heads=dims["hv"]) * 0.75 + 4 * (
                HW["scan_chain_us"] * (max(tc // 4, 32) // 32) + HW["scan_fill_us"]
            )
    else:
        t_scan = scan_us(dims, U, tc)
    gdn_mm = t_in + t_out
    out["GDN"] = dict(
        mm_us=gdn_mm,
        elt_us=elt,
        scan_us=t_scan,
        comm_us=comm_sub if opt != "C2" and opt != "C1" else 0.0,
        t_in=t_in,
        t_out=t_out,
        bound_in="compute" if tc_in > tb_in else "dram",
        flops=f_in + f_out,
        dram=w_in + w_out + st["gdn_kb"] * 1e3 * m_mix,
        progs=st["prog"],
    )

    # ---- QSA layer: decode layout = pair p owns U/2 users, chip (p,h) 8 q heads x 1 kv head. U=1: one pair works on everything
    if full_sp:
        m_q, qh_chip, cols, wp, wo = (
            M / 4,
            dims["qh"],
            dims["qsa_cols_chip"] * 2,
            dims["qsa_proj_full"],
            dims["qsa_out_full"],
        )
    else:
        m_q, qh_chip, cols, wp, wo = (
            (M / 2 if U >= 2 else M),
            dims["qh"] // 2,
            dims["qsa_cols_chip"],
            dims["qsa_proj_chip"],
            dims["qsa_out_chip"],
        )
    f_p = 2 * m_q * H * cols
    f_o = 2 * m_q * qh_chip * dims["qd"] * H
    t_p, _, _ = mm(f_p, wp, m_q * (H + cols) * 2, hw["tf_dense"] * tfs, hw, m_q)
    t_o, _, _ = mm(f_o, wo, m_q * (qh_chip * dims["qd"] + H) * 2, hw["tf_dense"] * tfs, hw, m_q)
    ctx = dense_ctx(pos0, tc)
    t_att = m_q * qh_chip * 4 * dims["qd"] * ctx / (hw["tf_sdpa"] * tfs * 1e12) * 1e6
    t_idx = 0.0
    t_gather = 0.0
    if (
        pos0 + tc / 2.0 > HW["sdpa_ctx_cap"]
    ):  # sparse regime: indexer (matmul + relu-sum + topk) + gather of 2051 rows (512 B each, 1 kv head) per query
        cx = pos0 + tc / 2.0
        t_idx = m_q * (0.3 + 0.12 * cx / 8192.0) * 1e-6 * 1e6 / (2.0 if full_sp else 1.0) * (1.0 if st["prog"] else 0.5)
        t_gather = m_q * 2051 * 512 / st["g_amort"] / hw["bw_dense"] * 1e6 * (2 if full_sp else 1)
    elt_q = st["qsa_kb"] * 1e3 * m_q / hw["bw_elt"] * 1e6
    kv_ag = ring("ag", M * 2 * dims["kvh"] * dims["qd"] * 2.0) if full_sp else 0.0
    out["QSA"] = dict(
        mm_us=t_p + t_o,
        attn_us=t_att + t_idx + t_gather,
        elt_us=elt_q,
        comm_us=(comm_sub if not full_sp else kv_ag),
        t_att=t_att,
        t_idx=t_idx,
        t_gather=t_gather,
        flops=f_p + f_o + m_q * qh_chip * 4 * dims["qd"] * ctx,
        dram=wp + wo + st["qsa_kb"] * 1e3 * m_q,
        progs=st["prog"] + 20,
    )

    # ---- MoE layer: tokens replicated on every chip for EP4 (A, B: the all-gathered x; C2: all-gather x then reduce-scatter out); C1: local
    E, K = dims["E"], dims["K"]
    Mt = M  # tokens routed on a chip in EP4 modes
    shared_I = dims["shared_I_chip"] if not full_sp else dims["shared_I_chip"] * 4
    f_sh = 2 * 3 * (m_mix if full_sp else M) * H * shared_I
    t_sh, _, _ = mm(
        f_sh,
        dims["shared_chip"] if not full_sp else dims["shared_full"],
        (m_mix if full_sp else M) * H * 4,
        hw["tf_dense"] * tfs,
        hw,
        M,
    )
    f_rt = 2 * (m_mix if full_sp else M) * H * E * 0 + 2 * M * H * E / 8 * 0  # router (tiny) accounted below
    t_router = (2 * M * H * dims["E"]) / (hw["tf_dense"] * tfs * 1e12) * 1e6 + dims["router_bytes"] / hw[
        "bw_dense"
    ] * 1e6
    kind = "consecutive" if U == 1 else "mixed"
    # bytes streamed per expert: the x1.166 ring padding is DRAM footprint only; b2 measured 3.97 us per 1.769 MB (unpadded) expert = 446 GB/s (padded would be 520 > peak)
    exp_bytes_one = dims["expert_bytes_chip"] / dims["experts_chip"] / 1.166
    if opt == "C1":
        ncall = math.ceil(M / 4 / st["moe_cap"]) if st["moe"] == "large" else math.ceil((M / 4) / 128)
        n_call_tokens = min(M / 4, st["moe_cap"] if st["moe"] == "large" else 128)
        uniq, _, _ = routing(int(n_call_tokens), kind)
        rows = K * n_call_tokens  # balanced by construction (token shards): no EP imbalance
        t_stream = 29.2 + exp_bytes_one * uniq / hw["bw_expert"] * 1e6
        t_comp = rows * 6 * H * dims["I"] * 1.0 / (hw["r_eff"] * tfs * 1e12) * 1e6
        t_routed = ncall * (max(t_stream, t_comp) + 20)
        comm_moe = 0.0
        bytes_moe = exp_bytes_one * uniq * ncall
    else:
        cap = st["moe_cap"]
        n_call_tokens = min(Mt, cap)
        ncall = math.ceil(Mt / cap)
        uniq, a_b, imb = routing(int(n_call_tokens), kind)
        rows_b = K * n_call_tokens / 4 * imb  # busiest chip's routed rows per call
        t_stream = 29.2 + exp_bytes_one * a_b / hw["bw_expert"] * 1e6
        t_comp = rows_b * 6 * H * dims["I"] / (hw["r_eff"] * tfs * 1e12) * 1e6
        t_routed = ncall * (max(t_stream, t_comp) + 20) if st["moe"] == "large" else ncall * (t_stream + 20)
        bytes_moe = exp_bytes_one * a_b * ncall
        comm_moe = comm_sub if opt in ("A", "B") else ring("ag", pay) + ring("rs", pay)
    elt_m = st["moe_kb"] * 1e3 * (M / 4 if full_sp else M) / hw["bw_elt"] * 1e6
    out["MoE"] = dict(
        routed_us=t_routed,
        shared_us=t_sh + t_router,
        elt_us=elt_m,
        comm_us=comm_moe,
        ncall=ncall,
        call_tokens=n_call_tokens,
        t_stream_call=t_stream,
        t_comp_call=t_comp,
        bound="compute" if t_comp > t_stream else "dram",
        flops=6 * H * dims["I"] * K * M / 4 * 1.33,
        dram=bytes_moe,
        progs=st["prog"] // 2,
    )
    return out


FIXED_US = {"S0": 0.0, "S1": 0.0, "S2": 0.0}  # fixed per-pass cost per layer, S0 only (fitted)
GAP = {
    "S0": 1.0,
    "S1": 1.3,
    "S2": 1.0,
}  # unmodelled-glue allowance on all non-comm time [E]; S0 is overwritten at import by calibrate() = measured/model at 2048 rows;
# S1 gets about half of the S0 gap (fused glue removes the known part, the rest is unknown)


def chunk_time_us(dims, stack, opt, U, tc, pos0, hw=HW):
    c = layer_costs(dims, stack, opt, U, tc, pos0, hw)
    st = STACKS[stack]
    G = GAP[stack]
    hc = 2 * c["HC"]["t_sub_us"]
    g, q, m = c["GDN"], c["QSA"], c["MoE"]
    tg = G * max(
        g["mm_us"] + g["elt_us"] + g["scan_us"] + hc + m["routed_us"] + m["shared_us"] + m["elt_us"],
        st["prog"] * hw["prog_floor_us"] * 1.0,
    )
    tq = G * max(
        q["mm_us"] + q["attn_us"] + q["elt_us"] + hc + m["routed_us"] + m["shared_us"] + m["elt_us"],
        (st["prog"] + 20) * hw["prog_floor_us"],
    )
    cg = g["comm_us"] + m["comm_us"]
    cq = q["comm_us"] + m["comm_us"]
    total = dims["n_gdn"] * (tg + cg) + dims["n_qsa"] * (tq + cq) + dims["L"] * FIXED_US[stack]
    comm = dims["n_gdn"] * cg + dims["n_qsa"] * cq
    return dict(total_us=total, comm_us=comm, per_gdn_us=tg + cg, per_qsa_us=tq + cq, layers=c)


def ttft_s(dims, stack, opt, U, prompt, tc, hw=HW):
    """first-token latency of a batch of U equal prompts prefilled together in chunks of tc tokens (+ last-token head + sampling + state hand-off)"""
    t = 0.0
    pos = 0
    while pos < prompt:
        step = min(tc, prompt - pos)
        step = max(32, int(math.ceil(step / 32.0) * 32))
        t += chunk_time_us(dims, stack, opt, U, step, pos, hw)["total_us"]
        pos += step
    head = 0.45e3 + (U * 0.3e3 / 32)  # last-row head 135 MB stream (~0.29 ms) + gather + sampling [E]
    handoff = 15e3 * U / 32 + 5e3  # state/KV import into the decode lanes: slice_write per (layer, user) [E]
    return (t + head + handoff) / 1e6


# ------------------------------------------------------------------------------------------------ DRAM per chip (GiB)
def dram_gib(opt, ctx, users=32, expert_copy=False):
    base = 7.590  # [M] b5-model capacity: weights 40L + global (EP4, decode layout)
    gdn_state = 0.483
    kv = 5.345 / 32768 * ctx  # [M] 10 QSA layers, 16 users per chip, rows ctx+128 (slope 17408 B/row/layer)
    # resident prefill-layout (interleaved bfp8) copies of the dense weights: A/B the TP4 share (30 x 9.05 + 10 x 15.9 + 40 x 0.84 MB), C2 a FULL copy
    # (30 x 36.2 + 10 x 30.3 + 40 x 3.34 MB), C1 also 3 more copies of 3/4 of the experts. 0 extra if converted per chunk (~2 ms / chunk for A/B).
    tp_copy = (30 * 9.05e6 + 10 * 15.9e6 + 40 * 0.84e6) / 2**30
    full_copy = (30 * 36.2e6 + 10 * 30.3e6 + 40 * 3.34e6) / 2**30
    extra = {"A": tp_copy, "B": tp_copy, "C2": full_copy, "C1": full_copy + 40 * 3 * 132.1e6 / 2**30}[opt]
    if (
        expert_copy
    ):  # per-expert (gate, up, down) bfp4 tensors for ttnn.experimental.deepseek_prefill.unified_routed_expert_moe: 64 x 1.769 MB x 40 layers
        extra += 64 * 1.769e6 * 40 / 2**30
    return dict(
        weights=base + extra,
        state=gdn_state + kv,
        total=base + extra + gdn_state + kv,
        free=31.831 - (base + extra + gdn_state + kv),
    )


def working_set_gib(opt, M):
    """prefill activations alive across a layer: residual R (16 KB/token, /4 if sharded), x/qkv/z/gates/MoE routed rows ~ 60 KB/token, fp32 GDN scan
    intermediates (7 tensors) ~ 48 KB/token [E]"""
    shard = 4 if opt in ("B", "C1", "C2") else 1
    return M * (16e3 / shard + 60e3 + 48e3) / 2**30


# ------------------------------------------------------------------------------------------------ calibration against the measured Qwen3.8 sibling
MEASURED_Q38 = {128: 156e3, 32: 62e3, 2048: 648e3}  # us per pass, QB2 TP4, U=1 [R] commit 24a9e5f3007


def calibrate():
    """Two-point fit of the S0 stack on the measured Qwen3.8 passes (128 and 2048 rows): measured = a x (model non-comm) + comm + F, F = fixed cost per pass
    (the sibling's 128-row pass costs 156 ms, 2.5x its 32-row pass). The 32-row pass is a different, decode-like form and is reported only.
    """
    rows = []
    GAP["S0"], FIXED_US["S0"] = 1.0, 0.0
    raw = {}
    for tc in (32, 128, 2048):
        r = chunk_time_us(QWEN38, "S0", "A", 1, tc, 0)
        raw[tc] = (r["total_us"] - r["comm_us"], r["comm_us"])
    a = ((MEASURED_Q38[2048] - raw[2048][1]) - (MEASURED_Q38[128] - raw[128][1])) / (raw[2048][0] - raw[128][0])
    f = MEASURED_Q38[128] - a * raw[128][0] - raw[128][1]
    GAP["S0"], FIXED_US["S0"] = a, f / QWEN38["L"]  # per layer, so Qwen4's 40 layers pay 40/48 of it
    for tc in (32, 128, 2048):
        r = chunk_time_us(QWEN38, "S0", "A", 1, tc, 0)["total_us"]
        rows.append((tc, raw[tc][0] + raw[tc][1], MEASURED_Q38[tc], MEASURED_Q38[tc] / (raw[tc][0] + raw[tc][1]), r))
    return rows


def crossovers():
    """tokens per chunk at which each matmul class turns compute-bound (bytes = flops), TP4 layout"""
    d = QWEN4
    H = d["H"]
    bw, tf = HW["bw_dense"], HW["tf_dense"] * 1e12
    res = {}
    # dense weight W bytes at 1.0625 B/elem: flops/token = 2 W/1.0625 ; stream = W/bw  -> M* = tf * 1.0625 / (2 bw)
    res["dense_bf8_tokens"] = tf * 1.0625 / (2 * bw)
    res["expert_bfp4_tokens_per_expert"] = HW["r_eff"] * 1e12 * 0.5625 / (2 * HW["bw_expert"])
    res["expert_chunk_tokens_uniform"] = res["expert_bfp4_tokens_per_expert"] * d["E"] / d["K"]
    for n in (256, 512, 1024, 2048, 4096, 8192):  # real-text busiest chip: rows per active expert vs the 63-token ridge
        u, a, imb = routing(n, "mixed")
        res[f"expert_rows_per_active_expert_busiest_N{n}"] = d["K"] * n / 4 * imb / a
    res["hc_ridge_flop_per_byte"] = HW["tf_hc"] * 1e12 / HW["bw_dense"]
    res["hc_flop_per_byte_fused"] = 8.9e6 / 56e3
    res["gdn_in_proj_tokens"] = 6.824e6 / (2 * H * 3136 / (HW["tf_dense"] * 1e12) * HW["bw_dense"] - (H + 3136) * 2.0)
    return res


CAL_ROWS = calibrate()


def comm_table():
    rows = []
    for m in (32, 128, 512, 2048, 4096, 16384, 65536):
        pay = m * 2048 * 2.0
        rows.append(
            dict(M=m, payload_mb=pay / 1e6, ar_us=ring("ar", pay), rs_us=ring("rs", pay), ag_us=ring("ag", pay))
        )
    return rows


def sensitivity():
    """S1 option B, 8K prompt: TTFT with one assumption changed at a time (restored after)"""
    base = {k: HW[k] for k in ("tf_dense", "tf_hc", "r_eff", "link_ar", "link_rs", "link_ag", "scan_chain_us")}
    gap1 = GAP["S1"]
    out = {}

    def probe(name):
        out[name] = {f"U{u}": ttft_s(QWEN4, "S1", "B", u, 8192, 2048) for u in (32, 1)}

    probe("central")
    HW["tf_dense"] = 125.0
    probe("dense 125 TF (HiFi2 + fp32 acc)")
    HW["tf_dense"] = base["tf_dense"]
    HW["tf_dense"] = 200.0
    probe("dense 200 TF (between HiFi2 162 and LoFi 275)")
    HW["tf_dense"] = base["tf_dense"]
    HW["r_eff"] = 50.0
    probe("expert kernel 50 TF")
    HW["r_eff"] = 200.0
    probe("expert kernel 200 TF")
    HW["r_eff"] = base["r_eff"]
    for k in ("link_ar", "link_rs", "link_ag"):
        f, bw, cal = base[k]
        HW[k] = (f, bw / 2, cal)
    probe("links half (1 of 2 channels used)")
    for k in ("link_ar", "link_rs", "link_ag"):
        HW[k] = base[k]
    GAP["S1"] = GAP["S0"]
    probe(f"glue gap {GAP['S0']:.2f} (= S0 gap persists)")
    GAP["S1"] = 1.0
    probe("glue gap 1.0")
    GAP["S1"] = gap1
    return out


def run():
    lines = []
    P = lines.append
    P("PREFILL cost model (PLAN, not measurement). tags: [M] measured, [R] repo, [C] computed, [E] estimate")
    P("")
    P("== calibration: model(QWEN3.8 dims, stack S0, option A) vs measured QB2 TP4 pass cost (commit 24a9e5f3007) ==")
    cal = CAL_ROWS
    for tc, mod, meas, ratio, fit in cal:
        P(
            f"  rows {tc:5d}: raw model {mod/1e3:8.1f} ms   measured {meas/1e3:8.1f} ms   measured/raw {ratio:5.2f}   fitted S0 {fit/1e3:8.1f} ms"
        )
    P(
        f"  S0 fit: non-comm time x {GAP['S0']:.2f} + {FIXED_US['S0']*QWEN38['L']/1e3:.0f} ms fixed per pass (Qwen3.8, 48 layers) -> {FIXED_US['S0']*QWEN4['L']/1e3:.0f} ms for Qwen4 (40 layers)"
    )
    P("")
    cx = crossovers()
    P("== compute-bound crossovers (TP4 layout, central rates) ==")
    for k, v in cx.items():
        P(f"  {k}: {v:8.1f}")
    P("")
    res = dict(
        calibration=[
            dict(rows=a, model_ms=b / 1e3, measured_ms=c / 1e3, ratio=d, fit_ms=e / 1e3) for a, b, c, d, e in cal
        ],
        s0_gap=GAP["S0"],
        s0_fixed_ms_qwen4=FIXED_US["S0"] * QWEN4["L"] / 1e3,
        crossovers=cx,
        chunks={},
        ttft={},
        dram={},
        hw={k: v for k, v in HW.items()},
    )
    P("== per-chunk cost, per chip, Qwen4, central S1 and S0; us per LAYER by type; M = U x Tc ==")
    for stack in ("S0", "S1", "S2"):
        for opt in ("A", "B", "C2", "C1"):
            for U in (32, 1):
                for tc in (128, 512, 1024, 2048):
                    pos0 = 0
                    r = chunk_time_us(QWEN4, stack, opt, U, tc, pos0)
                    M = U * tc
                    res["chunks"][f"{stack}/{opt}/U{U}/T{tc}"] = dict(
                        chunk_ms=r["total_us"] / 1e3,
                        tok_s=M / r["total_us"] * 1e6,
                        comm_ms=r["comm_us"] / 1e3,
                        gdn_layer_us=r["per_gdn_us"],
                        qsa_layer_us=r["per_qsa_us"],
                        moe_bound=r["layers"]["MoE"]["bound"],
                        gdn_in_bound=r["layers"]["GDN"]["bound_in"],
                        moe_calls=r["layers"]["MoE"]["ncall"],
                    )
                    P(
                        f"  {stack} {opt:2s} U={U:2d} Tc={tc:4d} M={M:6d}: chunk {r['total_us']/1e3:9.1f} ms  {M/r['total_us']*1e6:9.0f} tok/s  comm {r['comm_us']/1e3:7.1f} ms  "
                        f"GDN layer {r['per_gdn_us']:8.0f} us  QSA layer {r['per_qsa_us']:8.0f} us  MoE {r['layers']['MoE']['bound']}"
                    )
    P("")
    P(
        "== TABLE 1: per layer type, per chip (busiest), one chunk of M = U x Tc tokens, stack S1 option B (token-sharded residual); GF = GFLOP, MB = DRAM MB incl. weights; comm = link MB per sub-block (ring, busiest link) =="
    )
    P("   layer      U  Tc      M | GF/chip  DRAM MB   comm MB | time us (model, no gap) | bound")
    t1 = {}
    for U in (32, 1):
        for tc in (128, 512, 1024, 2048):
            c = layer_costs(QWEN4, "S1", "B", U, tc, 0)
            M = U * tc
            link_mb = 1.5 * M * QWEN4["H"] * 2.0 / 1e6
            g, q, m, h = c["GDN"], c["QSA"], c["MoE"], c["HC"]
            tg = g["mm_us"] + g["elt_us"] + g["scan_us"]
            tqq = q["mm_us"] + q["attn_us"] + q["elt_us"]
            tm = m["routed_us"] + m["shared_us"] + m["elt_us"]
            rows = [
                (
                    "GDN mixer",
                    g["flops"] / 1e9,
                    g["dram"] / 1e6,
                    tg,
                    f"in-proj {g['bound_in']}, scan {g['scan_us']:.0f} us",
                ),
                ("QSA mixer", q["flops"] / 1e9, q["dram"] / 1e6, tqq, f"attn {q['attn_us']:.0f} us"),
                (
                    "MoE",
                    m["flops"] / 1e9,
                    m["dram"] / 1e6,
                    tm,
                    f"{m['bound']} ({m['ncall']} call x {m['call_tokens']:.0f} tok)",
                ),
                ("HC (1 sub-block)", h["flops"] / 1e9, h["dram"] / 1e6, h["t_sub_us"], "dram (flop/byte < ridge)"),
            ]
            for name, gf, mb, t, note in rows:
                P(f"   {name:17s} {U:2d} {tc:4d} {M:6d} | {gf:8.1f} {mb:8.1f} {link_mb:8.1f} | {t:9.0f} | {note}")
                t1[f"{name}/U{U}/T{tc}"] = dict(gflop=gf, dram_mb=mb, link_mb=link_mb, us=t, note=note)
    res["table1"] = t1
    P("")
    P("== layer-type breakdown (S1, option B, U=32, per layer, us) ==")
    for tc in (128, 512, 1024, 2048):
        c = layer_costs(QWEN4, "S1", "B", 32, tc, 0)
        P(
            f"  Tc={tc:4d}: HC/sub {c['HC']['t_sub_us']:8.0f} | GDN mm {c['GDN']['mm_us']:8.0f} elt {c['GDN']['elt_us']:7.0f} scan {c['GDN']['scan_us']:8.0f} ({c['GDN']['bound_in']}) | "
            f"QSA mm {c['QSA']['mm_us']:8.0f} attn {c['QSA']['attn_us']:8.0f} | MoE routed {c['MoE']['routed_us']:8.0f} shared+router {c['MoE']['shared_us']:7.0f} ({c['MoE']['bound']}, "
            f"{c['MoE']['ncall']} call x {c['MoE']['call_tokens']:.0f} tok, stream {c['MoE']['t_stream_call']:.0f} comp {c['MoE']['t_comp_call']:.0f})"
        )
    P("")
    P("== TTFT (s) and prompt tok/s, batch of U equal prompts, chunk Tc (best of 512/1024/2048 per row) ==")
    for stack in ("S0", "S1", "S2"):
        for opt in ("A", "B", "C2", "C1"):
            for U in (32, 1):
                for prompt in (1024, 8192, 32768):
                    best = min(((ttft_s(QWEN4, stack, opt, U, prompt, tc), tc) for tc in (128, 512, 1024, 2048)))
                    t, tc = best
                    res["ttft"][f"{stack}/{opt}/U{U}/P{prompt}"] = dict(
                        ttft_s=t, tc=tc, tok_s_total=U * prompt / t, tok_s_user=prompt / t
                    )
                    P(
                        f"  {stack} {opt:2s} U={U:2d} prompt {prompt:5d}: TTFT {t:8.2f} s (Tc {tc:4d})  {U*prompt/t:9.0f} tok/s total  {prompt/t:8.0f} tok/s/user"
                    )
    P("")
    P(
        "== collectives, ring N=4, payload = [M,2048] bf16 per chip (anchor: M=32 measured all_reduce 15.38 us [M], model 15.38 by construction) =="
    )
    ct = comm_table()
    res["comm"] = ct
    for r in ct:
        P(
            f"  M={r['M']:6d} {r['payload_mb']:8.2f} MB: all_reduce {r['ar_us']:9.1f} us  reduce_scatter {r['rs_us']:9.1f} us  all_gather {r['ag_us']:9.1f} us  RS+AG {r['rs_us']+r['ag_us']:9.1f} us"
        )
    P("")
    P("== sensitivity: S1 option B, 8K prompt, Tc 2048, TTFT s (U=32 batch / U=1) ==")
    sens = sensitivity()
    res["sensitivity"] = sens
    for k, v in sens.items():
        P(f"  {k:48s} U=32 {v['U32']:7.2f} s   U=1 {v['U1']:6.3f} s")
    P("")
    P("== DRAM per chip (GiB; 31.83 total) and prefill working set ==")
    for opt, ec in (("A", False), ("B", False), ("B", True), ("C2", False), ("C1", False)):
        for ctx in (8192, 32768):
            d = dram_gib(opt, ctx, expert_copy=ec)
            opt_label = opt + ("+expert copy" if ec else "")
            ws = {M: working_set_gib(opt, M) for M in (4096, 16384, 65536)}
            res["dram"][f"{opt_label}/ctx{ctx}"] = dict(d, ws=ws)
            P(
                f"  {opt_label:14s} ctx {ctx:5d} (16 users/chip KV): weights {d['weights']:5.2f} state {d['state']:5.2f} total {d['total']:5.2f} free {d['free']:5.2f} | working set M=4096/16384/65536: "
                + " / ".join(f"{ws[M]:.1f}" for M in (4096, 16384, 65536))
            )
    (OUT / "prefill_cost_model.json").write_text(json.dumps(res, indent=1, default=float))
    (OUT / "prefill_cost_model.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
