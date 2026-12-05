# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""PREFILL layout shootout for Qwen4-35B-A3B on the QB2 (4 Blackhole chips, one 1x4 ring). CPU only, stdlib only, a PLAN not a measurement.

Builds on prefill_cost_model.py (same dims, hardware constants, routing statistics, GDN scan model, S0/S1/S2 stacks; every constant keeps its tag
[M] measured / [R] repo / [C] computed / [E] estimate) and generalises it from the four options A/B/C2/C1 to EVERY factorisation of 4 chips:

  layout = (dp, sp, tp): dp independent prompt groups, sp sequence shards inside a group, tp tensor-parallel (heads / width) inside a group
  L1 TP4 (residual replicated)   L2 TP4 + sequence-sharded residual   L3 SP2xTP2   L4 SP4   L5 DP4 (= SP1, one prompt per chip)
  L6 DP2xTP2                     L7 DP2xSP2
  (tp > 1 layouts also try the sequence-sharded residual; the cheaper is kept)

Free choices enumerated per layout (the model keeps the best per scenario and reports it):
  - MoE dispatch: EP4 with all-gather x / reduce-scatter out | EP4 with all-to-all dispatch/combine | EP2 inside a pair (DP2 layouts, +4.9 GiB DRAM)
    | experts replicated (DP4 only, +14.8 GiB DRAM)
  - GDN across sequence shards (sp > 1): 'chain' = strict state chain with the stock op (initial_state in, state out, point-to-point hop; users
    pipeline through the shards) | 'a2a' = all-to-all re-shard to head-parallel for the scan only (Ulysses style, stock op, no new kernel)
    | 'prefix' = local scan + transition-prefix exchange + correction scan (needs a NEW kernel that also emits the shard transition: upside only)
  - QSA across sequence shards: attention on the own token shard with the K/V all-gathered ('sp-local', dense regime) | all-to-all of Q / output to
    the decode pair layout where the K/V pool lives ('pair'; mandatory beyond the 2051 budget because the 2051-row sparse gather per query would
    otherwise cross the ethernet)
  - chunk size Tc per user, scheduling (all prompts of a group batched in one chunk | served one by one), stack S0 (stock ops only) / S1 (target build)

Metrics per scenario (U prompts of S tokens arriving together): TTFT of one request (U=1), mean and max TTFT over the U requests, box prompt tok/s
= U x S / max TTFT.  Run: env -u TT_VISIBLE_DEVICES python prefill_layouts.py -> b6/prefill_shootout.{json,txt}
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import prefill_cost_model as pm  # noqa: E402

D = pm.QWEN4
HW = dict(
    pm.HW
)  # private copy: the ring-window fit must not move the older option model's (prefill_cost_model) calibrated constants


def ring(kind, nbytes):
    """pm.ring against this module's (ring-fitted) HW"""
    fixed, bw, cal = HW["link_" + kind]
    if kind == "ar":
        return fixed + 1.5 * nbytes / bw * 1e6 + cal * 1e6
    if kind == "rs":
        return fixed + 0.75 * nbytes / bw * 1e6
    return fixed + 3 * (nbytes / 4) / bw * 1e6  # ag


OUT = pm.OUT
GiB = 2**30

# ------------------------------------------------------------------------------------------------ extra constants of the shootout
A2A_FIXED = {
    4: 30.0,
    2: 20.0,
}  # us fixed cost of one all_to_all (dispatch / combine / re-shard) on the 4-ring / on a pair [E] (NOT measured: ring window item)
A2A_BYTES_FACTOR = 1.2  # all-to-all bytes time = 1.2 x the reduce-scatter bytes time on the 4-ring (average hop 4/3 on a ring of 4) [E]
P2P_FIXED = 12.0  # us point-to-point hop between ring neighbours (ttnn.point_to_point class op) [E]
PAIR_FIXED = {"ar": 16.1, "rs": 10.45, "ag": 6.87}  # us, 1x2 pair, flat from 4 KB to 128 KB [M] b0/ccl_p2_card0.jsonl
PAIR_BW_FACTOR = 0.5  # a pair has one neighbour (2 eth channels) where the 4-ring has two: half the per-chip egress [E]
A2A_VIA_AG = True  # allow the all-gather + slice implementation of a re-shard (decided from the ring window: stock all_to_all_async 11.6 GB/s vs all-gather 160 GB/s)
A2A_VIA_AG_EXTRA_US = 10.0  # local head slice after the all-gather [E]
MOE_A2A_ALLOWED = False  # deepseek-style dispatch / combine all-to-all for the MoE: not measured here (all_to_all_async is a different op): not a candidate
MOE_CHIPS_HIT = 0.90  # P(a token needs a given remote EP4 chip) = 1 - (3/4)^8 = 0.90: all-to-all moves 0.9 of the all-gather bytes [C]
GDN_COLS_FULL = 12544  # q|k|v|z|a|b columns of the fused GDN in-projection, all heads [C] (= 4 x 3136)
GDN_STATE_BYTES = 32 * 128 * 128 * 4  # fp32 recurrent state of ONE layer and ONE user, all 32 value heads [C]
QSA_COLS = dict(
    q_per_head=512, kv_idx=1152, kv_extra=512
)  # q|gate 512 B-cols per q head; k,v 1 kv head + indexer 1152; second kv head +512 [C]
HANDOFF_BASE_US = (
    470.0  # per user: ~40 slice_write / import ops + head + R tap [E] (same as prefill_cost_model: 15 ms / 32 users)
)
EXTRA_DENSE_GIB = {
    4: 0.43,
    2: 0.86,
    1: 1.42,
}  # resident prefill-layout dense weight copy per chip by tp [C] (prefill_cost_model.dram_gib)
EXPERT_RING_GIB = 40 * 132.1e6 / GiB  # decode EP4 ring-layout expert bytes per chip [M b5-model]
EXPERT_PEREXPERT_GIB = 64 * 1.769e6 * 40 / GiB  # per-expert bfp4 copy for unified_routed_expert_moe, EP4 share [C]
FREE_MARGIN_GIB = 0.5

# ------------------------------------------------------------------------------------------------ one-chip E1 measurements (b6/e1/*.jsonl, e1_*.py)
E1 = OUT / "e1"
SCALE = dict(
    dense=1.0, scan=1.0, sdpa=1.0, moe=1.0, moe_compute=1.0, moe_glue=1.0, hc_naive=0
)  # sensitivity knobs; hc_naive=1 prices the HC glue as the measured stock-op chain


def _jl(name):
    p = E1 / name
    return [json.loads(l) for l in p.read_text().splitlines() if l.startswith("{")] if p.exists() else []


def _interp(tab, x, floor_frac=0.5):
    """piecewise-linear us(x) over measured points; below the first point time = t0 x (floor_frac + (1-floor_frac) x/x0); above the last: the last slope"""
    xs = sorted(tab)
    if x <= xs[0]:
        return tab[xs[0]] * (floor_frac + (1 - floor_frac) * x / xs[0])
    if x >= xs[-1]:
        sl = (tab[xs[-1]] - tab[xs[-2]]) / (xs[-1] - xs[-2])
        return tab[xs[-1]] + sl * (x - xs[-1])
    for a, b in zip(xs, xs[1:]):
        if x <= b:
            return tab[a] + (tab[b] - tab[a]) * (x - a) / (b - a)


DENSE = {}  # shape name -> {M: best-of(prefill cfg, auto cfg) us}   [M] e1_dense.py
for _r in _jl("dense.jsonl"):
    if _r.get("ev") == "mm" and "median_us" in _r:
        t = DENSE.setdefault(_r["shape"], {})
        t[_r["M"]] = min(t.get(_r["M"], 1e18), _r["median_us"])

SCAN = (
    {}
)  # BH -> {T: us}  chunk_gated_delta_rule, flat q/k/v form, initial_state in, fp32 state out   [M] e1_scan.py gdn
for _r in _jl("scan_gdn_flat.jsonl"):
    if _r.get("ev") == "gdn" and "median_us" in _r and _r.get("pc") == "default":
        t = SCAN.setdefault(_r["BH"], {})
        t[_r["T"]] = min(t.get(_r["T"], 1e18), _r["median_us"])

_sd = {}  # units = q heads x tokens / 256 -> [TFLOPs of the best chunk config]   [M] e1_scan.py sdpa
for _r in _jl("scan_sdpa.jsonl"):
    if _r.get("ev") == "sdpa" and "tflops_causal" in _r:
        k = (_r["nq"], _r["T"])
        _sd[k] = max(_sd.get(k, 0.0), _r["tflops_causal"])
_by_units = {}
for (_nq, _T), _tf in _sd.items():
    _by_units.setdefault(_nq * _T / 256.0, []).append(_tf)
SDPA_EFF = {
    u: sum(v) / len(v) for u, v in _by_units.items()
}  # TFLOP/s of causal hd256 attention vs parallel work units

HCP = {}  # prim -> {M: us}   [M] e1_scan.py hc (stock ops, one [M, 8192] four-stream residual)
for _r in _jl("scan_hc.jsonl"):
    if _r.get("ev") == "hc" and "median_us" in _r:
        HCP.setdefault(_r["prim"], {})[_r["M"]] = _r["median_us"]


def dense_us(name, m, st):
    return _interp(DENSE[name], m) * SCALE["dense"] / st["tf_scale"]


def scan_meas(users, tc, heads):
    """measured stock GDN op (flat form): depends on BH = users x heads; > 64 heads-batch runs as waves (linear); < 8 clamps to the BH=8 floor"""
    bh = max(1, users * heads)
    bhs = sorted(SCAN)

    def at(b):
        return _interp({t: v for t, v in SCAN[b].items()}, tc, 0.6)

    if bh >= bhs[-1]:
        return at(bhs[-1]) * bh / bhs[-1] * SCALE["scan"]
    if bh <= bhs[0]:
        return at(bhs[0]) * (0.75 + 0.25 * bh / bhs[0]) * SCALE["scan"]
    for a, b in zip(bhs, bhs[1:]):
        if bh <= b:
            return (at(a) + (at(b) - at(a)) * (bh - a) / (b - a)) * SCALE["scan"]


def sdpa_tf(units):
    """effective TFLOP/s of dense causal head_dim-256 attention, interpolated in log2(units)"""
    xs = sorted(SDPA_EFF)
    if units <= xs[0]:
        return SDPA_EFF[xs[0]] * units / xs[0] * SCALE["sdpa"]
    if units >= xs[-1]:
        return SDPA_EFF[xs[-1]] * SCALE["sdpa"]
    for a, b in zip(xs, xs[1:]):
        if units <= b:
            f = (math.log2(units) - math.log2(a)) / (math.log2(b) - math.log2(a))
            return (SDPA_EFF[a] + f * (SDPA_EFF[b] - SDPA_EFF[a])) * SCALE["sdpa"]


# MoE routed-expert call tiers (per call, busiest chip)
#   stock128 : stock moe_compute block at <= 128 tokens per call (fill + route copy + ring kernel + weighted reduce) = 215 + 3.97 A us [M] 3 real-text draws (A = 45 / 47 / 51: 398 / 402 / 416 us)
#   unified  : ttnn.experimental.deepseek_prefill.unified_routed_expert_moe, op only = 22.65 A + max(312, 0.055 P - 188) us [M] fit of 12 points (64 and 256 local experts,
#              512..32768 tokens, +-7 %; A active experts, P routed pairs); + pack / combine glue per call token [E]
#   packed   : moe_compute with the packed routing of PR #67897 ported: ring kernel at the measured stream rate 3.97 us / expert, compute at the unified op's marginal pair
#              rate 0.055 us, fixed 134 us (op-only intercept of the 3 stock draws) + the same glue [E]  -- NOT MEASURED, priced from measured components
STOCK128_US = (215.0, 3.97)
UNIFIED_US = (22.65, 312.0, 0.055, 188.0)  # t = 22.65 A + max(312, 0.055 P - 188) us, +-7 % over the 12 measured points
PACKED_US = (134.0, 3.97, 0.055)
# Glue per call token [E], NOT measured: combine = gather rows back into token order, weight, sum the k slots (BW-bound: 36 KB per token at 460 GB/s = 0.08 us, 0.15 with launch gaps);
# packing for the unified op = counts / offsets / row index with stock ops (the gpt-oss routed-prefill recipe: one-hot [C, k*E] fp32 matmuls + prefix + one-core scatter + gather:
# ~0.3 us per token at k=8, E=256 from its tensor traffic and its published per-op times); the packed-routing kernel does the packing itself (stock128 'block' contains both)
MOE_GLUE_US_PER_TOKEN = {"unified": 0.45, "packed": 0.15}

STK = {  # this model's stacks: pm's three with the MoE tier made explicit (pm.STACKS keep 'large' for the older option model)
    "S0": dict(pm.STACKS["S0"]),  # stock ops today: 128-token moe_compute blocks, unfused glue
    "S1": dict(
        pm.STACKS["S1"], moe="packed", moe_cap=4096
    ),  # target build: packed-routing moe_compute (PR #67897 port) + fused glue
    "S1U": dict(
        pm.STACKS["S1"], moe="unified", moe_cap=8192
    ),  # same glue, stock unified_routed_expert_moe (+4.2 GiB per-expert copy at EP4)
}


def _gap(stack):
    return pm.GAP["S1" if stack == "S1U" else stack]


def _fixed(stack):
    return pm.FIXED_US["S1" if stack == "S1U" else stack]


P2P_BW = None  # bytes/s of a point-to-point state hop once measured (ring window); None = the pair-link model


def apply_ring_fit(path=OUT / "ring" / "fit.json"):
    """override the [E] collective constants with the ring-window fit (fit_ring.py): ring AR / RS / AG fixed + slope, the 4-ring all-to-all, the pair
    link, the point-to-point hop.  Mapping to the model forms:  ar = fixed + 1.5 B / bw;  rs = fixed + 0.75 B / bw;  ag = fixed + 0.75 B / bw (B = full tensor
    bytes per chip);  a2a4 = fixed + factor x 0.75 B_held / bw_rs;  pair ar = fixed + B / (bw_rs x f), pair rs / ag = fixed + 0.5 B / (bw_rs x f).
    """
    global A2A_BYTES_FACTOR, PAIR_BW_FACTOR, P2P_FIXED, P2P_BW
    if not path.exists():
        return False
    f = json.loads(path.read_text())
    r = f.get("ring", {})
    if all(k in r for k in ("ar", "rs", "ag")):
        HW["link_ar"] = (r["ar"]["fixed_us"], 1.5e6 / r["ar"]["slope_us_per_byte"], 0.0)
        HW["link_rs"] = (r["rs"]["fixed_us"], 0.75e6 / r["rs"]["slope_us_per_byte"], 0.0)
        HW["link_ag"] = (r["ag"]["fixed_us"], 0.75e6 / r["ag"]["slope_us_per_byte"], 0.0)
    a2a = [r[k] for k in ("a2a_W2048", "a2a_W8192") if k in r]
    if a2a:
        A2A_FIXED[4] = sum(v["fixed_us"] for v in a2a) / len(a2a)
        A2A_BYTES_FACTOR = (sum(v["slope_us_per_byte"] for v in a2a) / len(a2a)) * HW["link_rs"][1] / 0.75e6
    pr = f.get("pair", {})
    fs = {k: pr[k] for k in ("ar", "rs", "ag") if k in pr}
    for k, v in fs.items():
        PAIR_FIXED[k] = v["fixed_us"]
    if fs:
        bw = HW["link_rs"][1]
        facs = [1e6 / (fs["ar"]["slope_us_per_byte"] * bw)] if "ar" in fs else []
        facs += [0.5e6 / (fs[k]["slope_us_per_byte"] * bw) for k in ("rs", "ag") if k in fs]
        PAIR_BW_FACTOR = sum(facs) / len(facs)
        A2A_FIXED[2] = A2A_FIXED[4] * 0.67
    p = f.get("p2p_hop1")
    if p:
        P2P_FIXED = p["fixed_us"]
        P2P_BW = 1e6 / p["slope_us_per_byte"]
    return True


LAYOUTS = {
    "L1 TP4": (1, 1, 4),
    "L3 SP2xTP2": (1, 2, 2),
    "L4 SP4": (1, 4, 1),
    "L5 DP4": (4, 1, 1),
    "L6 DP2xTP2": (2, 1, 2),
    "L7 DP2xSP2": (2, 2, 1),
}
LAYOUT_ORDER = ["L1 TP4", "L2 TP4+seqres", "L3 SP2xTP2", "L4 SP4", "L5 DP4", "L6 DP2xTP2", "L7 DP2xSP2"]


def coll(kind: str, n: int, nbytes: float) -> float:
    """us for AR / RS / AG / A2A over n chips. nbytes = full tensor bytes per chip (AR/RS input, AG output, A2A: everything a chip holds, own share included)."""
    if n <= 1 or nbytes <= 0:
        return 0.0
    if n == 4:
        if kind == "a2a":
            stock = A2A_FIXED[4] + A2A_BYTES_FACTOR * 0.75 * nbytes / HW["link_rs"][1] * 1e6
            # re-shard as all-gather of the whole tensor + a local slice: n x the bytes but the all-gather runs 10x faster than the stock all_to_all_async (ring window)
            via_ag = ring("ag", n * nbytes) + A2A_VIA_AG_EXTRA_US if A2A_VIA_AG else 1e18
            return min(stock, via_ag)
        return ring(kind, nbytes)
    assert n == 2
    bw = HW["link_rs"][1] * PAIR_BW_FACTOR
    if kind == "ar":
        return PAIR_FIXED["ar"] + 1.0 * nbytes / bw * 1e6
    if kind == "a2a":  # all_to_all_async is Ring-only (not supported on a pair): all-gather + local slice
        return PAIR_FIXED["ag"] + 0.5 * 2 * nbytes / bw * 1e6 + A2A_VIA_AG_EXTRA_US
    return PAIR_FIXED[kind] + 0.5 * nbytes / bw * 1e6


def p2p_us(nbytes: float) -> float:
    return P2P_FIXED + nbytes / (P2P_BW or HW["link_rs"][1] * PAIR_BW_FACTOR) * 1e6


def wchip(full: float, chip4: float, tp: int) -> float:
    return {1: full, 2: full / 2.0, 4: chip4}[tp]


# ------------------------------------------------------------------------------------------------ per-layer costs of one chunk (per chip, us)
def hc_sub_us(st, m_hc):
    H = D["H"]
    if SCALE[
        "hc_naive"
    ]:  # the unfused stock-op chain measured on one chip: rms_norm + down matmul + up matmul + 3 mul + 2 add on [M, 8192]
        w = dict(rms_norm_8192=1, **{"mm_down_8192x288": 1, "mm_up_320x8192": 1, "mul_8192": 3, "add_8192": 2})
        return sum(n * _interp(HCP[k], m_hc, 0.9) for k, n in w.items())
    fl = 2 * m_hc * (4 * H * D["R"] + D["R"] * 4 * H + 4 * H * 4)
    return pm.mm(fl, D["hc_bytes_sub"], st["hc_kb"] * 1e3 * m_hc, HW["tf_hc"] * st["tf_scale"], HW, m_hc)[0]


def gdn_layer(lay, o, st, Ug, tc):
    """GDN layer of one group chunk: matmuls on m = Ug*tc/sp tokens with heads/tp, scan per the sequence-shard mode; hand = state bytes moved per user at the end"""
    dp, sp, tp = lay
    H = D["H"]
    m = Ug * tc / sp
    tfs = st["tf_scale"]
    cols = GDN_COLS_FULL / tp
    hch = D["hv"] // tp
    sfx = {1: "full", 2: "tp2", 4: "tp4"}[tp]
    t_in = dense_us("gdn_in_" + sfx, m, st)  # [M] e1_dense.py
    t_out = dense_us("gdn_out_" + sfx, m, st)
    elt = st["gdn_kb"] * 1e3 * m * (4.0 / tp) / HW["bw_elt"] * 1e6
    scan_comm, hand = 0.0, 0.0
    state_all = GDN_STATE_BYTES * D["n_gdn"]
    if sp == 1:
        scan = scan_meas(Ug, tc, hch)
        # the state sits on the owner chip(s): decode wants 8 heads on each of the 4 chips
        hand = {1: 0.75, 2: 0.25, 4: 0.0}[tp] * state_all
    else:
        tcs = max(32, tc // sp)
        mode = o["gdn"]
        if (
            mode == "chain"
        ):  # users pipeline through the sp shards in micro-batches of mb users; each stage = stock op + a point-to-point state hop
            scan = min(
                (Ug // mb + sp - 1) * (scan_meas(mb, tcs, hch) + p2p_us(mb * hch * 128 * 128 * 4))
                for mb in (1, 2, 4, 8, 16, 32)
                if mb <= Ug and Ug % mb == 0
            )
            hand = {1: 0.75, 2: 0.25}[tp] * state_all  # final state sits at the last shard
        elif (
            mode == "a2a"
        ):  # Ulysses: q|k|v|g|beta re-sharded to head-parallel for the scan, the output back; each chip ends with its decode heads
            scan = scan_meas(Ug, tc, max(1, hch // sp))
            scan_comm = coll("a2a", sp, m * 16.6e3 / tp) + coll("a2a", sp, m * 8.2e3 / tp)
        else:  # 'prefix': local scan from zero + correction scan with the incoming state + (sp-1) state hops (needs a new kernel for the shard transition)
            scan = 1.8 * scan_meas(Ug, tcs, hch) + (sp - 1) * (p2p_us(Ug * hch * 128 * 128 * 4) + 4.0)
            hand = {1: 0.75, 2: 0.25}[tp] * state_all
    return dict(
        nc=t_in + t_out + elt + scan, scan=scan, comm_extra=scan_comm, hand_bytes=hand, mm=t_in + t_out, elt=elt
    )


def qsa_layer(lay, o, st, Ug, tc, pos0):
    dp, sp, tp = lay
    H = D["H"]
    Mg = Ug * tc
    tfs = st["tf_scale"]
    if tp == 4:  # decode layout: TP2 kv-head x DP2 users (pairs); one user: one pair works
        m_p = Mg / 2 if Ug >= 2 else Mg
        cols, wp, wo, qh_o = D["qsa_cols_chip"], D["qsa_proj_chip"], D["qsa_out_chip"], 8
    elif tp == 2:
        m_p = Mg / sp
        cols, wp, wo, qh_o = D["qsa_cols_chip"], D["qsa_proj_chip"], D["qsa_out_chip"], 8
    else:
        m_p = Mg / sp
        cols = QSA_COLS["q_per_head"] * 16 + QSA_COLS["kv_idx"] + QSA_COLS["kv_extra"]
        wp, wo, qh_o = D["qsa_proj_full"], D["qsa_out_full"], 16
    sfx = "full" if tp == 1 else "tp4"  # tp 2 and 4 both use the 8-q-head / 1-kv-head pair shard (decode pair layout)
    t_p = dense_us("qsa_proj_" + sfx, m_p, st)  # [M] e1_dense.py
    t_o = dense_us("qsa_out_" + sfx, m_p, st)
    elt = st["qsa_kb"] * 1e3 * m_p / HW["bw_elt"] * 1e6
    cx = pos0 + tc / 2.0
    ctx = pm.dense_ctx(pos0, tc)
    sparse = cx > HW["sdpa_ctx_cap"]

    def attn(att_tok, att_heads):
        t_att = (
            att_tok
            * att_heads
            * 4
            * D["qd"]
            * ctx
            / (sdpa_tf(att_heads * att_tok / Ug / 256.0 * min(Ug, 4)) * tfs * 1e12)
            * 1e6
        )  # [M] e1_scan.py sdpa; up to 4 users batched into the work units
        t_idx = (
            att_tok * (0.3 + 0.12 * cx / 8192.0) * (1.0 if st["prog"] else 0.5) if sparse else 0.0
        )  # 4 index heads on every chip
        t_gat = att_tok * 2051 * 512 / st["g_amort"] / HW["bw_dense"] * 1e6 if sparse else 0.0
        return t_att + t_idx + t_gat

    if dp == 4:  # one prompt group per chip: whole attention local, 16 q heads, own pool
        att, comm = attn(Mg, 16), 0.0
    elif tp == 4:
        att, comm = attn(m_p, 8), 0.0
    elif sp == 1:  # DP2xTP2: the pair IS the decode pair
        att, comm = attn(Mg, 8), 0.0
    else:
        # sequence-sharded QSA. (i) 'pair': all-to-all Q/K/V to the decode pair layout (where the K/V pool lives) and the output back;
        # (ii) 'sp-local': attention on the own shard, the chunk's K/V all-gathered + prior rows read from the pool: dense regime only
        # (beyond 2051 the sparse gather of 2051 rows per query would cross the ethernet: 279 KB per token at gather sharing 8)
        q_chip = qh_o * 512.0
        kv_tok = 2 * D["kvh"] * D["qd"] * 2.0 / tp
        pair_tok = (Mg / 2 if Ug >= 2 else Mg) if dp == 1 else Mg
        c_pair = coll("a2a", sp, m_p * (q_chip + kv_tok)) + coll("a2a", sp, m_p * q_chip)
        t_pair = attn(pair_tok, 8)
        best = (t_pair + c_pair, t_pair, c_pair)
        if not sparse:
            prior = min(pos0, 2051) * kv_tok / (HW["link_rs"][1] * PAIR_BW_FACTOR) * 1e6 if pos0 > 0 else 0.0
            c_spl = coll("ag", sp, Mg * kv_tok) + prior
            t_spl = attn(m_p, qh_o)
            if t_spl + c_spl < best[0]:
                best = (t_spl + c_spl, t_spl, c_spl)
        _, att, comm = best
    return dict(nc=t_p + t_o + elt + att, att=att, comm_extra=comm, mm=t_p + t_o)


def moe_layer(lay, o, st, Ug, tc, n_busy, users_call, comm_sub):
    """routed + shared experts of one group chunk. EP group gm: 4 = all chips (tokens of every busy group visible), 2 = inside a pair, 1 = replicated.
    Returns glue (shared expert + router + elementwise: takes the stack's glue gap) and routed (the measured / priced expert call time: no gap)
    """
    dp, sp, tp = lay
    H = D["H"]
    Mg = Ug * tc
    m_mix = Mg / sp
    tfs = st["tf_scale"]
    gm = o["moe_group"]
    kind = "consecutive" if users_call == 1 else "mixed"
    t_sh = pm.mm(
        2 * 3 * m_mix * H * (512 // tp),
        wchip(D["shared_full"], D["shared_chip"], tp),
        m_mix * H * 4,
        HW["tf_dense"] * tfs,
        HW,
        max(m_mix, 1),
    )[0]
    t_router = (2 * m_mix * H * D["E"]) / (HW["tf_dense"] * tfs * 1e12) * 1e6 + D["router_bytes"] / HW["bw_dense"] * 1e6
    elt = st["moe_kb"] * 1e3 * m_mix / HW["bw_elt"] * 1e6
    tier = st["moe"]
    cap = 128 if tier == "stock128" else st["moe_cap"]
    tok = {4: n_busy * Mg, 2: Mg, 1: Mg}[gm]  # tokens whose routed experts this chip's EP group computes
    n_call = min(tok, cap)
    ncall = math.ceil(tok / n_call)
    uniq, a_b, imb = pm.routing(int(n_call), kind)
    if gm == 1:
        pairs, active = D["K"] * n_call, uniq
    else:
        pairs, active = D["K"] * n_call / gm * imb, (a_b if gm == 4 else min(128.0, 2.0 * a_b))
    if tier == "stock128":
        per_call = STOCK128_US[0] + STOCK128_US[1] * active
    elif tier == "unified":
        per_call = (
            UNIFIED_US[0] * active
            + max(UNIFIED_US[1], UNIFIED_US[2] * pairs - UNIFIED_US[3])
            + MOE_GLUE_US_PER_TOKEN["unified"] * n_call * SCALE["moe_glue"]
        )
    else:  # packed
        rpe = pairs / max(active, 1.0)
        per_call = (
            PACKED_US[0]
            + active * max(PACKED_US[1], PACKED_US[2] * rpe * SCALE["moe_compute"])
            + MOE_GLUE_US_PER_TOKEN["packed"] * n_call * SCALE["moe_glue"]
        )
    routed = ncall * per_call * SCALE["moe"]
    pay = tok * H * 2.0
    if gm == 1:
        comm = 0.0
    elif gm == tp and sp == 1:
        comm = comm_sub  # the sub-block collective is the MoE gather / reduce too (x replicated inside the EP group)
    elif o["moe"] == "a2a" and gm == 4:
        comm = 2 * A2A_FIXED[4] + A2A_BYTES_FACTOR * MOE_CHIPS_HIT * 2 * 0.75 * pay / HW["link_rs"][1] * 1e6
    else:
        comm = coll("ag", gm, pay) + coll("rs", gm, pay)
    return dict(
        glue=t_sh + t_router + elt,
        comm=comm,
        routed=routed,
        ncall=ncall,
        call_tokens=n_call,
        active=active,
        pairs=pairs,
    )


def chunk_us(lay, o, stack, Ug, tc, pos0, n_busy, users_call):
    """one chunk of a group (Ug users x tc tokens at position pos0), all 40 layers, busiest chip, incl. the fitted fixed cost of S0"""
    dp, sp, tp = lay
    st = STK[stack]
    G = _gap(stack)
    m_mix = Ug * tc / sp
    rsh = bool(o["rshard"]) and tp > 1
    hc = 2 * hc_sub_us(st, m_mix / tp if rsh else m_mix)
    pay = m_mix * D["H"] * 2.0
    comm_sub = ((coll("rs", tp, pay) + coll("ag", tp, pay)) if rsh else coll("ar", tp, pay)) if tp > 1 else 0.0
    g = gdn_layer(lay, o, st, Ug, tc)
    q = qsa_layer(lay, o, st, Ug, tc, pos0)
    mo = moe_layer(lay, o, st, Ug, tc, n_busy, users_call, comm_sub)
    tg = max(G * (g["nc"] + hc + mo["glue"]) + mo["routed"], st["prog"] * HW["prog_floor_us"])
    tq = max(G * (q["nc"] + hc + mo["glue"]) + mo["routed"], (st["prog"] + 20) * HW["prog_floor_us"])
    cg = comm_sub + g["comm_extra"] + mo["comm"]
    cq = comm_sub + q["comm_extra"] + mo["comm"]
    total = D["n_gdn"] * (tg + cg) + D["n_qsa"] * (tq + cq) + D["L"] * _fixed(stack)
    return dict(
        total=total,
        comm=D["n_gdn"] * cg + D["n_qsa"] * cq,
        gdn=tg + cg,
        qsa=tq + cq,
        hand_bytes=g["hand_bytes"],
        moe=mo,
        g=g,
        q=q,
    )


def request_time_us(lay, o, stack, Ug, S, tc, n_busy):
    """wall of one group batch: Ug users x S tokens in chunks of tc (the same size end to end) + the GDN state bytes to hand off per user"""
    t, pos, hand = 0.0, 0, 0.0
    users_call = n_busy * Ug
    while pos < S:
        step = min(tc, S - pos)
        q = 32 * lay[1]
        step = max(q, int(math.ceil(step / float(q)) * q))
        r = chunk_us(lay, o, stack, Ug, step, pos, n_busy, users_call)
        t += r["total"]
        hand = r["hand_bytes"]
        pos += step
    return t, hand


def handoff_us(hand_bytes: float) -> float:
    return HANDOFF_BASE_US + hand_bytes / HW["link_rs"][1] * 1e6


# ------------------------------------------------------------------------------------------------ DRAM
def dram_check(lay, o, stack, S, Ug, tc):
    """GiB per chip: decode weights 7.59 + resident prefill-layout dense copy + expert copies + decode state sized for S + prefill working set"""
    dp, sp, tp = lay
    gm = o["moe_group"]
    state = 0.483 + 5.345 / 32768 * S  # decode pool of 16 users/chip sized for S tokens [M b5-model]
    extra = EXTRA_DENSE_GIB[tp] + {4: 0.0, 2: EXPERT_RING_GIB, 1: 3 * EXPERT_RING_GIB}[gm]
    m3_copy = EXPERT_PEREXPERT_GIB * (4 // gm) if STK[stack]["moe"] == "unified" else 0.0
    ws = Ug * tc * (16e3 / (tp if o["rshard"] else 1) + 60e3 + 48e3) / GiB
    free_m2 = 31.831 - (7.590 + extra + state + ws)
    return dict(
        extra_gib=extra,
        ws_gib=ws,
        free_m2=free_m2,
        free_m3=free_m2 - EXPERT_PEREXPERT_GIB * (4 // gm),
        m3_copy=m3_copy,
        free=free_m2 - m3_copy,
    )


# ------------------------------------------------------------------------------------------------ scenario search
TCS = (512, 1024, 2048, 4096, 8192)
TP4_RES = {"L1 TP4": 0, "L2 TP4+seqres": 1}


def options_for(lay, rs=None, pin=None):
    dp, sp, tp = lay
    for r in (0, 1) if tp > 1 else (0,):
        if rs is not None and r != rs:
            continue
        for moe in ("agrs", "a2a") if MOE_A2A_ALLOWED else ("agrs",):
            for gm in {1: (4,), 2: (4, 2), 4: (4, 1)}[dp]:
                if gm != 4 and moe == "a2a":
                    continue
                for gdn in ("chain", "a2a", "prefix") if sp > 1 else ("-",):
                    o = dict(rshard=r, moe=moe, moe_group=gm, gdn=gdn)
                    if pin is None or all(o[k] == v for k, v in pin.items()):
                        yield o


def evaluate(lay, stack, U, S, rs=None, new_kernel_ok=True, pin=None):
    """best configuration per metric (max / mean TTFT over the U requests) of one layout and scenario: dict(max=(s, cfg), mean=(s, cfg))"""
    dp, sp, tp = lay
    n_busy = min(dp, U)
    n = math.ceil(U / dp)  # users of the fullest group
    best = {}
    for o in options_for(lay, rs, pin):
        if o["gdn"] == "prefix" and not new_kernel_ok:
            continue
        for tc in TCS:
            if tc > S and tc != TCS[0]:
                continue
            tcs = min(tc, S)
            if tcs < 32 * sp:
                continue
            d = dram_check(lay, o, stack, S, n, tcs)
            if d["free"] < FREE_MARGIN_GIB:
                continue
            for policy in ("batch", "serial"):
                if policy == "serial" and n == 1:
                    continue
                Ug = n if policy == "batch" else 1
                t_us, hb = request_time_us(lay, o, stack, Ug, S, tcs, n_busy)
                h = handoff_us(hb)
                if policy == "batch":
                    t_max, t_mean = (t_us + n * h) / 1e6, (t_us + (n + 1) / 2.0 * h) / 1e6
                else:
                    t_max, t_mean = n * (t_us + h) / 1e6, (n + 1) / 2.0 * (t_us + h) / 1e6
                cfg = dict(opt=o, tc=tcs, policy=policy, m3_fits=d["free_m3"] >= FREE_MARGIN_GIB, free_gib=d["free"])
                for key, val in (("max", t_max), ("mean", t_mean)):
                    if key not in best or val < best[key][0]:
                        best[key] = (val, cfg)
    return best


ROWS = (
    # name, layout, residual pin (TP4 only), option pin
    ("L1 TP4", (1, 1, 4), 0, None),
    ("L2 TP4+seqres", (1, 1, 4), 1, None),
    ("L3 SP2xTP2", (1, 2, 2), None, None),
    ("L4 SP4", (1, 4, 1), None, None),
    ("L5 DP4 (repl experts)", (4, 1, 1), None, {"moe_group": 1}),
    ("L5' DP4 + EP4 experts", (4, 1, 1), None, {"moe_group": 4}),
    ("L6 DP2xTP2 (EP2)", (2, 1, 2), None, {"moe_group": 2}),
    ("L6' DP2xTP2 + EP4", (2, 1, 2), None, {"moe_group": 4}),
    ("L7 DP2xSP2 (EP2)", (2, 2, 1), None, {"moe_group": 2}),
    ("L7' DP2xSP2 + EP4", (2, 2, 1), None, {"moe_group": 4}),
)


def rank_rows(stack, U, S, new_kernel_ok=True):
    return [(n, evaluate(lay, stack, U, S, rs=rs, new_kernel_ok=new_kernel_ok, pin=pin)) for n, lay, rs, pin in ROWS]


SCENARIOS_U = (1, 4, 32)
SCENARIOS_S = (1024, 4096, 8192, 32768)


def fmt_cfg(c):
    o = c["opt"]
    bits = [f"Tc{c['tc']}", c["policy"]]
    if o["gdn"] != "-":
        bits.append("gdn:" + o["gdn"])
    bits.append("moe:" + (o["moe"] if o["moe_group"] == 4 else "EP2" if o["moe_group"] == 2 else "repl"))
    if o["rshard"]:
        bits.append("resSP")
    return " ".join(bits)


HEADLINE = ((1, 8192), (4, 8192), (32, 8192), (1, 32768), (32, 32768))


def _perturbations():
    """(name, apply, undo): one weakest input changed at a time (+-20 % on the [E] constants, larger swings where nothing is measured)"""
    P = []
    mod = sys.modules[__name__]

    def scale(d, key, f):
        old = d[key]
        return (lambda: d.__setitem__(key, old * f)), (lambda: d.__setitem__(key, old))

    def scale_link(f):
        old = {k: HW[k] for k in ("link_ar", "link_rs", "link_ag")}

        def ap():
            for k, (a, b, c) in old.items():
                HW[k] = (a, b * f, c)

        def un():
            for k, v in old.items():
                HW[k] = v

        return ap, un

    def setattr_pair(name, val):
        old = getattr(mod, name)
        return (lambda: setattr(mod, name, val)), (lambda: setattr(mod, name, old))

    for nm, (ap, un) in (
        ("dense matmul time x1.2 (rate x0.83)", scale(SCALE, "dense", 1.2)),
        ("dense matmul time x0.8 (rate x1.25)", scale(SCALE, "dense", 0.8)),
        ("routed-expert call time x1.2", scale(SCALE, "moe", 1.2)),
        ("routed-expert call time x0.8", scale(SCALE, "moe", 0.8)),
        ("expert kernel compute x2 (packed tier only)", scale(SCALE, "moe_compute", 2.0)),
        ("MoE glue x0.8", scale(SCALE, "moe_glue", 0.8)),
        ("MoE glue x1.2", scale(SCALE, "moe_glue", 1.2)),
        ("MoE glue x0.5", scale(SCALE, "moe_glue", 0.5)),
        ("MoE glue x2", scale(SCALE, "moe_glue", 2.0)),
        ("eth link bandwidth x0.8", scale_link(0.8)),
        ("eth link bandwidth x1.2", scale_link(1.2)),
        ("eth link bandwidth x0.5", scale_link(0.5)),
        ("eth link bandwidth x1.5", scale_link(1.5)),
        ("GDN scan time x1.2", scale(SCALE, "scan", 1.2)),
        ("GDN scan time x0.8", scale(SCALE, "scan", 0.8)),
        ("SDPA rate x0.5", scale(SCALE, "sdpa", 0.5)),
    ):
        P.append((nm, ap, un))
    P.append(
        (
            "HC glue = measured stock-op chain (unfused)",
            lambda: SCALE.__setitem__("hc_naive", 1),
            lambda: SCALE.__setitem__("hc_naive", 0),
        )
    )
    a2f = dict(A2A_FIXED)
    a2b = A2A_BYTES_FACTOR

    def old_a2a():  # the pre-ring-window assumption for the stock all_to_all_async: 30 us fixed, bytes = 1.2 x the reduce-scatter bytes (7-8x faster than measured)
        A2A_FIXED.update({4: 30.0, 2: 20.0})
        globals()["A2A_BYTES_FACTOR"] = 1.2

    def old_a2a_undo():
        A2A_FIXED.update(a2f)
        globals()["A2A_BYTES_FACTOR"] = a2b

    P.append(("stock all_to_all at the pre-window assumed speed (x8 faster)", old_a2a, old_a2a_undo))
    P.append(("all-gather re-shard extra 10 -> 30 us per call", *setattr_pair("A2A_VIA_AG_EXTRA_US", 30.0)))
    pbf = PAIR_BW_FACTOR
    P.append(
        (f"pair-link bandwidth factor {pbf:.2f} (fitted) -> {pbf / 2:.2f}", *setattr_pair("PAIR_BW_FACTOR", pbf / 2))
    )
    P.append((f"pair-link bandwidth factor {pbf:.2f} (fitted) -> 1.0", *setattr_pair("PAIR_BW_FACTOR", 1.0)))
    g1 = pm.GAP["S1"]
    P.append(("S1 glue gap 1.3 -> 1.66", lambda: pm.GAP.__setitem__("S1", 1.66), lambda: pm.GAP.__setitem__("S1", g1)))
    ga = STK["S1"]["g_amort"]
    P.append(
        (
            "QSA gather sharing 8x -> 1x",
            lambda: STK["S1"].__setitem__("g_amort", 1.0),
            lambda: STK["S1"].__setitem__("g_amort", ga),
        )
    )
    hk = STK["S1"]["hc_kb"]
    P.append(
        (
            "HC bytes 56 -> 190 KB/token (unfused)",
            lambda: STK["S1"].__setitem__("hc_kb", 190.0),
            lambda: STK["S1"].__setitem__("hc_kb", hk),
        )
    )
    return P


DP4_REPL = "L5 DP4 (repl experts)"


def sensitivity(stack="S1", exclude=()):
    """winner and margin to the runner-up per headline scenario under each perturbation (rows in `exclude` are not candidates)"""
    out = {}
    for name, ap, un in [("central", lambda: None, lambda: None)] + _perturbations():
        ap()
        try:
            row = {}
            for U, S in HEADLINE:
                rows = rank_rows(stack, U, S, True)
                ok = sorted(((n, r["max"][0]) for n, r in rows if "max" in r and n not in exclude), key=lambda v: v[1])
                sp4 = next(t for n, t in ok if n == "L4 SP4")
                row[f"U{U}/S{S}"] = (ok[0][0], ok[1][1] / ok[0][1], ok[1][0], ok[0][1], sp4 / ok[0][1])
            out[name] = row
        finally:
            un()
    return out


STACK_VARIANTS = (
    (
        "S1",
        True,
        "S1 target build: packed-routing moe_compute (PR #67897 port, priced from measured parts) + fused glue; 'prefix' GDN (needs a NEW kernel) allowed",
    ),
    ("S1", False, "S1 target build, stock-op GDN only (chain / a2a)"),
    (
        "S1U",
        False,
        "S1U = S1 with the stock unified_routed_expert_moe (measured; +4.2 GiB per-expert copy at EP4); stock-op GDN only",
    ),
    ("S0", False, "S0 stock ops today: 128-token moe_compute blocks (measured), unfused glue, stock-op GDN only"),
)


RING_FIT_APPLIED = (
    apply_ring_fit()
)  # at import: measured collectives replace the [E] constants when the ring window has run


def run(write=True):
    lines, res = [], {}
    P = lines.append
    P(
        "PREFILL layout shootout v2 (CPU model driven by one-chip MEASURED tables: dense matmul, GDN scan, SDPA hd256, MoE tiers, HC chain; ring / pair collectives MEASURED in the 22:30 UTC 4-chip window: b6/ring/fit.json)"
    )
    P(
        "inputs: b6/e1/*.jsonl [M]; prefill_cost_model.py constants [M]/[R]/[C]; [M4] b6/ring/*.jsonl (AR / RS / AG / all_to_all_async / point_to_point); unmeasured: MoE glue 0.45 (unified) / 0.15 (packed) us/token [E], packed-routing kernel [E from measured parts], head slice after the all-gather re-shard [E]"
    )
    P("")
    for stack, kern, label in STACK_VARIANTS:
        P(f"=== {label} ===")
        for U in SCENARIOS_U:
            for S in SCENARIOS_S:
                rows = rank_rows(stack, U, S, kern)
                ok = sorted(((n, r["max"][0], r["mean"][0], r) for n, r in rows if "max" in r), key=lambda v: v[1])
                win = ok[0]
                P(
                    f"-- {stack}{'' if kern else '-stock'} U={U:2d} S={S:5d}: winner by max TTFT = {win[0]} ({win[1]:.3f} s = {U*S/win[1]/1e3:.1f}K tok/s)"
                )
                key = f"{stack}{'k' if kern else 's'}/U{U}/S{S}"
                res[key] = {}
                for n, r in rows:
                    if "max" not in r:
                        P(f"   {n:14s} does not fit DRAM")
                        res[key][n] = None
                for n, tmax, tmean, r in ok:
                    P(
                        f"   {n:14s} max {tmax:8.3f} s  mean {tmean:8.3f} s  {U*S/tmax/1e3:6.1f}K tok/s  x{tmax/win[1]:.2f}  [{fmt_cfg(r['max'][1])}]"
                    )
                    res[key][n] = dict(
                        max_s=tmax,
                        mean_s=tmean,
                        tok_s=U * S / tmax,
                        cfg_max=fmt_cfg(r["max"][1]),
                        cfg_mean=fmt_cfg(r["mean"][1]),
                        mean_cfg_policy=r["mean"][1]["policy"],
                        free_gib=r["max"][1]["free_gib"],
                        m3_fits=r["max"][1]["m3_fits"],
                    )
        P("")
    P(
        "=== winner table (max TTFT in s): SP4 | best layout on the decode EP4 expert layout (no extra expert DRAM) | + EP2 pair-local experts (+4.9 GiB) | + DP4 replicated experts (+14.8 GiB) ==="
    )
    EP4_FAMILY = (
        "L1 TP4",
        "L2 TP4+seqres",
        "L3 SP2xTP2",
        "L4 SP4",
        "L5' DP4 + EP4 experts",
        "L6' DP2xTP2 + EP4",
        "L7' DP2xSP2 + EP4",
    )
    EP2_EXTRA = ("L6 DP2xTP2 (EP2)", "L7 DP2xSP2 (EP2)")
    tab = {}
    for stack, kern in (("S0", False), ("S1U", False), ("S1", True)):
        P(f"  {stack}: scenario | SP4 | best EP4-family (name) | best +EP2 | DP4-repl")
        for U in SCENARIOS_U:
            for S in SCENARIOS_S:
                rows = {n: r["max"][0] for n, r in rank_rows(stack, U, S, kern) if "max" in r}
                b4 = min(EP4_FAMILY, key=lambda n: rows[n])
                b2 = min(EP4_FAMILY + EP2_EXTRA, key=lambda n: rows[n])
                dp = rows.get(DP4_REPL)
                tab[f"{stack}/U{U}/S{S}"] = dict(
                    sp4=rows["L4 SP4"], best_ep4=(b4, rows[b4]), best_ep2=(b2, rows[b2]), dp4_repl=dp
                )
                P(
                    f"   U={U:2d} S={S//1024:2d}K | {rows['L4 SP4']:7.3f} | {rows[b4]:7.3f} ({b4.split(' (')[0].split(' +')[0]}, SP4 x{rows['L4 SP4']/rows[b4]:.2f}) | {rows[b2]:7.3f} ({b2.split(' (')[0]}) | "
                    + (f"{dp:7.3f} (x{rows['L4 SP4']/dp:.2f})" if dp else "no fit")
                )
    res["winner_table"] = tab
    P("")
    P(
        "=== mean TTFT over the U requests (s; each layout picks its own best policy: batch = all prompts finish together, serial = one by one): SP4 | best EP4-family | DP4-repl ==="
    )
    mtab = {}
    for stack, kern in (("S0", False), ("S1U", False), ("S1", True)):
        P(f"  {stack}")
        for U in SCENARIOS_U[1:]:
            for S in SCENARIOS_S:
                rr = {n: r for n, r in rank_rows(stack, U, S, kern) if "mean" in r}
                rows = {n: r["mean"][0] for n, r in rr.items()}
                b4 = min(EP4_FAMILY, key=lambda n: rows[n])
                dp = rows.get(DP4_REPL)
                mtab[f"{stack}/U{U}/S{S}"] = dict(
                    sp4=rows["L4 SP4"],
                    best_ep4=(b4, rows[b4]),
                    dp4_repl=dp,
                    sp4_policy=rr["L4 SP4"]["mean"][1]["policy"],
                    best_policy=rr[b4]["mean"][1]["policy"],
                )
                P(
                    f"   U={U:2d} S={S//1024:2d}K | SP4 {rows['L4 SP4']:7.3f} ({rr['L4 SP4']['mean'][1]['policy']}) | best {rows[b4]:7.3f} ({b4.split(' (')[0].split(' +')[0]} {rr[b4]['mean'][1]['policy']}, SP4 x{rows['L4 SP4']/rows[b4]:.2f}) | "
                    + (f"DP4-repl {dp:7.3f}" if dp else "DP4-repl no fit")
                )
    res["mean_table"] = mtab
    P("")
    P(
        "=== SP4 vs the best layout, per stack (max TTFT; x = SP4 time / best time; DP4-repl listed apart because it needs +14.8 GiB and a replicated-expert kernel nobody has measured) ==="
    )
    for stack, kern in (("S0", False), ("S1U", False), ("S1", True)):
        cells = []
        for U in SCENARIOS_U:
            for S in SCENARIOS_S:
                rows = rank_rows(stack, U, S, kern)
                ok = {n: r["max"][0] for n, r in rows if "max" in r}
                dep = {n: t for n, t in ok.items() if n != DP4_REPL}
                best = min(dep, key=dep.get)
                cells.append(
                    (
                        U,
                        S,
                        ok["L4 SP4"] / dep[best],
                        best.split(" (")[0],
                        ok["L4 SP4"] / ok[DP4_REPL] if DP4_REPL in ok else None,
                    )
                )
        res.setdefault("sp4_vs_best", {})[stack] = cells
        P(
            f"  {stack:3s} "
            + " | ".join(
                f"U{u}/S{s//1024}K x{x:.2f} ({b})" + (f" [DP4-repl {r:.2f}x faster]" if r and r > 1.0 else "")
                for u, s, x, b, r in cells
            )
        )
    P("")
    for stack, excl, label in (
        ("S1", (), "S1 packed MoE (priced), all rows"),
        ("S1", (DP4_REPL,), "S1 packed MoE (priced), DP4-repl excluded"),
        ("S1U", (), "S1U measured unified op"),
    ):
        P(
            f"=== sensitivity of the winner ({label}; max TTFT): winner (margin to runner-up; SP4 / winner) per headline scenario ==="
        )
        sens = sensitivity(stack, excl)
        res.setdefault("sensitivity", {})[label] = {k: {kk: list(vv) for kk, vv in v.items()} for k, v in sens.items()}
        cen = {k: v[0] for k, v in sens["central"].items()}
        for name, row in sens.items():
            cells = []
            for k, (w, m, r2, t, sp) in row.items():
                flag = "" if w == cen[k] else " FLIP"
                cells.append(f"{k}: {w.split(' (')[0].split(' +')[0]} x{m:.2f} sp4 x{sp:.2f}{flag}")
            P(f"  {name:42s} " + " | ".join(cells))
        P("")
    P(
        "=== DRAM per chip, 16 users/chip decode pool sized for S (GiB; 31.83 usable): resident weights incl. the prefill-layout copies, free after the stack's expert copy ==="
    )
    for n, lay, rs, pin in ROWS:
        if n not in ("L4 SP4", "L2 TP4+seqres", DP4_REPL, "L5' DP4 + EP4 experts"):
            continue
        for S in (8192, 16384, 32768):
            o = next(options_for(lay, rs, pin))
            d = dram_check(lay, o, "S1", S, 4 if lay[0] == 4 else 1, 2048)
            P(
                f"  {n:24s} S={S:5d}: weights {7.59 + d['extra_gib']:5.2f}  free with packed MoE (0 extra) {d['free_m2']:6.2f}  free with unified op (+{EXPERT_PEREXPERT_GIB * (4 // o['moe_group']):.1f}) {d['free_m3']:6.2f}"
            )
            res.setdefault("dram", {})[f"{n}/S{S}"] = d
    P("")
    if write:
        (OUT / "prefill_shootout.json").write_text(json.dumps(res, indent=1, default=float))
        (OUT / "prefill_shootout.txt").write_text("\n".join(lines) + "\n")
    return lines, res


if __name__ == "__main__":
    print("\n".join(run()[0]))
