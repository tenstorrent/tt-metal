# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: write b6/PREFILL_DECISION.md from the shootout model (every model number in the text is computed here, so the document re-renders after the ring
window changes the collective constants:  env -u TT_VISIBLE_DEVICES python make_decision_doc.py)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import prefill_layouts as pl  # noqa: E402

OUT = pl.OUT
_, R = pl.run(write=True)
W, MT, SENS, DRAM = R["winner_table"], R["mean_table"], R["sensitivity"], R["dram"]
SS = (1024, 4096, 8192, 32768)
ROW = {
    "L1": "L1 TP4",
    "L2": "L2 TP4+seqres",
    "L3": "L3 SP2xTP2",
    "L4": "L4 SP4",
    "L5p": "L5' DP4 + EP4 experts",
    "L7p": "L7' DP2xSP2 + EP4",
    "L5": pl.DP4_REPL,
}
KEY = {"S0": "S0s", "S1U": "S1Us", "S1": "S1k"}


def t(stack, U, S, row):
    return R[f"{KEY[stack]}/U{U}/S{S}"][ROW[row]]["max_s"]


def rng(vals, fmt="{:.2f}"):
    return fmt.format(min(vals)) + "-" + fmt.format(max(vals))


def ratios(stack_list, U_list, num, den="L4", S_list=SS):
    return [
        t(s, U, S, num) / t(s, U, S, den)
        for s in stack_list
        for U in U_list
        for S in S_list
        if ROW[num] in R[f"{KEY[s]}/U{U}/S{S}"] and R[f"{KEY[s]}/U{U}/S{S}"][ROW[num]]
    ]


def nm(n):
    return n.split(" (")[0].split(" +")[0].replace("L5' DP4", "L5' DP4+EP4").replace("L7' DP2xSP2", "L7' DP2xSP2+EP4")


def wtable():
    L = [
        "| U | S | S0 stock today: SP4 / best | S1U unified op: SP4 / best (layout) | S1 packed: SP4 / best (layout) | SP4 vs best (S1U) |",
        "|---|---|---|---|---|---|",
    ]
    for U in (1, 4, 32):
        for S in SS:
            c = []
            for st in ("S0", "S1U", "S1"):
                w = W[f"{st}/U{U}/S{S}"]
                b = w["best_ep4"]
                c.append(f"{w['sp4']:.3f} / {b[1]:.3f}" + ("" if b[0] == "L4 SP4" else f" ({nm(b[0])})"))
            w = W[f"S1U/U{U}/S{S}"]
            L.append(f"| {U} | {S // 1024}K | {c[0]} | {c[1]} | {c[2]} | x{w['sp4'] / w['best_ep4'][1]:.2f} |")
    return "\n".join(L)


def mtable():
    L = ["| U | S | SP4 mean (S1U) | best mean (S1U, layout, policy) | SP4 / best |", "|---|---|---|---|---|"]
    for U in (4, 32):
        for S in SS:
            m = MT[f"S1U/U{U}/S{S}"]
            L.append(
                f"| {U} | {S // 1024}K | {m['sp4']:.3f} ({m['sp4_policy']}) | {m['best_ep4'][1]:.3f} ({nm(m['best_ep4'][0])}, {m['best_policy']}) | x{m['sp4'] / m['best_ep4'][1]:.2f} |"
            )
    return "\n".join(L)


def sp4_ratio(stack, U_list, kind):
    tab = W if kind == "max" else MT
    return [tab[f"{stack}/U{U}/S{S}"]["sp4"] / tab[f"{stack}/U{U}/S{S}"]["best_ep4"][1] for U in U_list for S in SS]


def sens_range(label, scen, idx):
    vals = [row[scen][idx] for row in SENS[label].values()]
    return min(vals), max(vals)


def dram_row(name, label_extra=""):
    cells = []
    for S in (8192, 16384, 32768):
        d = DRAM[f"{name}/S{S}"]
        cells.append(d)
    w = 7.59 + cells[0]["extra_gib"]
    packed = " / ".join(f"{d['free_m2']:.2f}" for d in cells)
    uni = (
        " / ".join(f"{d['free_m3']:.2f}" for d in cells)
        if cells[0]["free_m3"] > 0
        else "does not fit (" + " / ".join(f"{d['free_m3']:.1f}" for d in cells) + ")"
    )
    return f"| {name} | {w:.2f} | {packed} | {uni} |"


def jl(name):
    f = OUT / "ring" / name
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


RING4, PAIR2 = jl("ring4.jsonl"), jl("pair2.jsonl")


def ring_table(rows, ops, title):
    """per-chip tensor bytes -> us (GB/s of the per-chip tensor) for M = 512 / 2048 / 8192 / 16384 rows of W = 2048 (2 / 8 / 32 / 64 MB)"""
    Ms = (512, 2048, 8192, 16384)
    L = [f"| {title} | 2 MB | 8 MB | 32 MB | 64 MB |", "|---|---|---|---|---|"]
    for name, op, W in ops:
        c = []
        for M in Ms:
            r = [x for x in rows if x.get("ev") == "coll" and x["op"] == op and x.get("M") == M and x.get("W", W) == W]
            c.append(f"{r[0]['us']:.0f} us ({r[0]['gbs']:.0f})" if r else "-")
        L.append(f"| {name} | " + " | ".join(c) + " |")
    return "\n".join(L)


def ring_doc():
    ops4 = [
        ("all_reduce", "ar", 2048),
        ("reduce_scatter dim 3", "rs", 2048),
        ("reduce_scatter token dim", "rs_tok", 2048),
        ("all_gather dim 3", "ag", 2048),
        ("all_gather token dim", "ag_tok", 2048),
        ("all_to_all_async W=2048 (held bytes)", "a2a", 2048),
        ("all_to_all_async W=8192 (held bytes)", "a2a", 8192),
    ]
    ops2 = [x for x in ops4 if not x[1].startswith("a2a")]
    p2p = [x for x in RING4 if x.get("ev") == "coll" and x["op"].startswith("p2p")]
    pl_ = (
        "| state tensor (mb users x 8 heads fp32) | "
        + " | ".join(
            f"{m} user(s): {x['bytes_in_per_chip'] / 1e6:.1f} MB" for m, x in ((1, p2p[0]), (4, p2p[3]), (16, p2p[6]))
        )
        + " |\n|---|---|---|---|\n"
    )
    pl_ += (
        "| point_to_point chip 0 -> 1 / 2 / 3 | "
        + " | ".join(
            f"{p2p[3 * i]['us']:.0f} / {p2p[3 * i + 1]['us']:.0f} / {p2p[3 * i + 2]['us']:.0f} us ({p2p[3 * i]['gbs']:.1f} GB/s)"
            for i in range(3)
        )
        + " |"
    )
    return (
        ring_table(RING4, ops4, "1x4 ring (us, GB/s of the per-chip tensor)")
        + "\n\n"
        + ring_table(PAIR2, ops2, "1x2 pair (all_to_all_async is Ring-only)")
        + "\n\n"
        + pl_
    )


gdn_alt = {}
for stk in ("S1U", "S1"):
    base = pl.evaluate((1, 4, 1), stk, 1, 8192)["max"][0]
    pl.A2A_VIA_AG = False
    stock_only = pl.evaluate((1, 4, 1), stk, 1, 8192, pin={"gdn": "a2a"})["max"][0]
    pl.A2A_VIA_AG = True
    gdn_alt[stk] = dict(
        a2a=base,
        chain=pl.evaluate((1, 4, 1), stk, 1, 8192, pin={"gdn": "chain"})["max"][0],
        prefix=pl.evaluate((1, 4, 1), stk, 1, 8192, pin={"gdn": "prefix"})["max"][0],
        stock_a2a=stock_only,
    )
GA = gdn_alt["S1U"]
u_op = pl.UNIFIED_US[0] * 60 + max(
    pl.UNIFIED_US[1], pl.UNIFIED_US[2] * 10070 - pl.UNIFIED_US[3]
)  # 4096 tokens, 64 local experts, busiest chip
pk_op = pl.PACKED_US[0] + 60 * max(pl.PACKED_US[1], pl.PACKED_US[2] * 10070 / 60)
G = pl.MOE_GLUE_US_PER_TOKEN
fit = "MEASURED in the ring window (b6/ring/fit.json)" if pl.RING_FIT_APPLIED else "[E] (ring window pending)"
S1U_U1_8K = t("S1U", 1, 8192, "L4")
l3 = ratios(("S0", "S1U", "S1"), (1,), "L3")
l2 = ratios(("S0", "S1U", "S1"), (1,), "L2")
l1 = ratios(("S0", "S1U", "S1"), (1,), "L1")
l5p = ratios(("S0", "S1U", "S1"), (1,), "L5p")
l5 = ratios(("S0", "S1"), (1,), "L5")
dp_u4 = [W[f"S1/U{U}/S{S}"]["sp4"] / W[f"S1/U{U}/S{S}"]["dp4_repl"] for U in (4, 32) for S in SS]
dp_vs_ep4 = [W[f"S1/U{U}/S{S}"]["best_ep4"][1] / W[f"S1/U{U}/S{S}"]["dp4_repl"] for U in (4, 32) for S in SS]
ep2_gain = [
    W[f"{k}/U{U}/S{S}"]["best_ep4"][1] / W[f"{k}/U{U}/S{S}"]["best_ep2"][1]
    for k in ("S1U", "S1")
    for U in (4, 32)
    for S in SS
]
dp_mean = [MT[f"S1/U{U}/S{S}"]["sp4"] / MT[f"S1/U{U}/S{S}"]["dp4_repl"] for U in (4, 32) for S in SS]
lab_u, lab_p = "S1U measured unified op", "S1 packed MoE (priced), DP4-repl excluded"
u1_margin_u = [SENS[lab_u][p][k][1] for p in SENS[lab_u] for k in ("U1/S8192", "U1/S32768")]
u1_margin_p = [SENS[lab_p][p][k][1] for p in SENS[lab_p] for k in ("U1/S8192", "U1/S32768")]
u1_flip = [
    p for p in SENS[lab_u] if any(not SENS[lab_u][p][k][0].startswith("L4 SP4") for k in ("U1/S8192", "U1/S32768"))
]
sp4_over_u = [SENS[lab_u][p][k][4] for p in SENS[lab_u] for k in ("U4/S8192", "U32/S8192", "U32/S32768")]
pm20 = "; ".join(
    f"{lbl}: U1 8K {SENS[lab_u][lbl]['U1/S8192'][0].split(' (')[0]} by x{SENS[lab_u][lbl]['U1/S8192'][1]:.3f}, U4 8K {SENS[lab_u][lbl]['U4/S8192'][0].split(' (')[0]} (SP4 x{SENS[lab_u][lbl]['U4/S8192'][4]:.2f} behind)"
    for lbl in ("eth link bandwidth x0.8", "eth link bandwidth x1.2", "MoE glue x0.8", "MoE glue x1.2")
)
worst_u1 = min(SENS[lab_u], key=lambda p: SENS[lab_u][p]["U1/S8192"][1])
doc = f"""# PREFILL_DECISION (B6-PREFILL-SHOOTOUT) - collectives {fit}

Tags: [M] measured on one chip (b6/e1/*.jsonl; e1_moe / e1_dense / e1_scan.py), [M4] measured on the 4-chip ring / 2-chip pair in the 22:30 UTC window (b6/ring/*.jsonl; e1_ring.py, fitted by fit_ring.py), [R] repo / earlier agents' measurements, [C] computed, [E] estimate.
Model: `models/demos/blackhole/qwen4_35b_a3b/tests/perf/prefill/prefill_layouts.py` (7 layouts x MoE dispatch x GDN / QSA cross-shard modes x hand-off, driven by the one-chip tables and the ring fit; this file is generated by `make_decision_doc.py`).
Full tables: `b6/prefill_shootout.txt` / `.json`.  Do NOT build in this task: the winner is a spec, not an implementation.
Stacks: S0 = stock ops today (128-token moe_compute blocks [M], unfused glue, calibrated to the measured Qwen3.8 slab); S1U = S1 glue + the stock unified per-expert MoE op [M]; S1 = S1 glue + packed-routing moe_compute port [E from measured parts].

## 1. Verdict
1. **U=1 (one prompt): SP=4 (sequence-sharded, weights replicated, EP4 experts = the decode ring layout) is the fastest layout in every MoE tier at every length 1K-32K, but the runner-up SP2xTP2 is a near tie.** 8K [S1U]: SP4 {S1U_U1_8K:.3f} s; SP2xTP2 {t('S1U', 1, 8192, 'L3'):.3f} (+{(t('S1U', 1, 8192, 'L3') / S1U_U1_8K - 1) * 100:.0f}%; {rng(l3)}x across tiers and lengths); TP4+seqres {t('S1U', 1, 8192, 'L2'):.3f} (+{(t('S1U', 1, 8192, 'L2') / S1U_U1_8K - 1) * 100:.0f}%; {rng(l2)}x); TP4 {t('S1U', 1, 8192, 'L1'):.3f} ({rng(l1)}x); DP2xSP2 {t('S1U', 1, 8192, 'L7p'):.3f}; **SP=1 DP=4 (one chip per prompt, EP4 experts) {t('S1U', 1, 8192, 'L5p'):.3f} s = {rng(l5p)}x slower: it idles three chips at U=1.** The user's expectation (SP4 faster than DP4 for a single prompt) is confirmed with margin; SP4 vs SP2xTP2 is not decided by compute but by the pair / ring link: halving the link bandwidth flips it by 1-2%.
2. **U>=4 (a burst): DP-style layouts win max TTFT over SP4 by {rng(sp4_ratio('S1U', (4, 32), 'max'))}x [S1U, measured unified op] / {rng(sp4_ratio('S1', (4, 32), 'max'))}x [S1 packed, priced]**: DP4+EP4 (one prompt per chip, experts still on the EP4 decode layout) or, within ~5%, DP2xTP2 / DP2xSP2. Mean TTFT: SP4 serial ties up to U=4 ({rng(sp4_ratio('S1U', (4,), 'mean'))}x) and loses at U=32 ({rng(sp4_ratio('S1U', (32,), 'mean'))}x).
3. **DP4 with replicated experts is dead on the measured stock op** (D-45): the unified op costs ~22.7 us per active expert [M], so 256 local experts take 6.4 ms per 4096-token call vs 1.8 ms for the 64 EP4 experts [M], and its per-expert copy would add +16.9 GiB (does not fit). It stays alive only on paper: under the *priced* packed-routing kernel, DP4-replicated would beat SP4 by {rng(dp_u4)}x (max) / {rng(dp_mean)}x (mean) at U>=4 and the best EP4-family layout by {rng(dp_vs_ep4)}x, but that needs the unmeasured 256-local-expert kernel and +14.8 GiB of experts (free {DRAM[pl.DP4_REPL + '/S8192']['free_m2']:.1f} / {DRAM[pl.DP4_REPL + '/S32768']['free_m2']:.1f} GiB at S=8K / 32K x 16 users/chip). Revisit it only after the packed-routing port exists (section 9, step 6).
4. **One layout does NOT cover every scenario within 10%.** SP4 is within 10% of the best layout for U=1 (x1.00) and on mean TTFT for U<=4 ({rng(sp4_ratio('S1U', (4,), 'mean'))}x), but is {rng(sp4_ratio('S1U', (4,), 'max'))}x behind on max TTFT at U=4 and {rng(sp4_ratio('S1U', (32,), 'max'))}x / {rng(sp4_ratio('S1U', (32,), 'mean'))}x behind (max / mean) at U=32; the gaps grow in the S1 tier ({rng(sp4_ratio('S1', (4, 32), 'max'))}x max). **Build SP4 first (it is the U=1 TTFT and the default), then the DP4+EP4 mode for bursts (a sp=1 specialisation of the same code, +10-14 h)**; a single DP4+EP4-only build would be {rng(l5p)}x slower at U=1.
5. **Collectives were the largest unknown and the ring window changed the SP4 design, not the ranking**: the stock `all_to_all_async` runs at only 11.6 GB/s [M4] (7x below the model's assumption), so the Ulysses / pair re-shards are built as all-gather + local slice (all-gather 130-160 GB/s [M4]): SP4 8K U=1 S1U {GA['a2a']:.3f} s vs {GA['stock_a2a']:.3f} s with the stock a2a ({GA['stock_a2a'] / GA['a2a']:.2f}x), and 'chain' GDN via the 4 GB/s point-to-point hop is {GA['chain'] / GA['a2a']:.2f}x slower than the a2a form, 'prefix' {GA['prefix'] / GA['a2a']:.2f}x.

## 2. What was measured (chip 0 for the one-chip items, chips 0-3 for the ring; real-text routing, trace replay) and what it changed
- **MoE [M]**: `unified_routed_expert_moe` (stock, per-expert bfp4, op only): t = 22.65 A + max(312, 0.055 P - 188) us (A active experts, P routed pairs; +-7% over 12 points; PCC 0.979 = bfp4 floor). 64 local experts: 1.7 / 1.8 / 3.3 / 5.5 ms at 2048 / 4096 / 16384 / 32768 box tokens; 256 local: 5.5 / 6.0 / 6.4 ms at 512 / 2048 / 4096 tokens. The ~22.7 us per-expert floor (vs 3.97 us streaming) is what an EP4 call amortises and a DP4-replicated call cannot.
- **Stock `moe_compute` at 128 tokens/call [M]**: block 398 / 402 / 416 us at A = 45 / 47 / 51 (op 276-295 us): 3.1 us/token/layer, ~2x my earlier assumption. S0 at 8K U=1 is {t('S0', 1, 8192, 'L4'):.2f} s vs {S1U_U1_8K:.2f} s with the unified op: **the stock 128-token path cannot be the prefill MoE.**
- **Dense matmul [M]** (bf16 x bfp8, HiFi2, best of prefill / auto config): full width N=12544 reaches 130-147 TFLOP/s at M>=512; the TP4 shard N=3136 only 72-96 (M=512: 88 us, 2048: 299 us, 4096: 550 us): dense is 1.3-1.5x cheaper per token in SP4 than in TP4. The prefill config fails L1 at M>=4096 for N>=3136 (auto config ~97 TFLOP/s).
- **GDN scan [M]**: `chunk_gated_delta_rule` with `initial_state`, **flat q/k/v form** (token-major, in-kernel norm): depends only on BH = users x heads (BH=32 T=2048 451 us; BH=64 T=4096 1.94 ms), within +-25% of my model. The rank-4 head-split form is 3.9x slower: the build must use the flat form.
- **SDPA hd256 causal [M]**: 4-84 TFLOP/s by parallel work units (8q/1kv T=4096 0.82 ms; 16q/2kv T=2048 0.49 ms): poor at short chunks, so users must be batched into one call.
- **HC glue [M]**: the unfused stock chain (rms_norm + K=8192 N=288 matmul + K=320 N=8192 matmul + 5 eltwise on [M,8192]) costs 0.9-1.4 us/token per sub-block (rms_norm alone 115 us at M=128, 1.26 ms at M=8192): fuse it or keep it on the token-sharded residual.
- **Collectives [M4]** (1x4 ring with FABRIC_1D_RING, 1x2 pair with FABRIC_1D; bf16 [M, 2048] per chip, trace replay; GB/s = per-chip tensor bytes / time; fit in b6/ring/fit.json):

{ring_doc()}

  Findings: all_reduce 58-65 GB/s, reduce_scatter 99-110, all_gather 130-160 at >= 8 MB, i.e. within 20% of the earlier constants (all_reduce 13% faster, all_gather 20% faster): the TP-style collective costs were right. **The stock all_to_all_async is 7x slower than assumed (11.6 GB/s of the held bytes, independent of width), is Ring-topology only (no pair), and needs two persistent [M, W/4] buffers plus a global semaphore; the point-to-point GDN-state hop is 4.0 GB/s with ~136 us fixed at 0.5 MB, independent of hop count (0.5 ms per user-batch of 4).** A 1x2 pair is ~20-30% slower than the ring per byte (no second neighbour) with 29-62 us fixed.
- **Not measured [E]**: MoE glue per call token (unified: packing {G['unified'] - G['packed']:.2f} + combine {G['packed']:.2f} = {G['unified']:.2f} us; packed: {G['packed']:.2f} us), the packed-routing kernel (134 us fixed + A x max(3.97 us stream, 0.055 us x rows per expert)), the deepseek-style dispatch / combine all-to-all for the MoE (stock a2a is 7x slower than assumed, so the all-gather / reduce-scatter dispatch is the only option modelled), the local head slice after the all-gather re-shard ({pl.A2A_VIA_AG_EXTRA_US:.0f} us per call), sparse SDPA beyond 2051 context.

## 3. Winner per scenario (max TTFT, seconds; "best" = best layout on the decode EP4 expert layout)
{wtable()}

Mean TTFT over the U requests (each layout picks its best policy; batch = all finish together, serial = one by one):
{mtable()}

Notes: U=1 winner is SP4 in all three MoE tiers; margin over SP2xTP2 {rng(l3)}x, TP4+seqres {rng(l2)}x, TP4 {rng(l1)}x, DP4+EP4 {rng(l5p)}x. DP4-replicated (S1 priced only) would be {rng(dp_u4)}x faster than SP4 at U>=4: dead on the measured op (section 1, item 3). DP2xSP2 / DP2xTP2 with EP2 experts (+4.9 GiB, +8.4 GiB with the unified op) beat L5' by a further {rng([(x - 1) * 100 for x in ep2_gain], '{:.0f}')}% (S1U / S1, U>=4) at the cost of a second expert copy: not worth it.

## 4. SP4 design chosen by the model (stock ops only, no new kernel)
- Dense weights replicated per chip in an interleaved prefill copy (+1.42 GiB [C], the `prefill_linear` pattern of main's decode_matmul); activations token-sharded, residual / HC on M/4 tokens.
- GDN: the stock scan with `initial_state` (flat form) on head-sharded q|k|v|g|beta. **The token-to-head re-shard is `all_gather` (token dim) + local head slice, not `all_to_all_async`** [M4]: an all-gather of the 17 MB held per chip (4096-token chunk) is 0.43 ms vs ~1.5 ms for the stock a2a. The output re-shard back to token shards is the same trick; state ends on the decode head owner (zero hand-off bytes). 8K U=1 S1U: a2a-via-all-gather {GA['a2a']:.3f} s, stock a2a {GA['stock_a2a']:.3f} s, 'prefix' (new kernel) {GA['prefix']:.3f} s, 'chain' (point-to-point hop 4 GB/s, pipeline of micro-batches) {GA['chain']:.3f} s.
- QSA: re-shard Q/K/V to the decode pair layout where the K/V pool lives (same all-gather + slice), local attention, output back; 'sp-local' (all-gather K/V) only below the 2051 sparse threshold.
- MoE: EP4 with all-gather x / reduce-scatter out on the decode expert ring layout [M4: 130 / 105 GB/s] (0 extra DRAM with the packed-routing kernel; +4.2 GiB per-expert copy with the unified op).
- Chunks of 4096-8192 tokens (whole machine per chunk, per tt-fast-prefill); first token + MTP tap from the decode head. Transient DRAM of the gather re-shard: one [chunk, 8192] bf16 buffer (67 MB at 4096 tokens), inside the working-set margin.

## 5. Sensitivity (+-20% / larger swings on the weakest inputs; full grids in prefill_shootout.txt)
- U=1: SP4 is the winner under every perturbation except {"none" if not u1_flip else ", ".join(u1_flip)}, where SP2xTP2 wins by 1-2% (= noise). Perturbations: dense time x0.8/x1.2, MoE call x0.8/x1.2, MoE glue x0.5/x2, scan x0.8/x1.2, SDPA x0.5, HC unfused, links x0.5/x1.5, the stock all_to_all at the old (8x faster) assumption, the all-gather re-shard extra x3, pair link x0.5 / no penalty, glue gap 1.66, QSA gather sharing. Margin to the runner-up (S1U) {rng(u1_margin_u)}x, (S1 priced) {rng(u1_margin_p)}x; smallest under "{worst_u1}". The weakest inputs are the link bandwidth (now measured; at -20% the U=1 margin is a dead heat, halving it flips U=1 by 1-2%) and the unmeasured MoE glue. +-20% on those two [S1U]: {pm20}. SP4 vs SP2xTP2 is decided by the link, not by compute.
- U>=4 (S1U): SP4 / winner stays {rng(sp4_over_u)}x across all perturbations at the headline scenarios (U=4 8K, U=32 8K / 32K); the winner alternates between L5', L6 and L7 (0-3% apart: noise), so the DP-style mode can start as DP4+EP4 (simplest).
- Biggest single swing in absolute TTFT: the HC glue (0.9-1.4 us/token unfused vs ~0.1 fused) and the MoE glue (+-0.2 us per call token = +-65 ms at 8K, U=1): fused HC and the packed-routing kernel are worth more than any layout choice below 10%.

## 6. DRAM ledger (per chip, GiB of 31.83 usable; 16 users/chip decode pool sized for S; prefill working set for one 2048-token chunk)
| layout | weights resident | free at S=8K / 16K / 32K (packed-routing MoE, 0 extra) | with the unified op (+4.2 per-expert copy; x4 if replicated) |
|---|---|---|---|
{dram_row("L4 SP4")}
{dram_row("L2 TP4+seqres")}
{dram_row("L5' DP4 + EP4 experts")}
{dram_row(pl.DP4_REPL)}
SP4 costs +1.4 GiB over the decode footprint; DP4-replicated leaves {DRAM[pl.DP4_REPL + '/S32768']['free_m2']:.1f} GiB at 32K x 16 users/chip (no room for a burst's working set): another reason it is out.

## 7. Open items before this becomes a build spec
- Collectives are now measured [M4]; remaining unknowns are the [E] items at the end of section 2: MoE glue per call token (sensitivity x0.5 / x2 in section 5) and the local head slice after the all-gather re-shard.
- First-build check (hours inside step 1): one SP4 GDN layer end-to-end with the all-gather re-shard vs the flat-form scan on the box, to confirm the modelled 0.66 ms re-shard + 0.38 ms scan per 4096-token chunk.

## 8. MoE port: packed-routing moe_compute (PR #67897, commit 834e1a17acb, not on main) vs the stock per-expert path
| | stock per-expert (`unified_routed_expert_moe`, on main) | packed-routing `moe_compute` (port) |
|---|---|---|
| status | works today, measured; PCC 0.979 | 11 files, +1162/-280 lines (5 kernels + program factory + tests), branch atupe/qwen38-flash-next; 3 commits since touch the same directory on main (#67595, #65300, #67012): expect conflicts; nothing measured here |
| per-token rate at 4096-token calls (EP4, busiest chip) | {u_op / 4096:.2f} us/token/layer op [M] + {G['unified']:.2f} glue [E] = {u_op / 4096 + G['unified']:.2f} | {pk_op / 4096:.2f} op + {G['packed']:.2f} glue [E from measured parts] = {pk_op / 4096 + G['packed']:.2f} |
| 8K U=1 TTFT (SP4) | {S1U_U1_8K:.3f} s [model] | {t('S1', 1, 8192, 'L4'):.3f} s [model, priced] ({(t('S1', 1, 8192, 'L4') / S1U_U1_8K - 1) * 100:.0f}%) |
| extra DRAM per chip | +4.2 GiB (per-expert bfp4 copy; x4 if experts replicated) | 0 (same ring layout as decode) |
| engineering hours [E] | 8-12 h: weight copy loader, counts / offsets / row-index packing on device, combine, PCC + perf | 16-24 h: cherry-pick + resolve against main's moe_compute, C++ rebuilds, large-call validation to 4096 tokens, hang risk in the tilize reader / writer kernels (coordinator warm_resets) |
| 128-token stock path | 3.1 us/token/layer [M]: S0 = {t('S0', 1, 8192, 'L4'):.2f} s at 8K U=1: not viable | |
Recommendation: ship the unified op first (measured, no kernel risk, fits: {DRAM['L4 SP4/S32768']['free_m3']:.1f} GiB free at S=32K x 16 users/chip); do the packed-routing port as step 5 only if the TTFT gain ({(1 - t('S1', 1, 8192, 'L4') / S1U_U1_8K) * 100:.0f}% at 8K U=1) and the 4.2 GiB matter once SP4 is running. The packed-routing kernel also removes the on-device packing glue that the unified op needs (modelled, section 5).

## 9. Build order, hours [E], risks
1. SP4 skeleton on stock ops (S0, 8K U=1 {t('S0', 1, 8192, 'L4'):.2f} s): 30-40 h. Risks: all-gather re-shard buffers and the head slice, K/V pool write layout, state placement on the decode head owner; the stock a2a is NOT used.
2. Unified-op MoE (S1U, {S1U_U1_8K:.2f} s at 8K): +8-12 h.
3. Fused HC + elementwise glue (S1 glue gap 1.3 vs 1.55; HC 0.1 vs 0.9-1.4 us/token): +20-30 h.
4. DP4+EP4 burst mode (sp=1 specialisation of the same code, one prompt per chip): +10-14 h; gain at U>=4: max {rng(sp4_ratio('S1U', (4, 32), 'max'))}x, mean at U=32 {rng(sp4_ratio('S1U', (32,), 'mean'))}x.
5. Packed-routing MoE port: +16-24 h, {(1 - t('S1', 1, 8192, 'L4') / S1U_U1_8K) * 100:.0f}% TTFT at 8K, -4.2 GiB.
6. (Optional, only after 5) replicated-experts DP4 mode: +8-12 h on top of the packed kernel, +14.8 GiB; priced {rng(dp_vs_ep4)}x faster than DP4+EP4 at U>=4 [E]: verify the 256-local-expert kernel on the box first.
Risks: sparse regime beyond 2051 context unmeasured (same for all layouts, but SP / DP-local layouts keep the K/V pool on one pair); dense prefill config L1 failures at M>=4096 (use the auto config); SDPA hd256 poor at short chunks; MoE glue unmeasured; the SP4 vs SP2xTP2 margin (1-7%) is inside the model error (do not build SP2xTP2: no gain beyond the model error and one more layout path).

## 10. tt-fast-prefill skill checks
- Prefill layout may differ from decode layout: yes; hand-off = GDN S + conv ring (30 layers, 63 MB / user), QSA K/V + index pool / ring, PLE conv ring, HC residual R at the last token (MTP drafter tap), first token from the decode head; modelled cost 0.47 ms / user + moved state (0 for SP4 / TP4, 0.25 x 63 MB for tp=2, 0.75 x 63 MB for DP4 / SP chain: <= 0.6 ms / user at 82 GB/s).
- Tail-zone layers do not apply to Qwen4: every GDN layer carries the recurrent state of all tokens and every QSA layer needs all K/V rows, so all 40 layers run on every token.
- Whole-machine chunks per request beat per-row windows: confirmed (U=1: SP4 {rng(l5p)}x faster than one-chip-per-prompt; DSV4's 67% idle at B=16 is the same effect).
- Storage-first state (prefill writes the decode layout directly), traced chunks with per-chunk values as device data, chunk classes (1K / 4K / 8K): all assumed by the SP4 design above.
"""
(OUT / "PREFILL_DECISION.md").write_text(doc)
print(f"wrote {OUT / 'PREFILL_DECISION.md'} ({len(doc.split())} words)")
