# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-M (D-759) host model of the 32 / 64-row-native MoE expert kernel: per-layer cost vs distinct experts A and verify rows, for B = 4 / 8 / 16.  No device.

  python km_model.py table            # stock vs row-group kernel per (B, W) at the proxy A (corr / indep, x1.12), saving per round
  python km_model.py design           # per-expert compute vs DRAM time of every (group, blocks-per-core) layout at 32 / 64 rows, cores used
  python km_model.py handshake        # modelled us / expert of the credit / valid hand-shake: serial credit vs pre-granted (audit D-790)
  python km_model.py sens             # saving at 32 rows vs the two unmeasured kernel parameters (fixed us, slope us)
  python km_model.py c5 --h0 F --h1 F [--stock-jsonl G] [--k2a8-jsonl H]   # C5 (KV_TWOTILE_K7 s4): B = 8 K = 7 as two 32-row halves; exit 0 CALL_TWICE / 10 CONDITIONAL / 12 WEIGHT_REUSE / 3 no data
  python km_model.py readout --jsonl F [--stock-jsonl G]   # the KM chip window: fit RG us = F + s A, saving vs the stock curve, verdict (exit 0 PASS / 10 CONDITIONAL / 12 STOP / 3 no data)

Everything is [E] until the KM chip cell runs.  Anchors [M]: stock moe_compute LoFi 32 rows (G-M0, D-702) = 48.8 + 4.161 A us / layer; K2a rows 8 (D-222 / D-227) = 17 + 3.8..3.99 A; K2a rows 16 = 5.74 us /
expert + ~7 us fixed (D-255); custom_mm = 2.87 us per 8-row block per expert per core (192 weight tiles x 14.9 ns, RUNGB_DIAGNOSIS); DRAM floor 3.889 us / expert at 455 GB/s (KC_MOE_FLOOR.md).
"""

from __future__ import annotations

import argparse
import math

import numpy as np

LAYERS_MOE = 39  # D-745: 4.16 us / expert x 39 layers
EL = 64  # local experts per chip
STOCK = lambda a: 48.8 + 4.161 * a  # noqa: E731  us / layer, stock moe_compute LoFi 32 rows (G-M0)
K2A_FIXED, K2A_SLOPE_DRAM = 17.0, 3.99  # K2a rows 8: fixed us / layer, DRAM-bound us / expert
BLOCK_US = 2.87  # custom_mm + SwiGLU epilogue / down, per 8-row block per expert per core (16 cores, 192 tiles each)
CORES_MAX = 110  # harvested chip 2 (the real grid; the sim has 120)
# unmeasured kernel parameters of the row-group kernel (K-M): fixed cost over K2a rows 8 (4x x gather, 4x scores, mcast set-up, 32-row route decode),
# and the slope over the DRAM-bound rate (mcast hand-shake latency, receiver start skew)
RG_FIXED_EXTRA, RG_SLOPE_EXTRA = 4.0, 0.10

# proxy of K-C (KC_MOE_FLOOR.md s2): busiest-chip distinct local experts, real G0 tap-A hidden states through the real routers; T = B x W rows
T_PTS = np.array([8, 16, 20, 24, 32])
A_CORR = np.array([13.1, 18.6, 20.5, 22.3, 25.3])  # B = 4 users x W consecutive tokens (within-user overlap)
A_INDEP = np.array(
    [14.1, 20.7, 23.0, 25.2, 28.6]
)  # same number of rows drawn independently (many users, few tokens each)


def a_uniform(t: float) -> float:
    return EL * (1 - (1 - 8 / 256) ** t)


def _fit(y: np.ndarray):
    """A(T) = 64 (1 - exp(-l T^g)): 2-parameter fit to the proxy points (grid search: no scipy)."""
    best = None
    for g in np.linspace(0.3, 1.0, 141):
        for l in np.exp(np.linspace(math.log(0.005), math.log(0.5), 400)):
            e = float(((EL * (1 - np.exp(-l * T_PTS**g)) - y) ** 2).sum())
            if best is None or e < best[0]:
                best = (e, l, g)
    return best[1], best[2]


_FITS = {"corr": _fit(A_CORR), "indep": _fit(A_INDEP)}


def a_of(t: float, kind: str) -> float:
    l, g = _FITS[kind]
    return min(EL, EL * (1 - math.exp(-l * t**g)))


def rg_layout(rows: int, group: int):
    """Row blocks of 8 over `group` cores per reader: blocks per core, cores per program, DRAM / compute time per expert [us]."""
    blocks = rows // 8
    nb = -(-blocks // group)
    cores = 16 * group
    comp = BLOCK_US * nb
    return dict(
        blocks=blocks,
        group=group,
        nb=nb,
        cores=cores,
        fits=cores <= CORES_MAX,
        comp=comp,
        per_expert=max(K2A_SLOPE_DRAM, comp),
    )


def rg_us(a: float, rows: int, group: int, fixed_extra=RG_FIXED_EXTRA, slope_extra=RG_SLOPE_EXTRA) -> float:
    lay = rg_layout(rows, group)
    return K2A_FIXED + fixed_extra + (lay["per_expert"] + (slope_extra if lay["comp"] <= K2A_SLOPE_DRAM else 0.0)) * a


def best_group(rows: int):
    c = [rg_layout(rows, g) for g in (1, 2, 4, 8) if rows // 8 >= g]
    c = [x for x in c if x["fits"]]
    return min(c, key=lambda x: (x["per_expert"], x["cores"]))


# stock at 64 rows: the op is row-flat up to 32 rows (D-255); beyond 32 rows no stock number exists (the front takes n <= 32): two 32-row calls = 2 x the fixed part
def stock_us(a: float, rows: int) -> float:
    return (
        STOCK(a) if rows <= 32 else STOCK(a) + 48.8 * (rows / 32 - 1)
    )  # second call pays its own fixed part (A is the union: weights read once only if fused: it is not)


# Hand-shake timing model of rg_mc.h (event recurrence, [E]: NoC latencies are assumptions, not measurements).  One reader's chunk stream of one program:
# xg = 2 chunks / expert of 36.9 KB, xd = 4 chunks / expert of 9.2 KB (110.6 KB per reader per expert = 3.99 us at 27.7 GB/s).
RG_LAT = dict(
    credit=0.45, mcast=0.45, bw=43.0
)  # us one way of a semaphore inc, us fixed mcast / valid latency, GB/s of one mcast link


def handshake_us(chunks_per_expert, chunk_bytes, ring, pregrant, n_exp=40, lat=None):
    """us per expert (slope between 10 and n_exp experts) of one program (gate|up or down) of a row group under the credit / valid protocol.
    Sender thread as in xg_reader.cpp: iteration c issues the DRAM read of chunk c, then waits read c - 1, sends it (credit wait, mcast, valid word,
    writes_flushed = the data departed, no round trip), pushes, and reserves 2 chunks of its own CB.  Receiver: serial = grant chunk q after reserve (iteration q);
    pregrant = credit window ring - 1 chunks (xg 2, xd 3): iteration q grants chunk q + ring - 2."""
    lat = lat or RG_LAT
    n = chunks_per_expert * n_exp
    td = chunk_bytes / 27.7e3  # DRAM us / chunk: 27.7 GB/s per reader
    tc = td * BLOCK_US / K2A_SLOPE_DRAM  # compute us / chunk (rate-matched to the 8-row block)
    tm = chunk_bytes / (lat["bw"] * 1e3)
    dep = (
        tm + 0.05
    )  # noc_async_writes_flushed = the request has DEPARTED the NIU (no round trip): the slot is reusable after the data left L1
    inf = float("inf")
    rd, land, push, pop, sp, grant, spush = ([inf] * n for _ in range(7))
    r_free = lambda k: pop[k - ring] if k >= ring else 0.0  # noqa: E731
    t, last_ack, t_rd = 0.0, 0.0, 0.0
    t_rd = rd[0] = td  # read 0 issued at 0
    for c in range(1, n + 1):
        if c < n:  # issue the read of chunk c (DRAM bandwidth is shared by the reads in flight)
            rd[c] = max(rd[c - 1], t) + td
        q = c - 1  # wait read q, send it
        t = max(t, rd[q])
        it_start = push[q - 1] if q else 0.0
        win = ring - 1 if pregrant else 1  # credit window (chunks); serial = grant q at iteration q
        if q == 0:
            for k in range(min(win, n)):
                grant[k] = lat["credit"]
        k = q + win - 1  # iteration q: reserve `win` chunks, grant chunk q + win - 1 (the others were granted before)
        if k < n and (q > 0 or win == 1):
            grant[k] = max(it_start, r_free(k)) + lat["credit"]
        t = max(t, grant[q])
        land[q] = t + tm + lat["mcast"]  # data + valid word arrive at the receivers
        last_ack = t + dep
        t = last_ack
        push[q] = max(it_start, land[q])  # receiver
        pop[q] = max(pop[q - 1] if q else 0.0, push[q]) + tc
        spush[q] = t  # sender's own push (it computes block 0)
        sp[q] = max(sp[q - 1] if q else 0.0, spush[q]) + tc
        if q + 2 - ring >= 0 and c < n:  # cb_reserve_back(2 chunks): its own pops of chunk q + 2 - ring
            t = max(t, sp[q + 2 - ring])
    k0 = 10 * chunks_per_expert
    return (pop[n - 1] - pop[k0 - 1]) / (n_exp - 10)


def handshake_slope(pregrant, lat=None):
    """us / expert of the whole row-group kernel (gate|up program + down program, run one after the other as in K2a)."""
    return handshake_us(2, 36864, 3, pregrant, lat=lat) + handshake_us(4, 9216, 4, pregrant, lat=lat)


CONFIGS = [  # (label, B, W, rows, A series)
    ("B=4  W=8 ", 4, 8, 32, "corr"),
    ("B=8  W=4 ", 8, 4, 32, "mix"),
    ("B=16 W=2 ", 16, 2, 32, "indep"),
    ("B=16 W=4 ", 16, 4, 64, "mix"),
]


def a_cfg(rows: int, kind: str, scale: float = 1.0) -> float:
    a = 0.5 * (a_of(rows, "corr") + a_of(rows, "indep")) if kind == "mix" else a_of(rows, kind)
    return min(EL, a * scale)


def table():
    print(
        f"{'config':10s} {'rows':>4s} {'A corr':>7s} {'A x1.12':>7s} {'stock us':>9s} {'RG us':>7s} {'save us/layer':>13s} {'save ms/round':>13s}  layout"
    )
    for lab, b, w, rows, kind in CONFIGS:
        lay = best_group(rows)
        for sc in (1.0, 1.12):
            a = a_cfg(rows, kind, sc)
            s, r = stock_us(a, rows), rg_us(a, rows, lay["group"])
            print(
                f"{lab:10s} {rows:4d} {a_cfg(rows, kind):7.1f} {a:7.1f} {s:9.1f} {r:7.1f} {s - r:13.1f} {(s - r) * LAYERS_MOE / 1000:13.2f}  "
                f"group {lay['group']} x {lay['nb']} blk/core, {lay['cores']} cores, {lay['per_expert']:.2f} us/expert"
            )
    print(
        "A(T) fits: corr l=%.4f g=%.3f, indep l=%.4f g=%.3f; fit error at the proxy points: corr %s indep %s"
        % (
            *_FITS["corr"],
            *_FITS["indep"],
            np.round(np.array([a_of(t, "corr") for t in T_PTS]) - A_CORR, 2),
            np.round(np.array([a_of(t, "indep") for t in T_PTS]) - A_INDEP, 2),
        )
    )
    print("uniform routing (upper bound) A at T = 32 / 64: %.1f / %.1f" % (a_uniform(32), a_uniform(64)))


def design():
    print("rows group blk/core cores fits  compute us/expert  DRAM us/expert  bound")
    for rows in (32, 64):
        for g in (1, 2, 4, 8):
            if rows // 8 < g:
                continue
            x = rg_layout(rows, g)
            print(
                f"{rows:4d} {g:5d} {x['nb']:8d} {x['cores']:5d} {str(x['fits']):5s} {x['comp']:16.2f} {K2A_SLOPE_DRAM:15.2f}  {'DRAM' if x['comp'] <= K2A_SLOPE_DRAM else 'COMPUTE'}"
            )


def sens():
    a = a_cfg(32, "corr", 1.12)
    print(f"saving ms/round at 32 rows, A = {a:.1f} (corr x1.12), vs stock {STOCK(a):.1f} us/layer")
    print("fixed_extra \\ slope_extra: " + "  ".join(f"{s:5.2f}" for s in (0.0, 0.1, 0.3, 0.6)))
    for fe in (0.0, 4.0, 8.0, 12.0):
        print(
            f"{fe:11.1f}  "
            + "  ".join(
                f"{(STOCK(a) - rg_us(a, 32, 4, fe, se)) * LAYERS_MOE / 1000:5.2f}" for se in (0.0, 0.1, 0.3, 0.6)
            )
        )


def readout(path: str, stock_path: str | None = None):
    """KM window records (``bench_cmm_pcc.py --rows 32 --time 1`` lines: rows, active, gate_up_us / down_us {median}) -> linear fit of the row-group block time (gate|up + down) over A, and its saving
    against the stock curve (G-M0 anchors, or the same-chip ``bench_wide_experts.py`` synthetic records of ``stock_path``).  PASS: saving at A = 25 >= 20 us / layer (0.78 ms / round) and slope <= 4.4 us / expert;
    STOP: saving < 8 us or slope > 5.0 (the compute-bound regime); else CONDITIONAL."""
    import json

    pts = []
    for l in open(path):
        d = json.loads(l)
        if d.get("rows") == 32 and d.get("ev") == "cmm_pcc" and "gate_up_us" in d and "down_us" in d:
            pts.append((d["active"], d["gate_up_us"]["median"] + d["down_us"]["median"]))
    if len({a for a, _ in pts}) < 3:
        print(json.dumps(dict(verdict="NO_DATA", points=pts)))
        raise SystemExit(3)
    a = np.array([p[0] for p in pts], float)
    t = np.array([p[1] for p in pts], float)
    sl, fx = np.polyfit(a, t, 1)
    stock = STOCK
    if stock_path:
        sp = []
        for l in open(stock_path):
            d = json.loads(l)
            if d.get("ev") == "synthetic_op":
                sp.append((d["A"], d["us"]))
        if len(sp) >= 2:
            ss, sf = np.polyfit([p[0] for p in sp], [p[1] for p in sp], 1)
            stock = lambda x, ss=ss, sf=sf: sf + ss * x  # noqa: E731
    save25 = stock(25.0) - (fx + sl * 25.0)
    verdict = "PASS" if save25 >= 20 and sl <= 4.4 else "STOP" if save25 < 8 or sl > 5.0 else "CONDITIONAL"
    out = dict(
        verdict=verdict,
        fixed_us=round(float(fx), 2),
        slope_us_per_expert=round(float(sl), 3),
        saving_us_per_layer_at_A25=round(float(save25), 2),
        saving_ms_per_round_at_A25=round(float(save25) * LAYERS_MOE / 1000, 3),
        model=dict(fixed_us=K2A_FIXED + RG_FIXED_EXTRA, slope=K2A_SLOPE_DRAM + RG_SLOPE_EXTRA),
        points=[(int(x), round(float(y), 2)) for x, y in zip(a, t)],
    )
    print(json.dumps(out))
    raise SystemExit({"PASS": 0, "CONDITIONAL": 10, "STOP": 12}[verdict])


C5_CALL_TWICE_US = 290.0  # KV_TWOTILE_K7 s4: RG-32 x2 per layer <= 290 us (11.3 ms / round at 39 layers): the 64-row MoE costs two calls, T's MoE gain over P is zero
C5_STOP_US = 330.0  # above: the call-twice floor eats the K=7 win (round > ~1.3x the 32-row round): the weight-reuse 64-row path is worth its weeks


def _us(d):
    return d["gate_up_us"]["median"] + d["down_us"]["median"]


def c5_readout(h0_path: str, h1_path: str, stock_path: str | None = None, k2a8_path: str | None = None):
    """C5 records: ``bench_cmm_pcc.py --rows 32 --shared --real_routing <half0|half1> --time 1`` of the SAME round i (case ``real{i}_c{chip}`` of both files = the two tiles of one
    B = 8 K = 7 round, ``km_cut_route.py``).  Per layer: RG-32 x2 = us(half0) + us(half1) averaged over the paired cases.  ``stock_path``: ``bench_wide_experts.py --src replay --B 8
    --widths 4`` records (ev wide_op, us at W = 4 = one 32-row tile) -> stock x2; ``k2a8_path``: ``bench_cmm_pcc.py --rows 8 --real_routing <blocks>`` -> mean K2a rows-8 call x 8.
    Verdict: <= 290 us CALL_TWICE (exit 0), <= 330 CONDITIONAL (10), else WEIGHT_REUSE (12)."""
    import json

    def load(path):
        out = {}
        for l in open(path):
            d = json.loads(l)
            if (
                d.get("ev") == "cmm_pcc"
                and "gate_up_us" in d
                and "down_us" in d
                and str(d.get("case", "")).startswith("real")
            ):
                out[d["case"]] = (d["active"], _us(d))  # real rounds only (the 4 synthetic edge cases are not rounds)
        return out

    h0, h1 = load(h0_path), load(h1_path)
    both = sorted(set(h0) & set(h1))
    if len(both) < 3:
        print(json.dumps(dict(verdict="NO_DATA", paired=len(both))))
        raise SystemExit(3)
    rg2 = float(np.mean([h0[c][1] + h1[c][1] for c in both]))
    out = dict(
        cases=len(both),
        rg32_x2_us_per_layer=round(rg2, 2),
        rg32_x2_ms_per_round=round(rg2 * LAYERS_MOE / 1000, 3),
        A_half0=round(float(np.mean([h0[c][0] for c in both])), 1),
        A_half1=round(float(np.mean([h1[c][0] for c in both])), 1),
        rg32_single_us=round(rg2 / 2, 2),
    )
    if stock_path:
        st = [json.loads(l) for l in open(stock_path)]
        st = [d["us"] for d in st if d.get("ev") == "wide_op" and d.get("W") == 4]
        if st:
            out.update(stock_x2_us_per_layer=round(2 * float(np.mean(st)), 2), stock_cases=len(st))
            out["saving_vs_stock_x2_us_per_layer"] = round(out["stock_x2_us_per_layer"] - rg2, 2)
    if k2a8_path:
        k = [v[1] for v in load(k2a8_path).values()]
        if k:
            out.update(k2a8_x8_us_per_layer=round(8 * float(np.mean(k)), 2), k2a8_cases=len(k))
    verdict = "CALL_TWICE" if rg2 <= C5_CALL_TWICE_US else "CONDITIONAL" if rg2 <= C5_STOP_US else "WEIGHT_REUSE"
    out["verdict"] = verdict
    out["rule"] = dict(call_twice_le_us=C5_CALL_TWICE_US, weight_reuse_gt_us=C5_STOP_US)
    print(json.dumps(out))
    raise SystemExit({"CALL_TWICE": 0, "CONDITIONAL": 10, "WEIGHT_REUSE": 12}[verdict])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["table", "design", "sens", "readout", "handshake", "c5"])
    ap.add_argument("--h0")
    ap.add_argument("--h1")
    ap.add_argument("--k2a8-jsonl")
    ap.add_argument("--jsonl")
    ap.add_argument("--stock-jsonl")
    a = ap.parse_args()
    if a.cmd == "readout":
        readout(a.jsonl, a.stock_jsonl)
    elif a.cmd == "c5":
        c5_readout(a.h0, a.h1, a.stock_jsonl, a.k2a8_jsonl)
    elif a.cmd == "handshake":
        for cr in (
            0.2,
            0.3,
            0.45,
            0.7,
        ):  # one-way semaphore / mcast latency, us (assumed: 0.45 = pessimistic, ~600 cycles)
            lat = dict(credit=cr, mcast=cr, bw=43.0)
            print(
                f"latency {cr}: serial {handshake_slope(False, lat):.2f}  pregrant {handshake_slope(True, lat):.2f} us/expert (DRAM bound 3.99, gate 4.4)"
            )
    else:
        {"table": table, "design": design, "sens": sens}[a.cmd]()
