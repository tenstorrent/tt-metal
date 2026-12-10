#!/usr/bin/env python3
"""Task 1685: reduce the marks job of the dense Flash attention op at 73,728 rows (blx04 job 496).

Three arms of one job, each a 6-forward clip under the streaming profiler:
  ph2m  kernel marks on (pack define 4098)      -> the phase split, per core and by core group
  ph2u  the same kernel root, marks off (2)     -> the measured op; marks' overhead = op(ph2m) - op(ph2u)
  ph2p  marks off, pack define 64 (row M3)      -> the pack-block-size timing arm

  reduce1685.py extract <out folder> <job> <arm> [<arm> ...]   zone CSV -> <red folder>/<arm>.pkl (slow; fasth3-cpu)
  reduce1685.py tables  <out folder> <job> [--out FILE]        the tables from the pickles (fast)

Built on tt-project/t1496/reduce1496.py (same row format: four TS_DATA rows a kernel run, three 21-bit fields of
64 cycles each); new here: per-core sums (for the 4-unit against 5-unit core groups), the attention ids from the
hook's op records (so the unmarked arms can be read), and the compute slots of task 1685's mark list.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1496"))
from reduce1496 import SAT, load_ops, num, role  # noqa: E402

COMPUTE = ["other (loop control, pops, wait Q, mask, last lap)", "wait K", "max pass tail (commit, pack, push)",
           "wait V", "Q.K multiply", "exp and row sum", "max reduce rows", "per-K-chunk set-up (row M4's lines)",
           "V multiply and accumulate", "rescale", "max pass lead-in (hand-shake, copy, init)",
           "out, reciprocal, normalize, end drains"]
READER = ["other", "ring wait (K/V from the neighbour chip)", "reserve K (compute is behind)",
          "reserve V (compute is behind)", "chain receive", "DRAM read K", "DRAM read V", "chain forward", "Q read",
          "set-up", "-", "-"]
WRITER = ["other", "ring wait", "wait on compute", "DRAM write", "barriers", "restore, prefetch", "set-up", "-", "-",
          "-", "-", "-"]
SL = {"unpack": COMPUTE, "math": COMPUTE, "pack": COMPUTE, "reader": READER, "writer": WRITER}
OPNAME = "ring_joint_scaled_dot_product_attention"
RED = "/home/smarton/fasth3/data/t1685/red"


def attn_ids(J):
    return sorted({int(r[3]) for r in J["recs"] if r[0] == "o" and r[1].endswith(OPNAME)})


def extract(path, ids, chunk=4_000_000):
    """-> sl: (core, rid, risc) rows with s0..s11 [cycles], n, nr, sat; kz: the kernel zone of (core, rid, risc)."""
    cols = {0: "chip", 1: "x", 2: "y", 3: "risc", 5: "t", 6: "v", 7: "rid", 10: "name", 11: "type"}
    idset = np.asarray(sorted(ids), dtype=np.int64)
    sl, kz, names, nrows = [], [], {}, 0
    for c in pd.read_csv(path, skiprows=2, header=None, usecols=list(cols), skipinitialspace=True, chunksize=chunk,
                         dtype={3: str, 10: str, 11: str}, na_filter=False):
        c.columns = [cols[i] for i in sorted(cols)]
        nrows += len(c)
        c = c[np.isin(num(c.rid), idset)]
        if not len(c):
            continue
        c = c.assign(name=c.name.str.strip(), type=c.type.str.strip(), risc=c.risc.str.strip())
        for k, n in c.groupby(["type", "name"]).size().items():
            names[k] = names.get(k, 0) + int(n)
        co = num(c.chip) * 10000 + num(c.x) * 100 + num(c.y)
        isd = ((c.type == "TS_DATA") & (c.name.str.startswith("T1496") | c.name.str.endswith("-KERNEL"))).to_numpy()
        if isd.any():
            d = c[isd]
            g = d.name.str[-1].map({"L": 0, "A": 0, "B": 1, "C": 2, "D": 3}).to_numpy()
            v = num(d.v).astype(np.uint64)
            o = pd.DataFrame({"core": co[isd], "rid": num(d.rid), "risc": d.risc.to_numpy()})
            f = [((v >> np.uint64(21 * i)) & np.uint64(SAT)).astype(np.int64) for i in range(3)]
            o["sat"] = sum((x == SAT).astype(np.int64) for x in f)
            o["n"] = (g == 0).astype(np.int64)
            o["nr"] = 1
            for s in range(12):
                o[f"s{s}"] = np.where(g == s // 3, f[s % 3], 0) * 64
            sl.append(o.groupby(["core", "rid", "risc"]).sum())
        isz = (c.type.isin(["ZONE_START", "ZONE_END"]) & c.name.str.endswith("-KERNEL")).to_numpy()
        if isz.any():
            z = c[isz]
            end = (z.type == "ZONE_END").to_numpy()
            t = num(z.t)
            o = pd.DataFrame({"core": co[isz], "rid": num(z.rid), "risc": z.risc.to_numpy(),
                              "n0": (~end).astype(np.int64), "n1": end.astype(np.int64),
                              "t0": np.where(end, 0, t), "t1": np.where(end, t, 0)})
            kz.append(o.groupby(["core", "rid", "risc"]).sum())
    slots = pd.concat(sl).groupby(level=[0, 1, 2]).sum().reset_index() if sl else pd.DataFrame()
    kzs = pd.concat(kz).groupby(level=[0, 1, 2]).sum().reset_index() if kz else pd.DataFrame()
    return {"slots": slots, "kz": kzs, "names": names, "nrows": nrows}


def tab(x):
    """(fwd, chip) sums -> median over forwards -> mean, fastest, slowest chip."""
    y = x.groupby(level=1).median()
    return float(y.mean()), float(y.min()), float(y.max())


def fwd_bounds(J):
    st = sorted((m["step"], m["opid"], m["pt"]) for m in J["marks"] if m.get("kind") == "DenoiseStep")
    n = st[1][1] - st[0][1]
    b = np.asarray([st[0][1] - n] + [s[1] for s in st], dtype=np.int64)
    wall = [(st[i][2] - st[i - 1][2]) * 1e3 for i in range(1, len(st))]
    return b, wall, [s[1] for s in st]


def fwd_of(rid, b):
    f = np.searchsorted(b, np.asarray(rid), side="right")
    return np.where(f >= len(b), 0, f)


def op_table(folder, job, arm, P):
    J = json.load(open(os.path.join(folder, arm, f"prof.{job}.json")))
    ids = attn_ids(J)
    b, wall, marks = fwd_bounds(J)
    ops = load_ops(os.path.join(folder, arm, f"ops.{job}.csv"))
    o = ops[ops.g.isin(ids)].groupby(["dev", "g"]).agg(c0=("c0", "min"), c1=("c1", "max"), ns=("ns", "sum"),
                                                       rows=("ns", "size"), cores=("cores", "max")).reset_index()
    o["fwd"] = fwd_of(o.g, b)
    o = o[o.fwd > 0]
    used = [k for k in sorted(o.fwd.unique()) if k > 1]
    u = o[o.fwd.isin(used)]
    dd = u.groupby(["fwd", "dev"]).ns.sum() / 1e6
    A = tab(dd)
    calls = u.groupby("fwd").g.nunique()
    # the size classes of the forward's calls: ms a call (mean of chips), by rank inside the forward
    pc = (u.groupby(["fwd", "g"]).ns.mean() / 1e6).reset_index()
    pc["k"] = pc.groupby("fwd").cumcount()
    cl = pc.groupby("k").ns.median()
    all_ns = ops.groupby(["dev", "g"]).ns.sum().reset_index()
    all_ns["fwd"] = fwd_of(all_ns.g, b)
    tot = tab(all_ns[all_ns.fwd.isin(used)].groupby(["fwd", "dev"]).ns.sum() / 1e6)
    P(f"{arm}: DenoiseStep marks at op ids {marks}; attention calls a forward {sorted(set(calls))}; cores an op "
      f"{sorted(u.cores.unique())}; forwards used {used}")
    P(f"  attention op {A[0]:.1f} ms a forward (fastest chip {A[1]:.1f}, slowest {A[2]:.1f}); every op of the forward "
      f"{tot[0]:.1f} ms (device time); forward by the hook clock {np.median(wall[-len(used):]):.1f} ms "
      f"({', '.join(f'{w:.0f}' for w in wall)})")
    big = cl[cl > 5]
    P(f"  calls over 5 ms: {len(big)} a forward, {big.sum():.1f} ms together, {big.min():.2f}..{big.max():.2f} ms each; "
      f"the other {len(cl) - len(big)}: {cl[cl <= 5].sum():.1f} ms")
    return {"J": J, "ids": ids, "b": b, "wall": wall, "o": o, "used": used, "dd": dd, "A": A, "tot": tot,
            "fwd_ms": float(np.median(wall[-len(used):])), "big_ms": float(big.sum()), "big_n": int(len(big))}


def kz_frame(R, T, cores5, sdpa):
    """the kernel zones of the SDPA cores of the used forwards, in ms, with the op's span of the same chip."""
    k = R["kz"]
    k = k[(k.n0 == 1) & (k.n1 == 1)].copy()
    k["chip"] = k.core // 10000
    k = k.merge(T["o"], left_on=["chip", "rid"], right_on=["dev", "g"])
    k = k[k.fwd.isin(T["used"])]
    k = k[pd.MultiIndex.from_frame(k[["core", "risc"]]).isin(sdpa)]
    f = k.ns / (k.c1 - k.c0) / 1e6
    k["dm"], k["sg"], k["eg"] = (k.t1 - k.t0) * f, (k.t0 - k.c0) * f, (k.c1 - k.t1) * f
    k["role"] = k.risc.map(role)
    k["grp"] = np.where(k.core.isin(cores5), "5-unit", "4-unit")
    return k


def tables(folder, job, P):
    res = {"job": str(job), "arms": {}}
    T = {}
    for arm in ("ph2m", "ph2u", "ph2p"):
        T[arm] = op_table(folder, job, arm, P)
        res["arms"][arm] = {"attention_ms": T[arm]["A"], "all_ops_ms": T[arm]["tot"], "forward_ms": T[arm]["fwd_ms"],
                            "used": [int(x) for x in T[arm]["used"]], "big_calls": T[arm]["big_n"],
                            "big_calls_ms": T[arm]["big_ms"]}
    same = T["ph2m"]["ids"] == T["ph2u"]["ids"] == T["ph2p"]["ids"]
    P(f"attention op ids the same in the three arms: {same} ({len(T['ph2m']['ids'])} ids a clip)")
    m, u, p = (T[a]["A"][0] for a in ("ph2m", "ph2u", "ph2p"))
    over = m - u
    P()
    P(f"marks' own overhead: op(ph2m) - op(ph2u) = {m:.1f} - {u:.1f} = {over:+.1f} ms a forward ({100 * over / u:+.1f} %); "
      f"by the hook clock {T['ph2m']['fwd_ms'] - T['ph2u']['fwd_ms']:+.1f} ms a forward")
    P(f"pack arm (row M3): op(ph2p, pack define 64) - op(ph2u, pack define 2) = {p:.1f} - {u:.1f} = {p - u:+.1f} ms a "
      f"forward; by the hook clock {T['ph2p']['fwd_ms'] - T['ph2u']['fwd_ms']:+.1f} ms a forward")
    res["overhead_ms"], res["pack_arm_delta_ms"] = over, p - u
    R = {a: pickle.load(open(os.path.join(RED, f"{a}.pkl"), "rb")) for a in ("ph2m", "ph2u", "ph2p")}
    for a in R:
        nm = R[a]["names"]
        t14 = sum(n for (ty, na), n in nm.items() if ty == "TS_DATA")
        P(f"{a}: zone CSV rows {R[a]['nrows']:,}; in the attention ids: TS_DATA (mark) rows {t14:,}, kernel zone rows "
          f"{sum(n for (ty, na), n in nm.items() if ty in ('ZONE_START', 'ZONE_END') and na.endswith('-KERNEL')):,}")
        res["arms"][a]["mark_rows"] = int(t14)
    # ---- the marked arm
    M = T["ph2m"]
    s = R["ph2m"]["slots"].copy()
    s["chip"] = s.core // 10000
    s["role"] = s.risc.map(role)
    P()
    P(f"ph2m marks: RISC names {sorted(s.risc.unique())}; ids with marks {s.rid.nunique()} "
      f"(the hook's attention ids {len(M['ids'])}); saturated fields {int(s.sat.sum())}; kernel runs without all "
      f"four rows {int((s.nr != 4 * s.n).sum())} of {len(s)}")
    s = s.merge(M["o"], left_on=["chip", "rid"], right_on=["dev", "g"])
    s = s[s.fwd.isin(M["used"]) & (s.n == 1) & (s.nr == 4)]
    f = s.ns / (s.c1 - s.c0) / 1e6
    for k in range(12):
        s[f"m{k}"] = s[f"s{k}"] * f
    sdpa = pd.MultiIndex.from_frame(s[["core", "risc"]].drop_duplicates())
    # the core groups: a core's Q.K multiply time over the forward against its chip's longest
    q = s[s.role == "unpack"].groupby(["chip", "core"]).m4.sum()
    ratio = q / q.groupby(level=0).transform("max")
    cores5 = set(ratio[ratio > 0.9].index.get_level_values(1))
    n5 = (ratio > 0.9).groupby(level=0).sum()
    n4 = (ratio <= 0.9).groupby(level=0).sum()
    r4 = ratio[ratio <= 0.9]
    P(f"core groups by Q.K multiply time / the chip's longest: over 0.9 (5 units of Q) {int(n5.min())}..{int(n5.max())} "
      f"cores a chip, the rest (4 units) {int(n4.min())}..{int(n4.max())}; the rest's ratio {r4.min():.3f}..{r4.max():.3f}"
      f", median {r4.median():.3f}; the 5-unit cores' ratio from {ratio[ratio > 0.9].min():.3f}")
    res["core_groups"] = {"five": [int(n5.min()), int(n5.max())], "four": [int(n4.min()), int(n4.max())],
                          "four_ratio_median": float(r4.median())}
    s["grp"] = np.where(s.core.isin(cores5), "5-unit", "4-unit")
    dd = M["dd"].rename_axis(["fwd", "chip"])
    res["tables"] = {}
    for r in ("unpack", "math", "pack", "reader", "writer"):
        for grp in ("all", "5-unit", "4-unit"):
            if grp != "all" and r != "unpack":
                continue
            x = s[(s.role == r) & ((s.grp == grp) | (grp == "all"))]
            if not len(x):
                continue
            g = x.groupby(["fwd", "chip", "rid"])[[f"m{k}" for k in range(12)]].mean().groupby(level=[0, 1]).sum()
            rows, tot = [], 0.0
            for k in range(12):
                if SL[r][k] == "-" and float(g[f"m{k}"].abs().sum()) == 0:
                    continue
                t = tab(g[f"m{k}"])
                tot += t[0]
                rows.append((SL[r][k], t))
            out = tab(dd - g.sum(axis=1))
            rows.append(("op time outside this kernel's marks", out))
            P()
            P(f"{r} thread, {grp} cores ({x.groupby('chip').core.nunique().max()} a chip), ms a forward: mean of chips, "
              f"fastest, slowest, share of the op")
            for nm, t in rows:
                P(f"  {nm:50s} {t[0]:8.1f} {t[1]:8.1f} {t[2]:8.1f}  {100 * t[0] / M['A'][0]:5.1f} %")
            P(f"  {'sum':50s} {tot + out[0]:8.1f}   (marks {tot:.1f}; the op {M['A'][0]:.1f})")
            res["tables"][f"{r}/{grp}"] = {nm: t for nm, t in rows}
    # the split over the big calls only, per call (unpack thread, by group): the per-K-chunk view
    xb = s[(s.role == "unpack")]
    big = xb.groupby("rid").ns.mean() / 1e6
    bigids = set(big[big > 5].index)
    res["big"] = {}
    for grp in ("5-unit", "4-unit"):
        x = xb[xb.rid.isin(bigids) & (xb.grp == grp)]
        g = x.groupby(["fwd", "chip", "rid"])[[f"m{k}" for k in range(12)]].mean().groupby(level=[0, 1]).sum()
        res["big"][grp] = {COMPUTE[k]: tab(g[f"m{k}"])[0] for k in range(12)}
    P()
    P(f"calls over 5 ms only ({len(bigids) // len(M['used'])} a forward), unpack thread, ms a forward, 5-unit | 4-unit "
      f"cores: " + "; ".join(f"{COMPUTE[k].split(' (')[0]} {res['big']['5-unit'][COMPUTE[k]]:.1f} | "
                             f"{res['big']['4-unit'][COMPUTE[k]]:.1f}" for k in range(12)))
    # ---- kernel zones: the kernel's own time and where the rest of the op's span sits, by group, per arm
    P()
    P("kernel zone of the SDPA cores, unpack thread, ms a forward (mean of chips): kernel time a core; the core starts "
      "after the op starts; the core ends before the op ends (idle); by group")
    res["kernel"] = {}
    for a in ("ph2m", "ph2u", "ph2p"):
        k = kz_frame(R[a], T[a], cores5, sdpa)
        ku = k[k.role == "unpack"]
        row = {}
        for grp in ("all", "5-unit", "4-unit"):
            x = ku if grp == "all" else ku[ku.grp == grp]
            c = x.groupby(["fwd", "chip", "rid"])[["dm", "sg", "eg"]].mean().groupby(level=[0, 1]).sum()
            row[grp] = {"kernel": tab(c.dm), "start_gap": tab(c.sg), "idle_end": tab(c.eg),
                        "cores": int(x.groupby("chip").core.nunique().max())}
        res["kernel"][a] = row
        P(f"  {a} (op {T[a]['A'][0]:.1f}): " + "; ".join(
            f"{g} ({v['cores']} cores) kernel {v['kernel'][0]:.1f}, starts late {v['start_gap'][0]:.1f}, idle at the "
            f"end {v['idle_end'][0]:.1f}" for g, v in row.items()))
        # the longest core against the op: what the busiest core leaves of the op's span
        c = ku.groupby(["fwd", "chip", "rid"]).agg(eg0=("eg", "min"), sg0=("sg", "min")).groupby(level=[0, 1]).sum()
        res["kernel"][a]["busiest"] = {"idle_end": tab(c.eg0), "start_gap": tab(c.sg0)}
        P(f"    the last core's end before the op's end {tab(c.eg0)[0]:.1f}; the first core's start after the op's "
          f"start {tab(c.sg0)[0]:.1f}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["extract", "tables"])
    ap.add_argument("folder")
    ap.add_argument("job")
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.mode == "extract":
        os.makedirs(RED, exist_ok=True)
        for arm in a.arms:
            dst = os.path.join(RED, f"{arm}.pkl")
            if os.path.exists(dst):
                print(f"{arm}: {dst} exists, skipped", flush=True)
                continue
            J = json.load(open(os.path.join(a.folder, arm, f"prof.{a.job}.json")))
            b, _, _ = fwd_bounds(J)
            ids = [i for i in attn_ids(J) if b[0] <= i < b[-1]]
            R = extract(os.path.join(a.folder, arm, f"zones.{a.job}.csv"), ids)
            with open(dst + ".tmp", "wb") as fh:
                pickle.dump(R, fh)
            os.replace(dst + ".tmp", dst)
            print(f"{arm}: rows {R['nrows']:,}, slot rows {len(R['slots']):,}, kernel zones {len(R['kz']):,}", flush=True)
        print("EXTRACT DONE", flush=True)
        return
    lines = []

    def P(x=""):
        print(x, flush=True)
        lines.append(x)

    res = tables(a.folder, a.job, P)
    out = a.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), f"reduce1685.{a.job}")
    open(out + ".txt", "w").write("\n".join(lines) + "\n")
    json.dump(res, open(out + ".json", "w"), indent=1, default=lambda x: x if not hasattr(x, "tolist") else x.tolist())


if __name__ == "__main__":
    main()
