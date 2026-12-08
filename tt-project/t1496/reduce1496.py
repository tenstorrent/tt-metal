#!/usr/bin/env python3
"""Task 1496 / 1501: phase split of the dense ring joint SDPA op of a Flash forward.

Inputs in one block folder (out/ph<N>): zones.<job>.csv (streaming profiler zone CSV with the T1496A..D rows of
t1496_prof.hpp), ops.<job>.csv (ops CSV of the same job), prof.<job>.json (the hook's marks: op id at each step end).

  reduce1496.py <folder> <job> [--base-ms 1476.4] [--unprofiled-ms 2225] [--first] [--out FILE]
  reduce1496.py --selftest

Method (the forward ranges and the "complete forward" rule are task 1491's, tt-project/t1491/split1491.py):
- an attention call = a run host id (op id) that has T1496 rows; forward k = the ids in [id at end of step k-1, id at
  end of step k); a forward is used when every (id, chip, RISC) has its rows from as many cores as the fullest one,
  and it is not forward 1 (unless --first);
- a T1496 row packs three slot sums in units of 64 cycles; a slot is turned into time as its share of the op's cycle
  span on that chip (ops CSV: end cycle - start cycle) times the op's duration there in ns (the cycle rate of a chip
  is not constant, task 1491), as the mean over the cores that ran the kernel;
- a row of a table = median over the used forwards of the sum over the forward's calls, then mean, fastest and slowest
  over the chips.
"""
import argparse
import json
import os
import re
import sys
import tempfile

import numpy as np
import pandas as pd

WANT = {"DEVICE ID": "dev", "GLOBAL CALL COUNT": "g", "EXECUTION": "e", "CORE COUNT": "cores",
        "DEVICE KERNEL START CYCLE": "c0", "DEVICE KERNEL END CYCLE": "c1", "DEVICE KERNEL DURATION [ns]": "ns"}
SLOTS = {
    "compute": ["other (loop control, pops, last lap)", "wait K", "wait Q", "wait V", "Q.K matmul",
                "softmax (sub-max, exp, row-sum)", "max reduce", "mask", "V matmul + accumulate", "rescale",
                "reciprocal + normalize", "out reserve, signal, end drains"],
    "reader": ["other", "ring wait (K/V from the neighbour chip)", "reserve K (compute is behind)",
               "reserve V (compute is behind)", "chain receive", "DRAM read K", "DRAM read V", "chain forward",
               "Q read", "set-up", "-", "-"],
    "writer": ["other", "ring wait", "wait on compute", "DRAM write", "barriers", "restore, prefetch", "set-up",
               "-", "-", "-", "-", "-"],
}
SAT = 0x1FFFFF


def role(risc):
    r = str(risc).upper().replace("_", "").replace(" ", "")
    m = re.search(r"TRISC(\d)", r)
    if m:
        return ("unpack", "math", "pack")[int(m.group(1))]
    return "reader" if "NCRISC" in r else "writer" if "BRISC" in r else r


def load_ops(path):
    hdr = [h.strip() for h in open(path).readline().rstrip("\n").split(",")]
    if "GLOBAL CALL COUNT" not in hdr:
        sys.exit(f"no header in {path}")
    idx = sorted(hdr.index(k) for k in WANT)
    df = pd.read_csv(path, header=0, usecols=idx)
    df.columns = [WANT[hdr[i]] for i in idx]
    return df


def num(col):
    return pd.to_numeric(col, errors="coerce").fillna(-1).to_numpy(dtype=np.int64)


def core(d):
    return num(d.chip) * 10000 + num(d.x) * 100 + num(d.y)


def load_zones(path, chunk=4_000_000):
    """-> slots: rows (chip, rid, risc) with s0..s11 [cycles, sum over cores], n [cores], nr [rows], sat;
    kz: the *-KERNEL zone of each (core, rid, risc); marked: the (core, risc) that have T1496 rows."""
    head = open(path).readline()
    sl, kz, mc, names = [], [], [], {}
    cols = {0: "chip", 1: "x", 2: "y", 3: "risc", 5: "t", 6: "v", 7: "rid", 10: "name", 11: "type"}
    for c in pd.read_csv(path, skiprows=2, header=None, usecols=list(cols), skipinitialspace=True, chunksize=chunk,
                         dtype={3: str, 10: str, 11: str}, na_filter=False):
        c.columns = [cols[i] for i in sorted(cols)]
        c["name"] = c.name.str.strip()
        c["type"] = c.type.str.strip()
        c["risc"] = c.risc.str.strip()
        for k, n in c.groupby(["type", "name"]).size().items():
            names[k] = names.get(k, 0) + int(n)
        # Row A comes out named <RISC>-KERNEL: its descriptor id collides with the kernel zone's in the name
        # table (blx04 job 087: "5 id collisions"); the values are right (the 12 slots sum to the kernel zone).
        d = c[(c.type == "TS_DATA") & (c.name.str.startswith("T1496") | c.name.str.endswith("-KERNEL"))]
        if len(d):
            g = d.name.str[-1].map({"L": 0, "A": 0, "B": 1, "C": 2, "D": 3}).to_numpy()
            v = num(d.v).astype(np.uint64)
            o = pd.DataFrame({"chip": num(d.chip), "rid": num(d.rid), "risc": d.risc.to_numpy()})
            f = [((v >> np.uint64(21 * i)) & np.uint64(SAT)).astype(np.int64) for i in range(3)]
            o["sat"] = sum((x == SAT).astype(np.int64) for x in f)
            o["n"] = (g == 0).astype(np.int64)
            o["nr"] = 1
            for s in range(12):
                o[f"s{s}"] = np.where(g == s // 3, f[s % 3], 0) * 64
            sl.append(o.groupby(["chip", "rid", "risc"]).sum())
            mc.append(pd.DataFrame({"core": core(d), "risc": d.risc.to_numpy()}).drop_duplicates())
        z = c[c.type.isin(["ZONE_START", "ZONE_END"]) & c.name.str.endswith("-KERNEL")]
        if len(z):
            end = (z.type == "ZONE_END").to_numpy()
            t = num(z.t)
            o = pd.DataFrame({"core": core(z), "rid": num(z.rid), "risc": z.risc.to_numpy(),
                              "n0": (~end).astype(np.int64), "n1": end.astype(np.int64),
                              "t0": np.where(end, 0, t), "t1": np.where(end, t, 0)})
            kz.append(o.groupby(["core", "rid", "risc"]).sum())
    slots = pd.concat(sl).groupby(level=[0, 1, 2]).sum() if sl else pd.DataFrame()
    kzs = pd.concat(kz).groupby(level=[0, 1, 2]).sum() if kz else pd.DataFrame()
    marked = pd.concat(mc).drop_duplicates() if mc else pd.DataFrame(columns=["core", "risc"])
    return head.strip(), slots, kzs, names, marked


def reduce(folder, job, base_ms, unprof_ms, first, P):
    zp, op, pp = (os.path.join(folder, f"{n}.{job}.{x}") for n, x in (("zones", "csv"), ("ops", "csv"), ("prof", "json")))
    J = json.load(open(pp))
    ops = load_ops(op)
    head, slots, kz, names, marked = load_zones(zp)
    P(f"zone csv: {head}; rows by type and name: "
      + ", ".join(f"{k[0]} {k[1] or '-'} {n}" for k, n in sorted(names.items(), key=lambda x: -x[1])[:14]))
    if not len(slots):
        P("no T1496 row in the zone CSV")
        return None
    slots = slots.reset_index()
    slots["role"] = slots.risc.map(role)
    P(f"T1496 rows: RISC names {sorted(slots.risc.unique())}; attention ids {slots.rid.nunique()}, chips "
      f"{slots.chip.nunique()}; saturated fields {int(slots.sat.sum())}; cores a kernel run by role "
      + ", ".join(f"{r} {int(x.n.min())}..{int(x.n.max())}" for r, x in slots.groupby("role")))
    st = sorted((m["step"], m["opid"], m["pt"]) for m in J["marks"] if m.get("kind") == "DenoiseStep")
    ids = np.sort(slots.rid.unique())
    if not st:
        P("no DenoiseStep mark: every attention id is taken as forward 1")
        st = [(1, int(ids.max()) + 1, 0.0)]
    n = st[1][1] - st[0][1] if len(st) > 1 else None
    lo1 = st[0][1] - n if n else int(ids[ids < st[0][1]].min())
    fw = {st[0][0]: (lo1, st[0][1], None)}
    for i in range(1, len(st)):
        fw[st[i][0]] = (st[i - 1][1], st[i][1], (st[i][2] - st[i - 1][2]) * 1e3)
    P(f"DenoiseStep marks at op ids {[s[1] for s in st]}; ids a forward {n}; attention calls a forward "
      + str({k: int(((ids >= a) & (ids < b)).sum()) for k, (a, b, _) in fw.items()}))
    # the op's span and duration on each chip
    o = ops[ops.g.isin(ids)].groupby(["dev", "g"]).agg(c0=("c0", "min"), c1=("c1", "max"), ns=("ns", "sum"),
                                                       rows=("ns", "size")).reset_index()
    P(f"ops csv: {len(o)} (chip, id) rows for the attention ids, more than one execution in {int((o.rows > 1).sum())}")
    s = slots.merge(o, left_on=["chip", "rid"], right_on=["dev", "g"], how="left")
    miss = int(s.ns.isna().sum())
    if miss:
        P(f"  {miss} of {len(s)} (chip, id, RISC) rows have no ops csv row: left out")
        s = s[s.ns.notna()]
    span = (s.c1 - s.c0).astype(float)
    for k in range(12):
        s[f"m{k}"] = s[f"s{k}"] / s.n / span * s.ns / 1e6  # ms, mean over the cores of that kernel
    s["fwd"] = 0
    for k, (a, b, _) in fw.items():
        s.loc[(s.rid >= a) & (s.rid < b), "fwd"] = k
    s = s[s.fwd > 0]
    full = s.groupby("role").n.max()
    per = s.groupby("fwd").apply(lambda x: (len(x), int(((x.n == x.role.map(full)) & (x.nr == 4 * x.n)).sum()),
                                            int(x.sat.sum())))
    most = max(v[0] for v in per)
    used = [k for k, v in per.items() if v[0] == most and v[1] == v[0] and v[2] == 0 and (first or k > 1)]
    P("forwards (rows, rows with every core, saturated fields): " + ", ".join(f"{k}: {v}" for k, v in per.items())
      + f"; used {used}")
    if not used:
        P("no complete forward: nothing to split")
        return None
    s = s[s.fwd.isin(used)]

    def tab(x):  # (fwd, chip) sums -> median over forwards -> mean, min, max over chips
        y = x.groupby(level=1).median()
        return float(y.mean()), float(y.min()), float(y.max())

    dd = s.drop_duplicates(["chip", "rid"]).groupby(["fwd", "chip"]).ns.sum() / 1e6
    A = tab(dd)
    res = {"job": str(job), "used": used, "attention_ms": A, "base_ms": base_ms, "tables": {}}
    chipd = lambda x: {int(c): round(float(v), 2) for c, v in x.groupby(level=1).median().items()}  # per chip, median over forwards
    s["cyc"] = (s.c1 - s.c0).astype(float)
    res["chips"] = {"op ms": chipd(dd), "op Mcycles": chipd(s.drop_duplicates(["chip", "rid"]).groupby(["fwd", "chip"]).cyc.sum() / 1e6)}
    marks = {}
    P()
    P(f"attention op, this job: {A[0]:.1f} ms a forward (fastest chip {A[1]:.1f}, slowest {A[2]:.1f}); task 1491's "
      f"job with the stock kernels: {base_ms:.1f}; the patch's own overhead = the difference: {A[0] - base_ms:+.1f} ms "
      f"({(A[0] / base_ms - 1) * 100:+.1f} %)")
    wall = [fw[k][2] for k in used if fw[k][2]]
    if wall:
        P(f"profiled forward (hook clock): {np.median(wall):.1f} ms; unprofiled forward {unprof_ms:.1f} ms")
        res["forward_ms"] = float(np.median(wall))
    for r in ("unpack", "math", "pack", "reader", "writer"):
        x = s[s.role == r]
        if not len(x):
            continue
        kind = r if r in ("reader", "writer") else "compute"
        P()
        P(f"{r} RISC ({', '.join(sorted(x.risc.unique()))}), ms a forward: mean of chips, fastest, slowest, share of the op")
        g = x.groupby(["fwd", "chip"])[[f"m{k}" for k in range(12)]].sum()
        rows, tot = [], 0.0
        for k in range(12):
            if SLOTS[kind][k] == "-" and float(g[f"m{k}"].abs().sum()) == 0:
                continue
            t = tab(g[f"m{k}"])
            tot += t[0]
            rows.append((SLOTS[kind][k], t))
        rows.append(("op time outside this kernel's marks", tab(dd - g.sum(axis=1))))
        for nm, t in rows:
            P(f"  {nm:38s} {t[0]:8.1f} {t[1]:8.1f} {t[2]:8.1f}  {100 * t[0] / A[0]:5.1f} %")
        P(f"  {'sum':38s} {tot + rows[-1][1][0]:8.1f}   (marks {tot:.1f}; the op {A[0]:.1f})")
        res["tables"][r] = {nm: t for nm, t in rows}
        res["chips"][r] = {SLOTS[kind][k]: chipd(g[f"m{k}"]) for k in range(12) if float(g[f"m{k}"].abs().sum())}
        marks[r] = tot
    if len(kz):
        k2 = kz.reset_index()
        k2 = k2[k2.rid.isin(s.rid.unique())]
        bad = int(((k2.n0 != 1) | (k2.n1 != 1)).sum())
        k2 = k2[(k2.n0 == 1) & (k2.n1 == 1)].copy()
        k2["chip"] = k2.core // 10000
        k2["sd"] = pd.MultiIndex.from_frame(k2[["core", "risc"]]).isin(pd.MultiIndex.from_frame(marked[["core", "risc"]]))
        k2["role"] = k2.risc.map(role)
        k2["d"] = k2.t1 - k2.t0
        zs = k2.groupby(["chip", "rid"]).agg(a=("t0", "min"), b=("t1", "max")).reset_index()
        zs = zs.merge(o, left_on=["chip", "rid"], right_on=["dev", "g"])
        q = ((zs.b - zs.a) / (zs.c1 - zs.c0)).to_numpy()
        rate = ((o.c1 - o.c0) / o.ns).to_numpy()
        P()
        P(f"check: kernel zones of the used forwards {len(k2)} (left out, start or end missing: {bad}); the op's span on "
          f"a chip from its zones (first kernel start to last kernel end) / the ops csv span: median "
          f"{np.median(q):.4f}, {q.min():.4f}..{q.max():.4f}; cycles a ns in the ops csv: median {np.median(rate):.4f}, "
          f"{rate.min():.4f}..{rate.max():.4f}")
        kc = k2.groupby(["chip", "rid", "role", "sd"]).agg(d=("d", "sum"), n=("d", "size")).reset_index()
        kc = kc.merge(o, left_on=["chip", "rid"], right_on=["dev", "g"])
        kc["ms"] = kc.d / kc.n / (kc.c1 - kc.c0) * kc.ns / 1e6
        kc["fwd"] = 0
        for k in used:
            kc.loc[(kc.rid >= fw[k][0]) & (kc.rid < fw[k][1]), "fwd"] = k
        kc = kc[kc.fwd > 0]
        res["kernel_ms"] = {}
        for sd, title in ((True, "cores with marks (the SDPA kernels)"), (False, "cores without marks (all-gather: the K/V ring transfer)")):
            kt = {r: (tab(x.groupby(["fwd", "chip"]).ms.sum()), int(x.n.max())) for r, x in kc[kc.sd == sd].groupby("role")}
            res["kernel_ms"][title] = kt
            P(f"kernel time a core, {title}, ms a forward (mean, fastest, slowest chip; cores a chip"
              + ("; the sum of its marks" if sd else "") + "): "
              + "; ".join(f"{r} {t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}; {n}" + (f"; {marks.get(r, 0):.1f}" if sd else "")
                          for r, (t, n) in kt.items()))
        # where a marked core's op time outside its kernel zone sits: before the kernel starts or after it ends
        k3 = k2[k2.sd].merge(o, left_on=["chip", "rid"], right_on=["dev", "g"])
        f3 = k3.ns / (k3.c1 - k3.c0) / 1e6
        k3["sg"], k3["eg"], k3["dm"] = (k3.t0 - k3.c0) * f3, (k3.c1 - k3.t1) * f3, k3.d * f3
        k3["fwd"] = 0
        for k in used:
            k3.loc[(k3.rid >= fw[k][0]) & (k3.rid < fw[k][1]), "fwd"] = k
        k3 = k3[k3.fwd > 0]
        res["outside_split"] = {}
        P()
        P("op time outside the kernel zone on a core with marks, ms a forward (mean, fastest, slowest chip): the first "
          "core's start after the op's start; the later cores' start after the first (mean core); the cores' end before "
          "the last core's (mean core); the last core's end before the op's end; then the longest core's kernel time "
          "over the mean core's, and a core's kernel time / the chip's longest (lowest, 10 %, median, 90 % of the cores)")
        for r, x in k3.groupby("role"):
            c = x.groupby(["fwd", "chip", "rid"]).agg(sg=("sg", "mean"), sg0=("sg", "min"), eg=("eg", "mean"),
                                                      eg0=("eg", "min"), dx=("dm", "max"), dn=("dm", "mean"))
            y = c.groupby(level=[0, 1]).sum()
            pc = x.groupby(["fwd", "chip", "core"]).dm.sum()
            q = (pc / pc.groupby(level=[0, 1]).transform("max")).quantile([0, 0.1, 0.5, 0.9]).tolist()
            row = {"first core starts late": tab(y.sg0), "later cores start after the first": tab(y.sg - y.sg0),
                   "cores end before the last": tab(y.eg - y.eg0), "last core ends before the op": tab(y.eg0),
                   "longest core over the mean core": tab(y.dx - y.dn), "core / longest core": q}
            res["outside_split"][r] = row
            if r == "unpack":  # per core of three chips: [kernel ms a call, ms a call it ends before the op ends]
                pcm = x.groupby(["chip", "core"]).agg(dm=("dm", "mean"), eg=("eg", "mean"))
                res["cores"] = {int(ch): {int(c % 10000): [round(float(v.dm), 3), round(float(v.eg), 3)]
                                          for (_, c), v in g.iterrows()}
                                for ch, g in pcm.groupby(level=0) if ch in (0, 3, 15)}
            P(f"  {r:7s} " + "; ".join(f"{t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}" for t in list(row.values())[:5])
              + "; " + ", ".join(f"{v:.3f}" for v in q))
    u = res["tables"].get("unpack") or res["tables"].get("math") or {}
    if u:
        mm = sum(v[0] for k, v in u.items() if k.startswith(("Q.K", "softmax", "V matmul")))
        P()
        P(f"unpack thread view: the two matmuls and the softmax {mm:.1f} ms = {100 * mm / A[0]:.1f} % of the op; "
          f"every other phase {A[0] - mm:.1f} ms = {100 * (1 - mm / A[0]):.1f} %")
        res["matmuls_softmax_ms"], res["rest_ms"] = mm, A[0] - mm
    return res


def selftest():
    d = tempfile.mkdtemp(prefix="t1496st")
    rs = np.random.RandomState(0)
    ids, zr, orow = {1: [5, 8], 2: [15, 18]}, [], []
    for f, gs in ids.items():
        for g in gs:
            for chip in (0, 1):
                c0, span, ns = 1000 * g, 640_000, 500_000.0
                orow.append((chip, g, 0, 2, c0, c0 + span, ns))
                for core in (1, 2):
                    for risc, nsl in (("TRISC_0", 12), ("TRISC_1", 12), ("NCRISC", 10), ("BRISC", 7)):
                        sl = [0] * 12
                        for k in range(nsl):
                            sl[k] = 100 * (k + 1) + chip  # units of 64 cycles
                        zr.append((chip, core, 1, risc, 1, c0, 0, g, f"{risc}-KERNEL", "ZONE_START"))
                        for q in range(4):
                            v = sl[3 * q] | sl[3 * q + 1] << 21 | sl[3 * q + 2] << 42
                            zr.append((chip, core, 1, risc, 2, c0 + 5, v, g, "T1496" + "ABCD"[q], "TS_DATA"))
                        zr.append((chip, core, 1, risc, 1, c0 + span, 0, g, f"{risc}-KERNEL", "ZONE_END"))
                zr.append((chip, 3, 1, "NCRISC", 1, c0 + 10, 0, g, "NCRISC-KERNEL", "ZONE_START"))
                zr.append((chip, 3, 1, "NCRISC", 1, c0 + span // 4, 0, g, "NCRISC-KERNEL", "ZONE_END"))
    rs.shuffle(zr)
    with open(f"{d}/zones.1.csv", "w") as f:
        f.write("ARCH: blackhole, CHIP_FREQ[MHz]: 1350, Max Compute Cores: 0\nhdr\n")
        for r in zr:
            f.write("%u, %u, %u, %s, %u, %u, %u, %u, , , %s, %s, 0, streaming, , 1, 1\n" % r)
    pd.DataFrame(orow, columns=list(WANT)).to_csv(f"{d}/ops.1.csv", index=False)
    json.dump({"marks": [{"kind": "DenoiseStep", "step": 1, "opid": 10, "pt": 1.0},
                         {"kind": "DenoiseStep", "step": 2, "opid": 20, "pt": 1.5}]}, open(f"{d}/prof.1.json", "w"))
    out = []
    res = reduce(d, 1, 1.0, 2.0, False, lambda s="": out.append(s))
    print("\n".join(out))
    # forward 2, two calls of 0.5 ms; slot k of chip c = (100 (k + 1) + c) * 64 cycles of 640,000 = that share of 0.5 ms
    want = 2 * 0.5 * (500 + 0.5) * 64 / 640_000
    got = res["tables"]["unpack"]["Q.K matmul"][0]
    ok = abs(got - want) < 1e-9 and res["used"] == [2] and abs(res["attention_ms"][0] - 1.0) < 1e-9
    print("selftest", "ok" if ok else f"FAILED: Q.K {got} against {want}, used {res['used']}")
    return 0 if ok else 1


def main():
    if "--selftest" in sys.argv:
        return selftest()
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("job")
    ap.add_argument("--base-ms", type=float, default=1476.4)
    ap.add_argument("--unprofiled-ms", type=float, default=2225.0)
    ap.add_argument("--first", action="store_true", help="also use forward 1 (the warm-up job has no other)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    lines = []
    res = reduce(a.folder, a.job, a.base_ms, a.unprofiled_ms, a.first, lambda s="": lines.append(s))
    print("\n".join(lines))
    out = a.out or os.path.join(a.folder, f"reduce.{a.job}")
    open(out + ".txt", "w").write("\n".join(lines) + "\n")
    if res:
        json.dump(res, open(out + ".json", "w"), indent=1)
    return 0 if res else 3


if __name__ == "__main__":
    sys.exit(main())
