# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.2 analysis of tests/perf/test_hw2_stall.py's raw records (host only).

    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/hw2_tables.py /scratch/$USER/hw2/hw2c.json.gz [--syms]

Per cell and variant: walls, stall runs (per-chunk wall > the cell-variant's q25 + 5 ms), runs with slow layer calls
(a layer call other than L1 longer than that layer's median over the cell + 3 ms), engram lookup / upload times, the
device's layer-1 -> layer-2 interval (layer-level stamps). Pooled: the paired difference of every variant vs off.
With --syms (sampled variants): the main thread's clock (APERF / MPERF between consecutive samples on one CPU) in slow
vs normal calls, the low-clock episodes and what the thread did just before them, what it executed (ms a call, per
layer) in slow vs normal calls, and the slow-call excess split by what the engram path was doing.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

NOMINAL_GHZ = 3.245  # (MPERF's rate: the EPYC 9354P's P0, measured: tests/perf/hw2_sampler.c rdpru)
ENG = {"lookup": ("fill_job", "glued_job"), "h2d": ("h2d",), "chain": ("chain_wait",)}


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else float("nan")


def med(xs):
    return q(xs, 0.5)


def layer_calls(run):
    return [(int(h[0][1:]), h[1], h[2]) for h in run["host"] if re.fullmatch(r"L\d+", h[0])]


def overlap(a0, a1, ivs):
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for b0, b1 in ivs)


# what a sample's thread was doing: ordered rules over the leaf and its next frames
LEAF = [
    ("wait: python lock (sem_wait)", lambda n: "futex_abstimed" in n[0] and any("sem_" in x for x in n[1:3])),
    ("wait: condvar", lambda n: "futex_abstimed" in n[0] and any("pthread_cond" in x for x in n[1:3])),
    ("wait: futex other", lambda n: "futex" in n[0] or n[0].endswith(":syscall") or "syscall@@" in n[0]),
    ("wait: mutex", lambda n: "lll_lock_wait" in n[0]),
    ("PCIe reg write (write32_to_device)", lambda n: "write32_to_device" in n[0]),
    ("memcpy_to_device", lambda n: "memcpy_to_device" in n[0]),
    ("libc memmove / memcpy", lambda n: "memmove" in n[0] or "memcpy" in n[0]),
    ("malloc / free", lambda n: any(k in n[0] for k in ("malloc", "free", "_int_", "morecore", "PyObject_Malloc"))),
    ("python interpreter", lambda n: n[0].startswith("python3.10:")),
    ("clock_gettime / vdso", lambda n: "vdso" in n[0] or "clock_gettime" in n[0]),
    (
        "tt_metal / ttnn C++",
        lambda n: n[0].split(":")[0] in ("libtt_metal.so", "_ttnncpp.so", "_ttnn.so", "libtt-umd.so.0.9.17"),
    ),
]


def classify(names):
    for lab, f in LEAF:
        if f(names):
            return lab
    return "other: " + names[0][:60]


def load(out):
    rep = json.load(gzip.open(out, "rt"))
    cells = []
    for key, v in rep.items():
        if key == "meta":
            continue
        d = json.load(gzip.open(v["file"], "rt"))
        p = v["file"].replace(".json.gz", ".npz")
        npz = np.load(p) if os.path.exists(p) else None
        per = defaultdict(list)
        for r in d["runs"]:
            for i, a, b in layer_calls(r):
                per[i].append(b - a)
        cells.append((key, d, npz, {i: med(x) for i, x in per.items()}))
    return rep["meta"], cells


def dev_l1(run, ghz):
    """The device's L1 -> L2 stamp interval of every chunk of a layer-level run (slowest chip), ms."""
    if run["level"] != "layer" or not run["clk"]:
        return []
    names = [n for n, _ in run["stamps"]]
    clk = np.array(run["clk"], dtype=np.float64)
    out = []
    for k, n in enumerate(names):
        if n == "L1" and k + 1 < len(names) and names[k + 1] == "L2":
            out.append(float((clk[:, k + 1] - clk[:, k]).max()) / (ghz * 1e6))
    return out


def summary(meta, cells):
    pooled = defaultdict(lambda: defaultdict(list))
    paired = defaultdict(list)
    for key, d, _, lmed in cells:
        runs = d["runs"]
        print(f"\n== {key} (builds {d['builds']}, {len(runs)} runs)")
        variants = [v for v in meta["variants"] if any(r["variant"] == v for r in runs)]
        byround = defaultdict(dict)
        for r in runs:
            byround[r["round"]][r["variant"]] = r["per_chunk"]
        for var in variants:
            rs = [r for r in runs if r["variant"] == var]
            pcs = [r["per_chunk"] for r in rs]
            q25 = q(pcs, 0.25)
            stall = [x > q25 + 5 for x in pcs]
            slowrun = []
            for r in rs:
                slowrun.append(any((b - a) > lmed[i] + 3 for i, a, b in layer_calls(r) if i != 1))
            look = [e[3] - e[2] for r in rs for e in r.get("eng", []) if e[0] in ENG["lookup"]]
            h2d = [e[3] - e[2] for r in rs for e in r.get("eng", []) if e[0] == "h2d"]
            l1 = [x for r in rs for x in dev_l1(r, meta["ghz"])]
            pr = [byround[k][var] - byround[k]["off"] for k in byround if var in byround[k] and "off" in byround[k]]
            pooled[var]["stall"] += stall
            pooled[var]["slowrun"] += slowrun
            pooled[var]["lookup"] += look
            pooled[var]["h2d"] += h2d
            pooled[var]["l1"] += l1
            if var != "off":
                paired[var].append((key, med(pr), np.mean(pr), sum(x < 0 for x in pr), len(pr)))
            print(
                f"  {var:7s} median {med(pcs):7.2f} mean {np.mean(pcs):7.2f} q25 {q25:7.2f} q90 {q(pcs, 0.9):7.2f}"
                f" stall {sum(stall):2d}/{len(rs)} slow-call runs {sum(slowrun):2d}/{len(rs)} | lookup q50 {med(look):.2f}"
                f" q99 {q(look, 0.99):.2f} | h2d q50 {med(h2d):.2f} | device L1->L2 q50 {med(l1):.2f} ms"
            )
    print("\n== pooled over the cells")
    for var, d in pooled.items():
        print(
            f"  {var:7s} stall {100 * np.mean(d['stall']):5.1f} %  slow-call runs {100 * np.mean(d['slowrun']):5.1f} %"
            f"  lookup q50 {med(d['lookup']):.2f} q90 {q(d['lookup'], 0.9):.2f} q99 {q(d['lookup'], 0.99):.2f}"
            f"  h2d q50 {med(d['h2d']):.2f}  device L1->L2 q50 {med(d['l1']):.2f}"
        )
    print("\n== paired per round vs off (ms a chunk; resumed = a round of 2 chunks): median / mean, rounds faster")
    for var, rows in paired.items():
        print(f"  {var}: " + "; ".join(f"{k} {m:+.2f} / {a:+.2f} ({n}/{t})" for k, m, a, n, t in rows))


def main_samples(meta, cells, sym):
    """Per sampled run: the main thread's samples with (time ms, cpu, GHz since its previous sample on that CPU or
    nan, class, names)."""
    main = meta["main_tid"]
    for key, d, npz, lmed in cells:
        if npz is None:
            continue
        for k, r in enumerate(d["runs"]):
            if f"{k}_s" not in npz.files:
                continue
            s = npz[f"{k}_s"]
            s = s[s["tid"] == main]
            ts = (s["t"] - r["t0_ns"]) / 1e6
            ghz = np.full(len(s), np.nan)
            if "aperf" in s.dtype.names:
                for j in range(1, len(s)):
                    dm = float(s["mperf"][j]) - float(s["mperf"][j - 1])
                    if s["cpu"][j] == s["cpu"][j - 1] and dm > 0:
                        ghz[j] = (float(s["aperf"][j]) - float(s["aperf"][j - 1])) / dm * NOMINAL_GHZ
            names = [[sym.name(int(p)) for p in s["pc"][j][: s["n"][j]]] for j in range(len(s))]
            yield key, r, lmed, ts, s["cpu"] if "cpu" in s.dtype.names else None, ghz, names


def deep(meta, cells, sym):
    busy_names = ("h2d", "glued_job", "fill_job", "chain_wait")
    F = defaultdict(lambda: defaultdict(list))
    eps = defaultdict(list)
    before = defaultdict(Counter)
    per_layer = defaultdict(lambda: defaultdict(lambda: [Counter(), 0, 0.0]))
    attr = defaultdict(Counter)
    for key, r, lmed, ts, cpu, ghz, names in main_samples(meta, cells, sym):
        var = r["variant"]
        busy = [(e[2], e[3]) for e in r["eng"] if e[0] in busy_names]
        h2d = [(e[2], e[3]) for e in r["eng"] if e[0] == "h2d"]
        jobend = [e[3] for e in r["eng"] if e[0] in ("fill_tp_glued", "fill_tp", "fill_tp_lanes")]
        wins = [(a, b, i, (b - a) > lmed[i] + 3) for i, a, b in layer_calls(r) if i != 1]
        cls = [classify(n) for n in names]
        for a, b, i, slow in wins:
            sel = (ts >= a) & (ts < b)
            g = ghz[sel]
            F[var]["slow" if slow else "normal"] += list(g[~np.isnan(g)])
            if i >= 2 and overlap(a, b, busy) == 0:
                d = per_layer[(var, i)]["slow" if slow else "normal"]
                d[1] += 1
                d[2] += b - a
                for j in np.nonzero(sel)[0]:
                    d[0][cls[j] if not cls[j].startswith("other") else "C++ / other"] += 0.25
            if slow:
                x = (b - a) - lmed[i]
                lowshare = float(np.mean(g[~np.isnan(g)] < 3.0)) if np.any(~np.isnan(g)) else 0.0
                if i == 0 and overlap(a, b, h2d) > 0:
                    c = "L0 during the first engram layer's upload (mesh API mutex)"
                elif i == 14 and any(a < t <= b + 0.5 for t in jobend):
                    c = "L14 waits for a late engram job"
                elif lowshare >= 0.25:
                    c = "main thread's core below 3 GHz for >= 25 % of the call"
                elif overlap(a, b, h2d) > 0:
                    c = "overlaps an upload"
                else:
                    c = "other"
                attr[var][c] += x
        # low-clock episodes: consecutive samples below 3 GHz
        j = 1
        while j < len(ghz):
            if ghz[j] < 3.0:
                a0 = j
                while j < len(ghz) and (ghz[j] < 3.0 or np.isnan(ghz[j])):
                    j += 1
                eps[var].append((ts[j - 1] - ts[a0 - 1], float(np.nanmean(ghz[a0:j]))))
                for p in range(max(0, a0 - 3), a0):
                    before[var][cls[p]] += 1
            j += 1
    print("\n== main thread's clock (APERF / MPERF x nominal between consecutive samples on one CPU), GHz")
    for var, d in F.items():
        for kind in ("normal", "slow"):
            g = np.array(d[kind])
            if len(g):
                print(
                    f"  {var:7s} {kind:6s} calls n={len(g):6d} q10 {np.percentile(g, 10):.2f} q50 {np.median(g):.2f}"
                    f" share < 3 GHz {np.mean(g < 3.0):.3f}"
                )
    print("\n== low-clock episodes of the main thread (consecutive samples < 3 GHz)")
    for var, e in eps.items():
        dd = np.array([x[0] for x in e])
        nruns = sum(
            1
            for key, d, npz, _ in cells
            for k, r in enumerate(d["runs"])
            if r["variant"] == var and npz is not None and f"{k}_s" in npz.files
        )
        print(
            f"  {var:7s} {len(e)} episodes in {nruns} runs, ms q50 {np.median(dd) if len(dd) else 0:.2f} q90 "
            f"{np.percentile(dd, 90) if len(dd) else 0:.1f} max {dd.max() if len(dd) else 0:.0f}, total "
            f"{dd.sum():.0f} ms ({dd.sum() / max(nruns, 1):.1f} ms a run); the 3 samples before: "
            + ", ".join(f"{c} {n}" for c, n in before[var].most_common(4))
        )
    print("\n== what the main thread executed, ms a call, slow / normal calls with no engram activity (layers 2-20)")
    for (var, i), d in sorted(per_layer.items()):
        sl, no = d["slow"], d["normal"]
        if sl[1] < 3 or not no[1]:
            continue
        cats = sorted(set(sl[0]) | set(no[0]), key=lambda c: -(sl[0][c] / sl[1] - no[0][c] / no[1]))
        print(
            f"  {var} L{i}: slow n={sl[1]} {sl[2] / sl[1]:.1f} ms vs normal n={no[1]} {no[2] / no[1]:.1f} ms: "
            + "; ".join(f"{c[:30]} {sl[0][c] / sl[1]:.2f}/{no[0][c] / no[1]:.2f}" for c in cats[:6])
        )
    print("\n== slow-call excess (ms over the layer's median) by cause, sampled runs")
    for var, c in attr.items():
        tot = sum(c.values()) or 1
        print(f"  {var}: " + "; ".join(f"{k} {100 * v / tot:.0f} %" for k, v in c.most_common()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--syms", action="store_true")
    a = ap.parse_args()
    meta, cells = load(a.out)
    print("head", meta.get("head"), "variants", meta["variants"], "workers", len(meta.get("workers", [])))
    summary(meta, cells)
    if a.syms and meta.get("maps"):
        from hw2_sampler import Symbols

        deep(meta, cells, Symbols(open(meta["maps"]).read()))


if __name__ == "__main__":
    main()
