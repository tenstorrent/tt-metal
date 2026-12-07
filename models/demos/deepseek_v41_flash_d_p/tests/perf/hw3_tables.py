# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HW.3 analysis of tests/perf/test_hw3_stall.py's raw records (host only).

    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/hw3_tables.py /scratch/$USER/hw3/hw3a.json.gz

1. Walls per cell and variant (chunk-level runs): median / mean / q25, stall runs (> q25 + 5 ms), runs with a slow
   layer call (> the layer's median + 3 ms, L1 excluded), paired per round vs off.
2. Layer-level runs: every chip's stamps on the host clock (linear through the run's "begin" and "fin" stamps, both on
   an idle device), the device's engram-upload windows per chip (the stamps right before / after each piece), the
   device's L1 -> L2 interval (slowest chip).
3. Every main-thread fetch-queue store (its chip from the store address), classified by what overlapped it on the
   device: its own chip's upload window, only other chips' windows, within 1 ms after a window, none; the stores'
   time per class, and slow stores (>= 100 / 250 us) by class and by layer call.
4. The command bytes the host pushed into each chip's issue queue (issue_queue_push_back) and when the device pulled
   them (the push's host time mapped through the layer stamps' host-enqueue -> device-execute pairs), around the slow
   stores that no upload explains.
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
from hw3_mmio import chip_of, dev_maps  # noqa: E402


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else float("nan")


def med(xs):
    return q(xs, 0.5)


def layer_calls(run):
    return [(int(h[0][1:]), h[1], h[2]) for h in run["host"] if re.fullmatch(r"L\d+", h[0])]


def load(out):
    rep = json.load(gzip.open(out, "rt"))
    meta = rep["meta"]
    cells = []
    for key, v in rep.items():
        if key == "meta":
            continue
        d = json.load(gzip.open(v["file"], "rt"))
        p = v["file"].replace(".json.gz", ".npz")
        npz = np.load(p) if os.path.exists(p) else None
        cells.append((key, d, npz))
    return meta, cells


class Chips:
    """Mesh index <-> /dev/tenstorrent/N <-> root complex, and store addresses -> mesh index."""

    def __init__(self, meta):
        self.maps = dev_maps(open(meta["maps"]).read())
        self.dev_ids = meta["device_ids"]
        self.pcie = {int(k): v for k, v in meta["pcie"].items()}
        self.root = {int(k): v for k, v in meta["root"].items()}
        n2mesh = {self.pcie[d]: i for i, d in enumerate(self.dev_ids)}
        self.n2mesh = n2mesh
        self.mesh_root = [self.root.get(self.pcie[d], "?") for d in self.dev_ids]
        smm = {int(k): v for k, v in meta.get("smm", {}).items()}
        self.this2mesh = {}
        for this, addr in smm.items():
            n = int(chip_of(np.array([addr], dtype=np.uint64), self.maps)[0])
            self.this2mesh[this] = n2mesh.get(n, -1)

    def mesh_of_this(self, thisp):
        """The mesh index of every SystemMemoryManager pointer (-1: unknown)."""
        keys = np.array(sorted(self.this2mesh), dtype=np.uint64)
        vals = np.array([self.this2mesh[int(k)] for k in keys], dtype=np.int64)
        a = np.asarray(thisp, dtype=np.uint64)
        if not len(keys):
            return np.full(len(a), -1)
        k = np.clip(np.searchsorted(keys, a), 0, len(keys) - 1)
        return np.where(keys[k] == a, vals[k], -1)

    def mesh_of_addr(self, addrs):
        n = chip_of(addrs, self.maps)
        lut = np.full(max(list(self.n2mesh) + [0]) + 2, -1, dtype=np.int64)
        for k, v in self.n2mesh.items():
            lut[k] = v
        return np.where(n >= 0, lut[np.clip(n, 0, len(lut) - 1)], -1)


def dev_clock(run):
    """Per chip: f(clk) -> host ms from t0 (linear through 'begin' and 'fin'), and the stamps [(name, host enqueue ms,
    [device ms per chip])]; None if the run has no layer-level stamps."""
    names = [n for n, _ in run["stamps"]]
    if run["level"] == "chunk" or "fin" not in names or "begin" not in names:
        return None
    ib, jf = names.index("begin"), len(names) - 1 - names[::-1].index("fin")
    hb, hf = run["stamps"][ib][1], run["stamps"][jf][1]
    clk = np.array(run["clk"], dtype=np.float64)  # [chip, stamp]
    a, b = clk[:, ib], clk[:, jf]
    scale = (hf - hb) / (b - a)
    dev = hb + (clk - a[:, None]) * scale[:, None]  # [chip, stamp] host ms
    return [(n, run["stamps"][k][1], dev[:, k]) for k, n in enumerate(names)], dev


def upload_windows(stamps):
    """{k: (host ms of the '<' enqueue, [chip] device start, [chip] device end)}."""
    lo, out = {}, {}
    for n, h, d in stamps:
        if n.startswith("u<"):
            lo[int(n[2:])] = (h, d)
        elif n.startswith("u>"):
            k = int(n[2:])
            if k in lo:
                out[k] = (lo[k][0], lo[k][1], d)
    return out


def host_to_device(stamps):
    """(host enqueue ms, [chip] device ms) of the main thread's layer / chunk stamps, enqueue order: a host time's
    device time by interpolation (the queue is FIFO: a command enqueued between two stamps runs between them)."""
    pts = [(h, d) for n, h, d in stamps if re.fullmatch(r"L\d+|c\d+|embed|begin|end", n)]
    hs = np.array([p[0] for p in pts])
    ds = np.stack([p[1] for p in pts], axis=1)  # [chip, k]
    return hs, ds


def walls(meta, cells):
    print("\n== 1. walls (chunk-level runs; ms a chunk, resumed = a round of 2 chunks)")
    pooled = defaultdict(lambda: defaultdict(list))
    for key, d, _ in cells:
        runs = [r for r in d["runs"] if r["level"] == "chunk"]
        allr = d["runs"]
        per = defaultdict(list)
        for r in allr:
            for i, a, b in layer_calls(r):
                per[i].append(b - a)
        lmed = {i: med(x) for i, x in per.items()}
        byround = defaultdict(dict)
        for r in runs:
            byround[r["round"]][r["variant"]] = r["per_chunk"]
        print(f"  -- {key} (builds {d['builds']}, {len(runs)} chunk-level runs)")
        for var in meta["variants"]:
            rs = [r for r in runs if r["variant"] == var]
            if not rs:
                continue
            pcs = [r["per_chunk"] for r in rs]
            q25 = q(pcs, 0.25)
            stall = [x > q25 + 5 for x in pcs]
            slow = [
                any((b - a) > lmed[i] + 3 for i, a, b in layer_calls(r) if i != 1) for r in allr if r["variant"] == var
            ]
            pr = [byround[k][var] - byround[k]["off"] for k in byround if var in byround[k] and "off" in byround[k]]
            pooled[var]["stall"] += stall
            pooled[var]["slow"] += slow
            pooled[var]["pr"] += [(key, x) for x in pr]
            pooled[var]["rel"] += [
                (byround[k][var] - byround[k]["off"]) / byround[k]["off"]
                for k in byround
                if var in byround[k] and "off" in byround[k]
            ]
            extra = ""
            if var != "off" and pr:
                extra = f" | vs off paired median {med(pr):+.2f} mean {np.mean(pr):+.2f} faster {sum(x < 0 for x in pr)}/{len(pr)}"
            print(
                f"    {var:4s} median {med(pcs):7.2f} mean {np.mean(pcs):7.2f} q25 {q25:7.2f} q90 {q(pcs, 0.9):7.2f}"
                f" stall {sum(stall):2d}/{len(rs)} slow-call runs {sum(slow):2d}/{len(slow)}{extra}"
            )
    print("  -- pooled")
    for var, p in pooled.items():
        rel = p["rel"]
        s = ""
        if var != "off" and rel:
            s = (
                f" paired rel median {100 * med(rel):+.2f} % mean {100 * np.mean(rel):+.2f} %"
                f" faster {sum(x < 0 for x in rel)}/{len(rel)}"
            )
        print(
            f"    {var:4s} stall {100 * np.mean(p['stall']):5.1f} %  slow-call runs {100 * np.mean(p['slow']):5.1f} %{s}"
        )


def deep(meta, cells, ch: Chips):
    main = meta["main_tid"]
    workers = {t for _, t in meta.get("workers", [])}
    V = meta["variants"]
    S = defaultdict(lambda: defaultdict(float))  # (var) -> stats
    slow_cls = defaultdict(Counter)
    slow_cls_ms = defaultdict(Counter)
    slow_by_layer = defaultdict(lambda: defaultdict(lambda: [0, 0.0]))
    win_len = defaultdict(list)
    win_lag = defaultdict(list)
    store_in = defaultdict(lambda: [[], []])  # var -> [inside own window us], [outside]
    end_vs_win = defaultdict(list)
    l1l2 = defaultdict(list)
    lcall = defaultdict(lambda: defaultdict(list))
    tot = defaultdict(lambda: defaultdict(lambda: np.zeros(4)))
    unexplained = []
    root_same = defaultdict(Counter)
    for key, d, npz in cells:
        for j, r in enumerate(d["runs"]):
            var = r["variant"]
            for k_, v_ in r.get("totals", {}).items():
                tot[var][k_] += np.array(v_)
            tot[var]["_runs"] += 1
            for i, a, b in layer_calls(r):
                lcall[var][i].append(b - a)
            dc = dev_clock(r)
            if dc is None or npz is None or f"{j}_fq_t" not in npz.files:
                continue
            stamps, dev = dc
            names = [s[0] for s in stamps]
            for k in range(len(names) - 1):
                if names[k] == "L1" and names[k + 1] == "L2":
                    l1l2[var].append(float((stamps[k + 1][2] - stamps[k][2]).max()))
            wins = upload_windows(stamps)
            nchip = dev.shape[0]
            W = [[] for _ in range(nchip)]  # per chip [(start, end)]
            for k, (h, a, b) in wins.items():
                for c in range(nchip):
                    W[c].append((a[c], b[c]))
                    win_len[var].append(b[c] - a[c])
                win_lag[var].append(float(np.median(a)) - h)
            fq_t = npz[f"{j}_fq_t"] / 1e3
            fq_tid = npz[f"{j}_fq_tid"]
            fq_x = npz[f"{j}_fq_x"] / 1e3  # us
            fq_c = ch.mesh_of_addr(npz[f"{j}_fq_a"])
            sel = (fq_tid == main) & (fq_c >= 0)
            calls = layer_calls(r)
            t_, x_, c_ = fq_t[sel], fq_x[sel], fq_c[sel]
            nw = max(len(w) for w in W) if W else 0
            A = np.full((nchip, max(nw, 1)), np.inf)
            B = np.full((nchip, max(nw, 1)), -np.inf)
            for c in range(nchip):
                for k, (a, b) in enumerate(W[c]):
                    A[c, k], B[c, k] = a, b
            ins = (t_[:, None] >= A[c_] - 0.02) & (t_[:, None] <= B[c_])  # [store, window] own chip
            own = ins.any(1)
            wend = np.where(own, np.where(ins, B[c_], -np.inf).max(1), np.nan)
            after = ((t_[:, None] > B[c_]) & (t_[:, None] <= B[c_] + 1.0)).any(1)
            Af, Bf = A.reshape(-1), B.reshape(-1)
            anyw = np.zeros(len(t_), bool)
            for k0 in range(0, len(Af), 64):
                anyw |= ((t_[:, None] >= Af[None, k0 : k0 + 64] - 0.02) & (t_[:, None] <= Bf[None, k0 : k0 + 64])).any(
                    1
                )
            oth = anyw & ~own
            after = after & ~own & ~oth
            cls_ix = np.where(own, 0, np.where(oth, 1, np.where(after, 2, 3)))
            CL = (
                "own chip's upload window",
                "only other chips' upload windows",
                "<= 1 ms after its upload window",
                "no upload window",
            )
            starts = np.array([a for _, a, _ in calls] + [np.inf])
            ends = np.array([b for _, _, b in calls] + [np.inf])
            labs = [i for i, _, _ in calls] + [-1]
            li = np.clip(np.searchsorted(starts, t_, side="right") - 1, 0, len(labs) - 1)
            inlay = (li < len(calls)) & (t_ <= ends[li]) & (t_ >= starts[li])
            for ci, cls in enumerate(CL):
                m_ = cls_ix == ci
                S[var][cls + " n"] += int(m_.sum())
                S[var][cls + " ms"] += float(x_[m_].sum()) / 1e3
                big = m_ & (x_ >= 100)
                slow_cls[var][cls] += int(big.sum())
                slow_cls_ms[var][cls] += float(x_[big].sum()) / 1e3
            store_in[var][0] += list(x_[own])
            store_in[var][1] += list(x_[~own][::50])  # (a sample of the outside stores)
            end_vs_win[var] += list((t_ + x_ / 1e3 - wend)[own & (x_ >= 20)])
            for k in np.nonzero(x_ >= 100)[0]:
                lay = labs[li[k]] if inlay[k] else -1
                slow_by_layer[var][lay][0] += 1
                slow_by_layer[var][lay][1] += x_[k] / 1e3
                if cls_ix[k] == 1:
                    oc = [
                        cc for cc in range(nchip) if cc != c_[k] and ((t_[k] >= A[cc] - 0.02) & (t_[k] <= B[cc])).any()
                    ]
                    root_same[var][
                        "same root complex"
                        if any(ch.mesh_root[o] == ch.mesh_root[c_[k]] for o in oc)
                        else "other root complex"
                    ] += 1
                if cls_ix[k] == 3 and x_[k] >= 250:
                    unexplained.append((key, j, var, float(t_[k]), float(x_[k]), int(c_[k]), lay))
    print("\n== 2. device upload windows (layer-level runs): per chip a piece, ms")
    for var in V:
        if win_len[var]:
            print(
                f"  {var:4s} pieces' device window q10 {q(win_len[var], .1):.3f} q50 {med(win_len[var]):.3f} q90"
                f" {q(win_len[var], .9):.3f} max {max(win_len[var]):.3f}; host enqueue -> device start q50"
                f" {med(win_lag[var]):.2f} ms; device L1->L2 q50 {med(l1l2[var]):.2f}"
            )
    print("\n== 3. main-thread fetch-queue stores (layer-level runs) by what the device did on their chip")
    for var in V:
        s = S[var]
        nruns = sum(1 for _, d, _ in cells for r in d["runs"] if r["variant"] == var and r["level"] != "chunk")
        if not nruns:
            continue
        print(f"  -- {var} ({nruns} runs)")
        for cls in (
            "own chip's upload window",
            "only other chips' upload windows",
            "<= 1 ms after its upload window",
            "no upload window",
        ):
            n_ = s[cls + " n"]
            if n_:
                print(
                    f"     {cls:34s} stores {n_ / nruns:8.1f} a run, {s[cls + ' ms'] / nruns:6.2f} ms a run,"
                    f" {1e3 * s[cls + ' ms'] / n_:7.1f} us a store; >= 100 us: {slow_cls[var][cls] / nruns:5.2f} a run"
                    f" {slow_cls_ms[var][cls] / nruns:5.2f} ms a run"
                )
        ins, outs = store_in[var]
        if ins and outs:
            print(
                f"     store us inside own window q50 {med(ins):.1f} q90 {q(ins, .9):.1f} q99 {q(ins, .99):.1f} max"
                f" {max(ins):.0f} | outside q50 {med(outs):.1f} q90 {q(outs, .9):.1f} q99 {q(outs, .99):.1f} max {max(outs):.0f}"
            )
        e = end_vs_win[var]
        if e:
            print(
                f"     a store >= 20 us inside its chip's window ends (ms after the window's end, n {len(e)}): q10"
                f" {q(e, .1):+.3f} q50 {med(e):+.3f} q90 {q(e, .9):+.3f}"
            )
        if root_same[var]:
            print(f"     slow stores in only other chips' windows: {dict(root_same[var])}")
        lay = slow_by_layer[var]
        print(
            "     slow stores (>= 100 us) by layer call, n / ms a run: "
            + ", ".join(
                f"L{i} {v[0] / nruns:.1f}/{v[1] / nruns:.2f}" for i, v in sorted(lay.items()) if v[1] / nruns >= 0.05
            )
        )
    print("\n== host totals a run (every run): count / ms, main thread | other threads")
    for var in V:
        t = tot[var]
        n_ = t["_runs"][0] if isinstance(t["_runs"], np.ndarray) else 1
        n_ = max(1, int(tot[var]["_runs"][0]))
        print(
            f"  {var:4s} "
            + "; ".join(
                f"{k} {v[0] / n_:.0f}/{v[1] / n_:.2f} | {v[2] / n_:.0f}/{v[3] / n_:.2f}"
                for k, v in t.items()
                if k != "_runs" and (v[1] + v[3]) / n_ >= 0.01
            )
        )
    print("\n== layer calls, median ms (every run)")
    ls_ = sorted({i for v in lcall.values() for i in v})
    for var in V:
        print(f"  {var:4s} " + " ".join(f"L{i} {med(lcall[var][i]):.2f}" for i in ls_ if lcall[var][i]))
    return unexplained


def unexplained_detail(meta, cells, ch, rows, limit=40):
    """The >= 250 us main-thread stores with no upload window: what the device was pulling on that chip (the command
    bytes pushed by the host, device-pulled in the 2 ms before the store's end, by the push's thread), and the engram
    host events around."""
    print(f"\n== 4. slow stores (>= 250 us) outside every upload window: {len(rows)}")
    by = {(key, j): (d, npz) for key, d, npz in cells for j in range(len(d["runs"]))}
    main = meta["main_tid"]
    agg = Counter()
    for key, j, var, t, x, c, lay in rows[:limit] if limit else rows:
        d, npz = by[(key, j)]
        r = d["runs"][j]
        stamps, dev = dev_clock(r)
        hs, ds = host_to_device(stamps)
        it = npz[f"{j}_iq_t"] / 1e3
        ithis = npz[f"{j}_iq_this"]
        inb = npz[f"{j}_iq_n"].astype(np.int64)
        itid = npz[f"{j}_iq_tid"]
        cm = ch.mesh_of_this(ithis)
        s = cm == c
        dp = np.interp(it[s], hs, ds[c])  # device ms when the chip pulled each push (FIFO position)
        e = t + x / 1e3
        w = (dp >= e - 2.0) & (dp <= e)
        mb_main = inb[s][w & (itid[s] == main)].sum() / 1e6
        mb_oth = inb[s][w & (itid[s] != main)].sum() / 1e6
        big = inb[s][w].max() if w.any() else 0
        ev = [(n_, round(a - t, 2), round(b - t, 2)) for n_, _, a, b, _ in r["eng"] if a <= e + 1 and b >= t - 3]
        agg["main MB"] += mb_main
        agg["other MB"] += mb_oth
        agg["n"] += 1
        print(
            f"  {key} run {j} {var} L{lay} t {t:.2f} store {x:.0f} us chip {c}: device pulled {mb_main:.3f} MB of"
            f" main-thread commands, {mb_oth:.3f} MB of other threads' in the 2 ms before (largest push {big} B);"
            f" engram {ev[:4]}"
        )
    if agg["n"]:
        print(
            f"  mean a slow store: {agg['main MB'] / agg['n']:.3f} MB main, {agg['other MB'] / agg['n']:.3f} MB other"
        )


def pull_rates(meta, cells, ch):
    """The device's pull rate of the command bytes per chip: every layer-level run's pushes mapped to device time;
    MB per ms in 0.5 ms bins: the bins around slow stores vs all."""
    main = meta["main_tid"]
    allb, slowb = [], []
    for key, d, npz in cells:
        for j, r in enumerate(d["runs"]):
            dc = dev_clock(r)
            if dc is None or npz is None or f"{j}_iq_t" not in npz.files:
                continue
            stamps, dev = dc
            hs, ds = host_to_device(stamps)
            it = npz[f"{j}_iq_t"] / 1e3
            cm = ch.mesh_of_this(npz[f"{j}_iq_this"])
            inb = npz[f"{j}_iq_n"].astype(np.int64)
            fq_t = npz[f"{j}_fq_t"] / 1e3
            fq_x = npz[f"{j}_fq_x"] / 1e3
            fq_c = ch.mesh_of_addr(npz[f"{j}_fq_a"])
            sel = (npz[f"{j}_fq_tid"] == main) & (fq_x >= 250)
            for c in range(dev.shape[0]):
                s = cm == c
                if not s.any():
                    continue
                dp = np.interp(it[s], hs, ds[c])
                hi = dp.max()
                bins = np.arange(0, hi + 0.5, 0.5)
                h, _ = np.histogram(dp, bins=bins, weights=inb[s])
                allb += list(h / 1e6 / 0.5)
                for t, x in zip(fq_t[sel & (fq_c == c)], fq_x[sel & (fq_c == c)]):
                    k = int((t + x / 1e3) // 0.5)
                    if 0 <= k < len(h):
                        slowb.append(h[max(0, k - 1) : k + 1].sum() / 1e6 / 1.0)
    if allb:
        print(
            f"\n== 5. command bytes the device pulled per chip (pushes mapped to device time), GB/s in 0.5 ms bins:"
            f" all bins q50 {med(allb):.3f} q90 {q(allb, .9):.3f} q99 {q(allb, .99):.3f}; the 1 ms before a >= 250 us"
            f" store ends q50 {med(slowb):.3f} q90 {q(slowb, .9):.3f} (n {len(slowb)})"
        )


def anatomy(meta, cells, gap_ms=0.1):
    """Slow vs normal layer calls (L1 excluded; slow = > the layer's median over the cell + 3 ms), every run: the main
    thread's fetch-queue calls inside (count), its gaps between consecutive fetch-queue calls longer than ``gap_ms``
    (no dispatch), and what overlapped those gaps on other threads: an engram upload enqueue (h2d: the mesh API
    mutex and the dispatch workers busy), the engram host jobs (fill / stage / lookups), the chain's wait."""
    main = meta["main_tid"]
    out = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for key, d, npz in cells:
        per = defaultdict(list)
        for r in d["runs"]:
            for i, a, b in layer_calls(r):
                per[i].append(b - a)
        lmed = {i: med(x) for i, x in per.items()}
        for j, r in enumerate(d["runs"]):
            if npz is None or f"{j}_fq_t" not in npz.files:
                continue
            var = r["variant"]
            ft = np.sort((npz[f"{j}_fq_t"] / 1e3)[npz[f"{j}_fq_tid"] == main])
            ev = defaultdict(list)
            for n_, tid, a, b, _ in r["eng"]:
                if tid == main:
                    continue
                k = "h2d (other thread)" if n_ == "h2d" else ("chain wait" if n_ == "chain_wait" else "engram host job")
                ev[k].append((a, b))
            for i, a, b in layer_calls(r):
                if i == 1:
                    continue
                slow = (b - a) > lmed[i] + 3
                f = ft[(ft >= a) & (ft <= b)]
                pts = np.concatenate([[a], f, [b]])
                g0, g1 = pts[:-1], pts[1:]
                big = (g1 - g0) > gap_ms
                gaps = list(zip(g0[big], g1[big]))
                gt = float(sum(y - x for x, y in gaps))
                row = out[var][(i, "slow" if slow else "normal")]
                row["ms"].append(b - a)
                row["fq"].append(len(f))
                row["gap"].append(gt)
                row["ngap"].append(len(gaps))
                for k, ivs in ev.items():
                    row[k].append(sum(overlap(x, y, ivs) for x, y in gaps))
                row["max gap"].append(max([y - x for x, y in gaps] + [0]))
    print(f"\n== 6. layer-call anatomy: main-thread gaps > {gap_ms} ms between fetch-queue calls (ms a call, means)")
    keys = ("h2d (other thread)", "engram host job", "chain wait")
    for var, rows in out.items():
        print(f"  -- {var}")
        for (i, kind), row in sorted(rows.items()):
            if len(row["ms"]) < 3:
                continue
            print(
                f"     L{i:<2d} {kind:6s} n {len(row['ms']):4d} call {np.mean(row['ms']):6.2f} fq {np.mean(row['fq']):7.0f}"
                f" gaps {np.mean(row['gap']):6.2f} (n {np.mean(row['ngap']):5.1f}, max {np.mean(row['max gap']):5.2f})"
                + "".join(f" | {k} {np.mean(row[k]) if row[k] else 0:5.2f}" for k in keys)
            )


def threads_table(meta, cells):
    """Per variant: the engram upload enqueues (h2d on another thread: ms a piece) and each run's runqueue wait (ms a
    run) of the dispatch workers pinned to contended CPUs (meta contended: another process busy-polls them), of the
    other workers, and of the main thread."""
    if "contended" not in meta:
        return
    cont = set(meta["contended"])
    w = {str(t): c for c, t in meta.get("workers", [])}
    main = str(meta["main_tid"])
    rows = defaultdict(lambda: defaultdict(list))
    for key, d, _ in cells:
        for r in d["runs"]:
            var = r["variant"]
            rows[var]["h2d"] += [b - a for n_, tid, a, b, _ in r["eng"] if n_ == "h2d" and str(tid) != main]
            rows[var]["h2d main"] += [b - a for n_, tid, a, b, _ in r["eng"] if n_ == "h2d" and str(tid) == main]
            sc = r.get("sched", {})
            rows[var]["wait contended"].append(sum(v[1] for t, v in sc.items() if w.get(t) in cont) / 1e6)
            rows[var]["wait max contended"].append(max([v[1] for t, v in sc.items() if w.get(t) in cont] + [0]) / 1e6)
            rows[var]["wait others"].append(sum(v[1] for t, v in sc.items() if t in w and w[t] not in cont) / 1e6)
            rows[var]["wait max other"].append(
                max([v[1] for t, v in sc.items() if t in w and w[t] not in cont] + [0]) / 1e6
            )
            rows[var]["wait main"].append(sc.get(main, (0, 0))[1] / 1e6)
    print(f"\n== 7. threads (contended CPUs {sorted(cont)}, moves {meta.get('moves')})")
    for var, r in rows.items():
        print(
            f"  {var:5s} h2d (worker) a piece q50 {med(r['h2d']):.2f} q90 {q(r['h2d'], .9):.2f} max"
            f" {max(r['h2d'] + [0]):.1f} (n {len(r['h2d'])}) | h2d (main) q50 {med(r['h2d main']):.2f} (n"
            f" {len(r['h2d main'])}) | runq wait a run: contended workers {np.mean(r['wait contended']):.2f}"
            f" (max one {np.mean(r['wait max contended']):.2f}), other 29 workers {np.mean(r['wait others']):.2f} (max one"
            f" {np.mean(r['wait max other']):.2f}), main {np.mean(r['wait main']):.2f} ms"
        )


def overlap(a0, a1, ivs):
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for b0, b1 in ivs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--anatomy-only", action="store_true")
    a = ap.parse_args()
    meta, cells = load(a.out)
    print(
        "head",
        meta.get("head"),
        "variants",
        meta["variants"],
        "pieces",
        meta.get("pieces"),
        "uclamp",
        meta.get("host_uclamp"),
        "patched",
        meta.get("patched"),
    )
    if a.anatomy_only:
        anatomy(meta, cells)
        threads_table(meta, cells)
        return
    ch = Chips(meta)
    print("root complexes (mesh order):", Counter(ch.mesh_root))
    walls(meta, cells)
    rows = deep(meta, cells, ch)
    unexplained_detail(meta, cells, ch, rows, a.limit)
    pull_rates(meta, cells, ch)
    anatomy(meta, cells)
    threads_table(meta, cells)


if __name__ == "__main__":
    main()
