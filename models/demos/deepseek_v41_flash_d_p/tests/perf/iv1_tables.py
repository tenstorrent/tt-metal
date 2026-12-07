# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IV.1 (offline): tables from tests/perf/test_iv1_interleave.py's raw records (host only, no device).

    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/iv1_tables.py <IV1_OUT json.gz> [more ...]

Sections:
  A/B       per cell and variant: per-chunk wall (b2b: wall / N; resumed: the round = a steady + a resumed chunk)
            median, IQR, n; second side - first (e.g. on - off): median of the paired (same round) differences and a bootstrap 95 % CI of it,
            the difference of medians and its bootstrap CI; the same over the chunk-level rounds only (closest to the
            ladder: 1 stamp a chunk).
  sections  device ms per profiler section (fine-level runs: stamp intervals per chip, summed over the chunk's
            layers, the slowest chip; ms at the idle-calibrated stamp clock), per variant, and the difference.
  stalls    per run: the excess over the cell's fast cluster; where it sits (chunk, layer, host or device), the
            effective stamp clock and the telemetry AICLK during the run.
  sync      synced per-chunk walls vs back to back (OV-130).
"""

from __future__ import annotations

import gzip
import json
import os
import random
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def boot_ci(xs, stat=med, n=4000, seed=1):
    rng = random.Random(seed)
    if len(xs) < 2:
        return (float("nan"), float("nan"))
    vals = sorted(stat([rng.choice(xs) for _ in xs]) for _ in range(n))
    return (vals[int(0.025 * n)], vals[int(0.975 * n) - 1])


def boot_diff_medians(a, b, n=4000, seed=2):
    rng = random.Random(seed)
    if len(a) < 2 or len(b) < 2:
        return (float("nan"), float("nan"))
    vals = sorted(med([rng.choice(b) for _ in b]) - med([rng.choice(a) for _ in a]) for _ in range(n))
    return (vals[int(0.025 * n)], vals[int(0.975 * n) - 1])


def load(path):
    with gzip.open(path, "rt") as f:
        rep = json.load(f)
    cells = {}
    for k, v in rep.items():
        if k == "meta":
            continue
        fn = v.get("file") if isinstance(v, dict) else None
        if fn and os.path.exists(fn):
            with gzip.open(fn, "rt") as f:
                cells[k] = json.load(f)
        elif isinstance(v, dict) and "runs" in v:
            cells[k] = v
    return rep["meta"], cells


def stamp_ms(run, ghz):
    """[(name, host ms at enqueue, [device ms from 'begin' per chip])]."""
    names = run["stamps"]
    clk = run["clk"]
    b = 0
    out = []
    for i, (nm, hms) in enumerate(names):
        out.append((nm, hms, [(c[i] - c[b]) / ghz / 1e6 for c in clk]))
    return out


SEC_LAYER = "(layer rest)"


def sections(run, ghz):
    """fine run -> {section: slowest chip's summed ms}; intervals between consecutive stamps go to the earlier
    stamp's section (L<i>:<name> -> name; L<i> -> layer entry (before the first signpost); c<k>/begin -> 'chunk
    prologue')."""
    st = stamp_ms(run, ghz)
    nchip = len(st[0][2])
    acc = [defaultdict(float) for _ in range(nchip)]
    for (nm, _, d0), (_, _, d1) in zip(st, st[1:]):
        if ":" in nm:
            sec = nm.split(":", 1)[1]
        elif nm.startswith("L"):
            sec = "layer entry"
        elif nm == "embed":
            sec = "embed"
        else:
            sec = "chunk prologue"
        for c in range(nchip):
            acc[c][sec] += d1[c] - d0[c]
    keys = set().union(*[a.keys() for a in acc])
    return {k: max(a.get(k, 0.0) for a in acc) for k in keys}


def per_chunk_device(run, ghz):
    """device ms per timed chunk (c<i> -> c<i+1> / end), slowest chip, and the host enqueue ms of each c<i>."""
    st = stamp_ms(run, ghz)
    idx = [i for i, (nm, _, _) in enumerate(st) if nm.startswith("c") or nm == "end"]
    out = []
    for a, b in zip(idx, idx[1:]):
        out.append(
            (
                st[a][0],
                max(d1 - d0 for d0, d1 in zip(st[a][2], st[b][2])),
                st[a][1],
                med([d for d in st[a][2]]),
            )
        )
    return out


def ab_table(meta, cells, sides=("off", "on")):
    a, b = sides
    lines = [
        "| cell | " + a + " median (IQR) | " + b + " median (IQR) | n | paired diff median [95% CI] | slower pairs |"
        " diff of medians [95% CI] | chunk-level rounds: paired diff [CI] (n) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, c in cells.items():
        runs = c["runs"]
        by = defaultdict(dict)
        for x in runs:
            by[x["round"]][x["variant"]] = x
        A = [x["per_chunk"] for x in runs if x["variant"] == a]
        B = [x["per_chunk"] for x in runs if x["variant"] == b]
        pairs = [(r[a]["per_chunk"], r[b]["per_chunk"], r[a]["level"]) for r in by.values() if a in r and b in r]
        d = [y - x for x, y, _ in pairs]
        dch = [y - x for x, y, lv in pairs if lv == "chunk"]
        ci = boot_ci(d)
        cich = boot_ci(dch)
        cm = boot_diff_medians(A, B)
        lines.append(
            f"| {key} | {med(A):.2f} ({q(A, .25):.1f}-{q(A, .75):.1f}) | {med(B):.2f} ({q(B, .25):.1f}-{q(B, .75):.1f}) "
            f"| {len(d)} | {med(d):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {sum(x > 0 for x in d)}/{len(d)} | "
            f"{med(B) - med(A):+.2f} [{cm[0]:+.2f}, {cm[1]:+.2f}] | {med(dch):+.2f} [{cich[0]:+.2f}, {cich[1]:+.2f}] "
            f"({len(dch)}) |"
        )
    return "\n".join(lines)


def section_table(meta, cells, sides=("off", "on"), top=12):
    ghz = meta["ghz"]
    a, b = sides
    out = []
    for key, c in cells.items():
        per = {v: defaultdict(list) for v in sides}
        tot = {v: [] for v in sides}
        for x in c["runs"]:
            if x["level"] != "fine" or x["variant"] not in sides:
                continue
            s = sections(x, ghz)
            for k, ms in s.items():
                per[x["variant"]][k].append(ms / meta["b2b_n"])
            tot[x["variant"]].append(per_chunk_span(x, ghz))
        keys = sorted(set(per[a]) | set(per[b]), key=lambda k: -abs(med(per[b].get(k, [0])) - med(per[a].get(k, [0]))))
        out.append(
            f"\n**{key}** (fine runs: {len(tot[a])} / {len(tot[b])}; device span a chunk {med(tot[a]):.2f} / "
            f"{med(tot[b]):.2f} ms, {med(tot[b]) - med(tot[a]):+.2f})\n"
        )
        out.append(f"| section (ms a chunk, slowest chip) | {a} | {b} | diff |\n|---|---|---|---|")
        for k in keys[:top]:
            ma, mb = med(per[a].get(k, [])), med(per[b].get(k, []))
            out.append(f"| {k} | {ma:.3f} | {mb:.3f} | {mb - ma:+.3f} |")
    return "\n".join(out)


def per_chunk_span(run, ghz):
    """device ms from the first chunk's stamp to 'end' a chunk (slowest chip)."""
    st = stamp_ms(run, ghz)
    names = [s[0] for s in st]
    i0, i1 = names.index("c0"), names.index("end")
    return max(e - s for s, e in zip(st[i0][2], st[i1][2])) / max(1, sum(1 for nm in names if nm.startswith("c")))


def telem_for(meta, devs_rows, t0_ns, t1_ns):
    """min / median AICLK over the 32 devices and the max power / temp in [t0, t1]."""
    devs, rows = devs_rows
    sel = [r[1] for r in rows if t0_ns <= r[0] <= t1_ns]
    if not sel:
        return None
    ac = [min(d[0] for d in r) for r in sel]
    acm = [med([d[0] for d in r]) for r in sel]
    pw = [max(d[2] for d in r) / 1e6 for r in sel]
    tp = [max(d[1] for d in r) / 1e3 for r in sel]
    return {
        "n": len(sel),
        "aiclk_min": min(ac),
        "aiclk_med": med(acm),
        "aiclk_distinct": sorted({d[0] for r in sel for d in r}),
        "power_max_w": max(pw),
        "temp_max_c": max(tp),
    }


def run_detail(meta, run, telem=None):
    """One run's split: per chunk (device ms slowest chip, host enqueue start/return), stamp clock, telemetry."""
    ghz = meta["ghz"]
    n = meta["b2b_n"]
    pcd = per_chunk_device(run, ghz)
    st = stamp_ms(run, ghz)
    names = [s[0] for s in st]
    ie = names.index("end")
    ticks_end = max(st[ie][2])  # ms at idle clock, begin -> end stamp (slowest chip)
    eff = None
    # the end stamp is reached right before the sync returns: wall - begin's enqueue - 0.17 (WD.1's sync latency)
    span = run["wall"] - st[0][1] - 0.17
    if span > 0:
        eff = ticks_end / span * ghz
    d = {
        "wall": run["wall"],
        "per_chunk": run["per_chunk"],
        "chunks": [(nm, round(dev, 2), round(h, 2)) for nm, dev, h, _ in pcd],
        "calls": [(c[0], round(c[1], 2), round(c[2] - c[1], 2)) for c in run["calls"]],
        "eff_ghz": None if eff is None else round(eff, 4),
        "ticks_ms": round(ticks_end, 2),
        "gc": run.get("gc", []),
    }
    if telem is not None:
        d["telem"] = telem_for(meta, telem, run["t0_ns"], run["t0_ns"] + int(run["wall"] * 1e6))
    return d


def main(paths):
    for p in paths:
        meta, cells = load(p)
        print(f"# {p}\n\nmeta: {json.dumps({k: v for k, v in meta.items() if k != 'device_ids'})}\n")
        sides = tuple(v for v in meta["variants"] if v != "sync")
        if len(sides) >= 2:
            print("## A/B\n")
            print(ab_table(meta, cells, sides[:2]))
            print("\n## sections\n")
            print(section_table(meta, cells, sides[:2]))
        telem = None
        tp = meta.get("telem")
        if tp and os.path.exists(tp):
            import iv1_telemetry as T

            telem = T.load(tp)
        print("\n## runs\n")
        for key, c in cells.items():
            print(f"\n### {key}\n")
            for x in c["runs"]:
                d = run_detail(meta, x, telem)
                tl = d.get("telem") or {}
                print(
                    f"- r{x['round']} {x['variant']:5s} {x['level']:5s} wall {d['wall']:.1f} pc {d['per_chunk']:.1f} "
                    f"ticks {d['ticks_ms']:.1f} eff {d['eff_ghz']} aiclk min {tl.get('aiclk_min')} "
                    f"P {tl.get('power_max_w', 0):.0f} W T {tl.get('temp_max_c', 0):.0f} C gc {len(d['gc'])} | "
                    + " ".join(f"{nm}:{dev}@{h}" for nm, dev, h in d["chunks"])
                )


if __name__ == "__main__":
    main(sys.argv[1:])


# ----------------------------------------------------------------------------------------------------------- stalls
RU = ("user_ms", "sys_ms", "minflt", "majflt", "nvcsw", "nivcsw")


def _chunk_of(run, t):
    for c in run["calls"]:
        if c[1] <= t <= c[2]:
            return c[0]
    return "-"


def host_excess(cell_runs, thr=4.0):
    """Every host interval (layer call, wait_engram, ...) longer than the cell's median of the same (label, chunk
    label) by > ``thr`` ms: [(run index, chunk, label, start ms, ms, excess, rusage delta)]."""
    base = defaultdict(list)
    keyed = []
    for ri, x in enumerate(cell_runs):
        for h in x["host"]:
            k = (h[0], _chunk_of(x, h[1]), x["variant"] == "sync")
            base[k].append(h[2] - h[1])
            keyed.append((ri, k, h))
    med_of = {k: med(v) for k, v in base.items()}
    out = []
    for ri, k, h in keyed:
        ex = (h[2] - h[1]) - med_of[k]
        if ex > thr:
            ru = [round(b - a, 2) for a, b in zip(h[3], h[4])] if len(h) > 4 else None
            out.append(
                (ri, _chunk_of(cell_runs[ri], h[1]), h[0], round(h[1], 2), round(h[2] - h[1], 2), round(ex, 2), ru)
            )
    return out


def host_window(telem, t0_ns, a_ms, b_ms):
    """Host counter deltas in [t0 + a, t0 + b] (telemetry rows)."""
    if telem is None:
        return None
    rows = telem[1]
    lo, hi = t0_ns + int(a_ms * 1e6), t0_ns + int(b_ms * 1e6)
    sel = [r for r in rows if lo - 3e6 <= r[0] <= hi + 3e6 and len(r) > 2]
    if len(sel) < 2:
        return None
    a, b = sel[0][2], sel[-1][2]
    d = {k: b[k] - a[k] for k in a}
    d["aiclk_min"] = min(min(x[0] for x in r[1]) for r in sel)
    return d


def stall_table(meta, cells, telem=None, thr=4.0):
    lines = [
        "| cell | run (variant, level, round) | wall | chunk | host item | at ms | ms | excess | thread rusage "
        "(user, sys ms, minflt, majflt, vol / invol switches) | host counters in the window |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, c in cells.items():
        runs = c["runs"]
        for ri, ch, lab, at, ms, ex, ru in host_excess(runs, thr):
            x = runs[ri]
            hw = host_window(telem, x["t0_ns"], at, at + ms)
            hws = (
                ""
                if hw is None
                else ", ".join(
                    f"{k} {v}"
                    for k, v in hw.items()
                    if v
                    and k
                    in (
                        "allocstall",
                        "compact_stall",
                        "pgmajfault",
                        "pswpin",
                        "psi_mem_full_us",
                        "psi_cpu_some_us",
                        "aiclk_min",
                    )
                )
            )
            lines.append(
                f"| {key} | {x['variant']} {x['level']} r{x['round']} | {x['wall']:.0f} | {ch} | {lab} | {at} | {ms} | "
                f"+{ex} | {ru} | {hws} |"
            )
    return "\n".join(lines)


def dev_excess(meta, cell_runs, thr=4.0):
    """layer / fine runs: every stamp interval (slowest chip) longer than the cell's median of the same (stamp, chunk
    label, level, synced) by > ``thr`` ms: [(run index, chunk, stamp, host enqueue ms, device arrival ms (host clock:
    begin's enqueue + device ms), interval ms, excess, chips' spread ms, the host intervals overlapping it)]."""
    ghz = meta["ghz"]
    base = defaultdict(list)
    rows = []
    for ri, x in enumerate(cell_runs):
        if x["level"] not in ("layer", "fine"):
            continue
        st = stamp_ms(x, ghz)
        ck = "-"
        b0 = st[0][1]
        for (nm, h, d0), (_, h1, d1) in zip(st, st[1:]):
            if nm.startswith("c") and nm[1:].isdigit():
                ck = x["calls"][int(nm[1:])][0]
            dd = [b - a for a, b in zip(d0, d1)]
            k = (nm, ck, x["level"], x["variant"] == "sync")
            base[k].append(max(dd))
            rows.append((ri, ck, nm, h, b0 + min(d0), max(dd), max(dd) - min(dd), k, h1))
    med_of = {k: med(v) for k, v in base.items()}
    out = []
    for ri, ck, nm, h, arr, iv, spread, k, h1 in rows:
        ex = iv - med_of[k]
        if ex > thr:
            x = cell_runs[ri]
            hs = [
                (
                    hh[0],
                    round(hh[1], 1),
                    round(hh[2] - hh[1], 1),
                    [round(b - a, 1) for a, b in zip(hh[3], hh[4])] if len(hh) > 4 else None,
                )
                for hh in x["host"]
                if hh[2] > arr and hh[1] < arr + iv and (hh[2] - hh[1]) > 2.0
            ]
            out.append((ri, ck, nm, round(h, 2), round(arr, 2), round(iv, 2), round(ex, 2), round(spread, 2), hs))
    return out


def sync_table(meta, cells, side="on"):
    """OV-130: per cell the back-to-back wall a chunk (``side``) vs the synced chunks' own walls (call -> its sync),
    per chunk label; and the device ms a chunk (stamps, slowest chip) on both."""
    ghz = meta["ghz"]
    lines = [
        "| cell | b2b a chunk (median, IQR) | synced a chunk (median, IQR) | b2b - synced | b2b device a chunk | "
        "synced device a chunk | b2b stall runs (> fast + 5 ms) | synced stall chunks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, c in cells.items():
        b = [x for x in c["runs"] if x["variant"] == side]
        s = [x for x in c["runs"] if x["variant"] == "sync"]
        if not b or not s:
            continue
        bw = [x["per_chunk"] for x in b]
        sw = []
        for x in s:
            for (lab, a, _, *r), t in zip(x["calls"], x["syncs"]):
                sw.append(t - a)
        # a round = steady + resumed chunk for resumed cells: compare the round (2 chunks) both ways
        k = 2 if "|resumed|" in key else 1
        sw_round = []
        for x in s:
            ws = [t - cc[1] for cc, t in zip(x["calls"], x["syncs"])]
            sw_round += [sum(ws[i : i + k]) for i in range(0, len(ws), k)]
        bd = [per_chunk_span(x, ghz) * k for x in b]
        sd = [per_chunk_span(x, ghz) * k for x in s]
        fast_b = q(bw, 0.25)
        fast_s = q(sw_round, 0.25)
        lines.append(
            f"| {key} | {med(bw):.2f} ({q(bw, .25):.1f}-{q(bw, .75):.1f}) | {med(sw_round):.2f} "
            f"({q(sw_round, .25):.1f}-{q(sw_round, .75):.1f}) | {med(bw) - med(sw_round):+.2f} | {med(bd):.2f} | "
            f"{med(sd):.2f} | {sum(w > fast_b + 5 for w in bw)}/{len(bw)} | "
            f"{sum(w > fast_s + 5 for w in sw_round)}/{len(sw_round)} |"
        )
    return "\n".join(lines)


def run_features(meta, run, telem=None):
    """One timed run's host / clock features: main thread rusage summed over the chunk calls (user, sys ms, minflt,
    majflt, voluntary / involuntary switches), the host counters' deltas and AICLK over the run (telemetry), the
    effective stamp clock."""
    f = {}
    ru = [0.0] * 6
    for cc in run["calls"]:
        if len(cc) > 4:
            for i, (a, b) in enumerate(zip(cc[3], cc[4])):
                ru[i] += b - a
    f.update(dict(zip(RU, ru)))
    d = run_detail(meta, run)
    f["eff_ghz"] = d["eff_ghz"]
    if telem is not None:
        rows = [r for r in telem[1] if run["t0_ns"] <= r[0] <= run["t0_ns"] + int(run["wall"] * 1e6)]
        if len(rows) >= 2:
            a, b = rows[0][2], rows[-1][2]
            for k in ("pgmajfault", "pswpin", "allocstall", "compact_stall", "psi_mem_full_us", "psi_cpu_some_us"):
                if k in a:
                    f[k] = b[k] - a[k]
            f["aiclk_min"] = min(min(x[0] for x in r[1]) for r in rows)
            f["aiclk_med"] = med([med([x[0] for x in r[1]]) for r in rows])
            f["power_max_w"] = max(max(x[2] for x in r[1]) for r in rows) / 1e6
            if "main_state" in a:
                st = [r[2]["main_state"] for r in rows]
                f["main_R_frac"] = round(sum(s == ord("R") for s in st) / len(st), 3)
                f["main_khz_med"] = med([r[2]["main_cpu_khz"] for r in rows])
                f["main_khz_min"] = min(r[2]["main_cpu_khz"] for r in rows)
                f["threads_R_med"] = med([r[2]["threads_running"] for r in rows])
                f["main_cpus"] = len({r[2]["main_cpu"] for r in rows})
    return f


def slow_vs_fast(meta, cells, telem=None, thr=5.0):
    """Every run (both variants) labelled slow when its per-chunk wall is > its cell-variant's lower quartile + thr;
    the mean features of slow vs fast runs, and the excess-wall vs feature-excess correlation."""
    rows = []
    for key, c in cells.items():
        byv = defaultdict(list)
        for x in c["runs"]:
            byv[x["variant"]].append(x)
        for v, xs in byv.items():
            fast = q([x["per_chunk"] for x in xs], 0.25)
            feats = [run_features(meta, x, telem) for x in xs]
            base = {k: med([f[k] for f in feats if isinstance(f.get(k), (int, float))]) for k in feats[0]}
            for x, f in zip(xs, feats):
                ex = x["per_chunk"] - fast
                rows.append((key, v, x["round"], x["level"], round(ex, 2), ex > thr, f, base))
    return rows
