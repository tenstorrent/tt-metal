# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""SR.2 (host only, no device): the tables of results/SR.2_report.md from test_sr2_forensic.py's raw directory.

    python models/demos/deepseek_v41_flash_d_p/tests/perf/sr2_analyze.py /scratch/$USER/sr2/base [--out file.md]
        [--json file.json]

Definitions (every number is recomputable from the raw files):
- device (a run): the slowest chip's sum of program ns over the chunk (testing/profiler rt, as the ladder's).
- an op row (a run): its programs' ns summed per chip over its calls, then the slowest chip (SR.1's per-op rule).
- spread: the 25-75 % interquartile range of the runs; "paired": side B's run minus side A's run of the same round
  (the rounds interleave A B / B A).
- ledger (additive): per run the chip with the largest device total; each op's ns on that chip; the mean over runs.
  The per-op means sum exactly to the mean device total of a side, so A total + sum of op differences = B total.
- timeline: per run the critical chip (the longest span of programs); events in ms from that chip's first program.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import os
import re
import statistics
from collections import defaultdict

REC_B, BF16_ROW_B = 320, 1024  # a 320 B bfloat4_b record; a bf16 row of 512 values


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return 0.0
    k = (len(xs) - 1) * p
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def st(xs):
    return {
        "med": statistics.median(xs) if xs else 0.0,
        "min": min(xs) if xs else 0.0,
        "max": max(xs) if xs else 0.0,
        "p25": q(xs, 0.25),
        "p75": q(xs, 0.75),
        "iqr": q(xs, 0.75) - q(xs, 0.25),
        "mean": statistics.fmean(xs) if xs else 0.0,
        "n": len(xs),
    }


def load_run(path):
    d = json.load(gzip.open(path, "rt"))
    recs = {int(i): {int(c): e for c, e in chips.items()} for i, chips in d["recs"].items()}
    markers = d["meta"]["markers"]
    layers = d["meta"].get("layers")
    # the layer of an id: the count of "attn_hc" sections started at or before it (layer k of the executed layers)
    starts = [m[0] for m in markers if m[1] == "attn_hc"]
    # calls merged by id range: the profiler's FastOperation row (op name, shape) and the wrapper's (kind label, host)
    by = {}
    for c in d["calls"]:
        ids = tuple(c["ids"])
        e = by.setdefault(ids, {"ids": ids, "op": None, "shape": "", "label": "", "host_ns": 0.0, "key": c["key"]})
        if c["op"].startswith("bringup.") and not c["op"].startswith("bringup.ds41."):  # (the wrapper's)
            e["label"] = c.get("shape", "")
            e["wop"] = c["op"]
        else:
            e["op"], e["shape"] = c["op"], c.get("shape", "")
            e["ins"], e["outs"] = c.get("ins"), c.get("outs")
        e["host_ns"] = max(e["host_ns"], float(c.get("host_ns") or 0.0))
    calls = []
    for ids, e in sorted(by.items()):
        if e["op"] is None:
            e["op"] = e["wop"]
        import bisect

        e["lidx"] = bisect.bisect_right(starts, ids[0]) - 1
        e["sec"] = re.sub(r"^L\d+\.", "", e["key"] or "")
        calls.append(e)
    # notes -> the call whose id range holds the note's id
    for nid, lab in d["notes"]:
        for e in calls:
            if e["ids"][0] <= nid < e["ids"][1] or (e["ids"][0] == nid):
                e.setdefault("notes", []).append(lab)
                break
    # an id belongs to the narrowest call holding it (a host-to-device copy of another thread, the engram upload,
    # spans the ids the main thread launched meanwhile)
    owner = {}
    for k, e in enumerate(calls):
        for i in range(*e["ids"]):
            j = owner.get(i)
            if j is None or (e["ids"][1] - e["ids"][0]) < (calls[j]["ids"][1] - calls[j]["ids"][0]):
                owner[i] = k
    for k, e in enumerate(calls):
        per = defaultdict(lambda: [0.0, None, None])
        for i in (i for i in range(*e["ids"]) if owner.get(i) == k):
            for c, r in recs.get(i, {}).items():
                p = per[c]
                p[0] += r[0]
                p[1] = r[1] if p[1] is None else min(p[1], r[1])
                p[2] = r[2] if p[2] is None else max(p[2], r[2])
        e["chips"] = dict(per)
        e["kind"] = kind_of(e)
    return d["meta"], calls, recs


def kind_of(e):
    n = [x["kind"] for x in e.get("notes", [])]
    if "record_copy" in n:
        return "record_copy"
    if "pack16_targets" in n or "pack16" in n:
        return "pack16"
    if "gather_engine" in e["op"]:
        lab = e.get("label", "")
        return "engine_" + (lab.split()[0] if lab else "?")
    return ""


def opkey(e):
    lab = e["label"] if e["kind"].startswith("engine_") else ""
    lab = lab.split()[0] if lab else ""
    k = f"{e['sec']} | {e['op']} {e['shape']}".strip()
    if e["kind"] == "record_copy":
        k = f"{e['sec']} | RECORD COPY (chunk_program PAGE_MULTI, dm grid)"
    elif e["kind"] == "pack16":
        k = f"{e['sec']} | 16-BIT PACK ({e['op']})"
    elif lab:
        k = f"{e['sec']} | gather_engine {lab}"
    return k


def chip_totals(calls, recs):
    tot = defaultdict(float)
    for i, chips in recs.items():
        for c, r in chips.items():
            tot[c] += r[0]
    return tot


def analyze(dirn):
    summ = json.load(open(os.path.join(dirn, "summary.json")))
    sides = summ["sides"]
    out = {"summary": summ, "cells": {}}
    for cell, cs in summ["cells"].items():
        runs = {s: [] for s in sides}
        for s in sides:
            for p in sorted(glob.glob(os.path.join(dirn, f"{cell}_{s}_r*.json.gz"))):
                runs[s].append(load_run(p))
        res = {"walls": {}, "devices": {}, "ops": {}, "ledger": {}, "host": {}, "special": {}, "timeline": {}}
        for s in sides:
            res["walls"][s] = st(cs["walls"][s])
            res["devices"][s] = st(cs["devices"][s])
        a, b = sides[0], sides[-1]
        res["walls"]["paired"] = st([y - x for x, y in zip(cs["walls"][a], cs["walls"][b])])
        res["devices"]["paired"] = st([y - x for x, y in zip(cs["devices"][a], cs["devices"][b])])
        res["profiled_walls"] = {s: st(cs["profiled_walls"][s]) for s in sides}
        res["program_cache_entries"] = cs["program_cache_entries"]
        # per op: per run value (slowest chip of the op's per-chip sum), calls, host ns
        per_op = {s: defaultdict(list) for s in sides}
        calls_n = {s: defaultdict(list) for s in sides}
        host = {s: defaultdict(list) for s in sides}
        led = {s: defaultdict(list) for s in sides}
        led_tot = {s: [] for s in sides}
        launches = {s: [] for s in sides}
        host_tot = {s: [] for s in sides}
        for s in sides:
            for meta, calls, recs in runs[s]:
                tot = chip_totals(calls, recs)
                cstar = max(tot, key=tot.get)
                led_tot[s].append(tot[cstar] / 1e6)
                agg = defaultdict(lambda: defaultdict(float))
                n = defaultdict(int)
                h = defaultdict(float)
                on_c = defaultdict(float)
                for e in calls:
                    k = opkey(e)
                    for c, v in e["chips"].items():
                        agg[k][c] += v[0]
                    n[k] += 1
                    h[k] += e["host_ns"]
                    on_c[k] += e["chips"].get(cstar, [0.0])[0]
                # programs no call launched (if any) on the ledger chip
                owned = {i for e in calls for i in range(*e["ids"])}
                other = sum(r[0] for i, chips in recs.items() if i not in owned for c, r in chips.items() if c == cstar)
                if other:
                    on_c["(programs of no call)"] += other
                for k in set(agg) | set(on_c):
                    per_op[s][k].append(max(agg[k].values()) / 1e6 if agg[k] else 0.0)
                    calls_n[s][k].append(n[k])
                    host[s][k].append(h[k] / 1e6)
                    led[s][k].append(on_c[k] / 1e6)
                launches[s].append(len(calls))
                host_tot[s].append(sum(e["host_ns"] for e in calls) / 1e6)
        keys = set(per_op[a]) | set(per_op[b])
        nr = {s: len(runs[s]) for s in sides}
        for k in keys:
            row = {}
            for s in sides:
                xs = per_op[s].get(k, [])
                xs = xs + [0.0] * (nr[s] - len(xs))
                row[s] = st(xs)
                row[s]["calls"] = statistics.median(calls_n[s][k]) if calls_n[s].get(k) else 0
                hs = host[s].get(k, [])
                row[s]["host"] = st(hs + [0.0] * (nr[s] - len(hs)))
                ls = led[s].get(k, [])
                row[s]["ledger_mean"] = sum(ls) / nr[s] if nr[s] else 0.0
            xa = per_op[a].get(k, []) + [0.0] * (nr[a] - len(per_op[a].get(k, [])))
            xb = per_op[b].get(k, []) + [0.0] * (nr[b] - len(per_op[b].get(k, [])))
            row["paired"] = st([y - x for x, y in zip(xa, xb)])
            row["dmed"] = row[b]["med"] - row[a]["med"]
            row["flag"] = abs(row["dmed"]) > max(row[a]["iqr"], row[b]["iqr"]) and abs(row["dmed"]) >= 0.005
            res["ops"][k] = row
        res["ledger"] = {s: statistics.fmean(led_tot[s]) for s in sides}
        res["launches"] = {s: st(launches[s]) for s in sides}
        res["host_total"] = {s: st(host_tot[s]) for s in sides}
        res["special"] = special(runs, sides)
        res["timeline"] = timeline(runs, sides)
        out["cells"][cell] = res
    return out


def special(runs, sides):
    """The record copy, the 16-bit pack and the gather engine's launches: per run sums and per call details."""
    out = {}
    for s in sides:
        rows = defaultdict(lambda: defaultdict(list))
        for meta, calls, recs in runs[s]:
            acc = defaultdict(lambda: defaultdict(float))
            for e in calls:
                if not e["kind"]:
                    continue
                k = e["kind"]
                if k == "engine_drain":
                    k = f"engine_drain L{e['lidx']}"
                elif k == "engine_region":
                    k = f"engine_region L{e['lidx']}"
                elif k in ("record_copy", "pack16"):
                    big = sum(x["rows"] for x in e.get("notes", []))
                    k = f"{k} L{e['lidx']} rows{big}"
                a = acc[k]
                a["calls"] += 1
                a["host_ms"] += e["host_ns"] / 1e6
                a["dev_ms"] = a.get("dev_ms", 0.0)
                per = {c: v[0] for c, v in e["chips"].items()}
                for c, v in per.items():
                    a[f"chip{c}"] += v / 1e6
                a["rows"] += sum(x["rows"] for x in e.get("notes", []))
            for k, a in acc.items():
                chipv = [v for kk, v in a.items() if kk.startswith("chip")]
                rows[k]["dev_ms"].append(max(chipv) if chipv else 0.0)
                rows[k]["dev_ms_medchip"].append(statistics.median(chipv) if chipv else 0.0)
                rows[k]["host_ms"].append(a["host_ms"])
                rows[k]["calls"].append(a["calls"])
                rows[k]["rows"].append(a["rows"])
        out[s] = {k: {kk: st(v) for kk, v in d.items()} for k, d in rows.items()}
    return out


def timeline(runs, sides):
    """Per side: on each run's critical chip, the start / end (ms from its first program) of the record copy, the
    16-bit pack, every gather engine launch and the sparse_sdpa / layer boundaries of the layers holding them; the
    medians over runs per event (events matched by order within their kind and layer)."""
    out = {}
    for s in sides:
        ev = defaultdict(lambda: {"start": [], "end": [], "dur": []})
        hidden, exposed, sp = [], [], []
        for meta, calls, recs in runs[s]:
            tl = meta.get("timeline_rt") or {}
            crit = tl.get("critical_chip")
            if crit is None:
                continue
            first = min(r[1] for chips in recs.values() for c, r in chips.items() if c == crit)
            last = max(r[2] for chips in recs.values() for c, r in chips.items() if c == crit)
            sp.append((last - first) / 1e6)
            seen = defaultdict(int)
            hid = exp_ = 0.0
            src_layers = {e["lidx"] for e in calls if e["kind"] in ("record_copy", "pack16", "engine_drain")}
            for e in calls:
                ch = e["chips"].get(crit)
                if ch is None:
                    continue
                name = None
                if e["kind"]:
                    name = e["kind"]
                elif "sparse_sdpa" in e["op"] and e["lidx"] in src_layers:
                    name = "sparse_sdpa"
                elif e["sec"] == "attn_hc" and e["lidx"] in src_layers:
                    name = "layer_start"
                if name is None:
                    continue
                if e["kind"] == "engine_region":
                    hid += ch[0]
                if e["kind"] == "engine_drain":
                    exp_ += ch[0]
                if name in ("engine_signal", "engine_ready", "engine_derive"):
                    continue
                k = (e["lidx"], name, seen[(e["lidx"], name)])
                seen[(e["lidx"], name)] += 1
                ev[k]["start"].append((ch[1] - first) / 1e6)
                ev[k]["end"].append((ch[2] - first) / 1e6)
                ev[k]["dur"].append(ch[0] / 1e6)
            hidden.append(hid / 1e6)
            exposed.append(exp_ / 1e6)
        out[s] = {
            "events": {
                f"L{k[0]:02d} {k[1]} #{k[2]}": {kk: statistics.median(v) for kk, v in d.items()}
                | {"n": len(d["start"])}
                for k, d in sorted(ev.items())
            },
            "engine_region_ms": st(hidden),
            "engine_drain_ms": st(exposed),
            "span_ms": st(sp),
        }
    return out


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def stat_cell(t, nd=2):
    return f"{fmt(t['med'], nd)} [{fmt(t['min'], nd)}, {fmt(t['max'], nd)}] IQR {fmt(t['p25'], nd)}-{fmt(t['p75'], nd)}"


def render(an):
    sides = an["summary"]["sides"]
    a, b = sides[0], sides[-1]
    L = []
    for cell, r in an["cells"].items():
        L.append(f"\n### {cell}\n")
        L.append(f"Program-cache entries before / after the measured rounds: {r['program_cache_entries']}\n")
        L.append("| | " + " | ".join(sides) + f" | {b} - {a} (paired) |")
        L.append("|---|" + "---|" * (len(sides) + 1))
        for what in ("walls", "devices"):
            w = r[what]
            L.append(
                f"| {'wall (clean)' if what == 'walls' else 'device'} ms: median [min, max] IQR | "
                + " | ".join(stat_cell(w[s]) for s in sides)
                + f" | {stat_cell(w['paired'])} |"
            )
        L.append(
            f"| difference of medians | | | {fmt(r['walls'][b]['med'] - r['walls'][a]['med'], 2)} wall, "
            f"{fmt(r['devices'][b]['med'] - r['devices'][a]['med'], 3)} device |"
        )
        L.append(
            "| profiled-run wall (host time of the profiler included) | "
            + " | ".join(fmt(r["profiled_walls"][s]["med"], 1) for s in sides)
            + " | |"
        )
        L.append(
            "| launches a chunk (profiled calls) | "
            + " | ".join(fmt(r["launches"][s]["med"], 0) for s in sides)
            + " | |"
        )
        L.append(
            "| host ms in those launches (sum of call host ns, profiled) | "
            + " | ".join(fmt(r["host_total"][s]["med"], 2) for s in sides)
            + " | |"
        )
        L.append("")
        L.append(
            f"Ops whose median differs by more than its own spread (|d| > max IQR of the two sides, >= 5 us), and the "
            f"record copy / 16-bit pack / engine rows (ms a chunk, slowest chip; calls a chunk; host ms a chunk):\n"
        )
        L.append(
            f"| op (section \\| op) | {a} med [IQR] calls host | {b} med [IQR] calls host | d med | paired d med [IQR] |"
        )
        L.append("|---|---|---|---|---|")
        rows = [
            (k, v)
            for k, v in r["ops"].items()
            if v["flag"] or "RECORD COPY" in k or "16-BIT PACK" in k or "gather_engine" in k
        ]
        rows.sort(key=lambda kv: -abs(kv[1]["dmed"]))
        for k, v in rows:
            cells = []
            for s in (a, b):
                x = v[s]
                cells.append(
                    f"{fmt(x['med'])} [{fmt(x['p25'])}-{fmt(x['p75'])}] {x['calls']:g} {fmt(x['host']['med'], 3)}"
                )
            L.append(
                f"| {k}{' **' if v['flag'] else ''} | {cells[0]} | {cells[1]} | {v['dmed']:+.3f} | "
                f"{v['paired']['med']:+.3f} [{v['paired']['p25']:+.3f}, {v['paired']['p75']:+.3f}] |"
            )
        # ledger
        L.append("\nLedger (additive, mean over runs on each run's slowest chip; ms a chunk):\n")
        tA, tB = r["ledger"][a], r["ledger"][b]
        diffs = sorted(
            ((k, v[b]["ledger_mean"] - v[a]["ledger_mean"]) for k, v in r["ops"].items()), key=lambda kv: -abs(kv[1])
        )
        L.append(f"| item | ms |\n|---|---|\n| {a} device total (mean) | {fmt(tA)} |")
        shown = 0.0
        for k, d in diffs[:15]:
            L.append(f"| {k} | {d:+.3f} |")
            shown += d
        rest = sum(d for _, d in diffs[15:])
        L.append(f"| every other op ({len(diffs) - 15} rows) | {rest:+.3f} |")
        L.append(f"| = {b} device total (mean) | {fmt(tB)} (sum check: {fmt(tA + shown + rest)}) |")
        L.append(
            f"| wall difference of means (clean) | {r['walls'][b]['mean'] - r['walls'][a]['mean']:+.3f} "
            f"(device {tB - tA:+.3f}; remainder host / idle {r['walls'][b]['mean'] - r['walls'][a]['mean'] - (tB - tA):+.3f}) |"
        )
    return "\n".join(L)


def render_special(an):
    sides = an["summary"]["sides"]
    L = []
    for cell, r in an["cells"].items():
        L.append(f"\n### {cell}: the record copy, the 16-bit pack, the gather engine (per kind and layer)\n")
        L.append("| side | item | calls | rows a chip | dev ms slowest chip med [IQR] | dev ms median chip | host ms |")
        L.append("|---|---|---|---|---|---|---|")
        for s in sides:
            for k in sorted(r["special"][s]):
                v = r["special"][s][k]
                L.append(
                    f"| {s} | {k} | {v['calls']['med']:g} | {v['rows']['med']:g} | {fmt(v['dev_ms']['med'])} "
                    f"[{fmt(v['dev_ms']['p25'])}-{fmt(v['dev_ms']['p75'])}] | {fmt(v['dev_ms_medchip']['med'])} | "
                    f"{fmt(v['host_ms']['med'])} |"
                )
    return "\n".join(L)


def render_timeline(an, cells=None):
    sides = an["summary"]["sides"]
    L = []
    for cell, r in an["cells"].items():
        if cells and cell not in cells:
            continue
        L.append(f"\n### {cell}: timeline on the critical chip (ms from its first program; median over runs)\n")
        for s in sides:
            t = r["timeline"][s]
            L.append(
                f"{s}: engine region programs {stat_cell(t['engine_region_ms'], 3)} ms a chunk (walk beside compute), "
                f"drains {stat_cell(t['engine_drain_ms'], 3)} ms (exposed), chip span {stat_cell(t['span_ms'], 2)}\n"
            )
        keys = sorted(set().union(*(r["timeline"][s]["events"].keys() for s in sides)))
        L.append("| event | " + " | ".join(f"{s} start / end (dur)" for s in sides) + " |")
        L.append("|---|" + "---|" * len(sides))
        for k in keys:
            cells_ = []
            for s in sides:
                e = r["timeline"][s]["events"].get(k)
                cells_.append("-" if e is None else f"{e['start']:.3f} / {e['end']:.3f} ({e['dur']:.3f})")
            L.append(f"| {k} | " + " | ".join(cells_) + " |")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out")
    ap.add_argument("--json")
    ap.add_argument("--timeline", default="")
    ap.add_argument("--stamps", action="append", default=[], help="a stamps-pass directory (repeatable)")
    x = ap.parse_args()
    an = analyze(x.dir)
    txt = render(an) + "\n" + render_special(an) + "\n" + render_timeline(an, [c for c in x.timeline.split(",") if c])
    keep = lambda n: (
        "layer_start" in n and any(f"L{i:02d}" in n for i in (0, 1, 2, 3, 8, 9, 14, 15))
    ) or any(  # noqa: E731
        t in n
        for t in ("copy", "pack", "drain", "idle", "'attn', 0)", "'dec'", "tails", "score", "sparse_sdpa", "'attn', 2)")
    )
    for sd in x.stamps:
        res = analyze_stamps(sd)
        txt += f"\n\n## stamps: {sd}\n" + render_stamps(res)
        for cell in res:
            for side in res[cell]:
                txt += "\n" + render_stamp_timeline(res, cell, side, keep=keep)
    if x.out:
        open(x.out, "w").write(txt)
    else:
        print(txt)
    if x.json:
        json.dump(an, open(x.json, "w"), indent=1, default=str)


# ------------------------------------------------------------------------------------------------- the stamps pass
def load_stamps(path):
    d = json.load(gzip.open(path, "rt"))
    return d["meta"]["stamps"]


def stamp_run(s):
    """One stamps-pass run -> per chip ms of every stamped event, and the worst chip's timeline."""
    pos = {slot: k for k, slot in enumerate(s["slots"])}
    ghz = float(s["ghz"])
    clk = s["clocks"]
    nchip = len(clk)

    def t(c, slot):
        return (clk[c][pos[slot]] - clk[c][0]) / ghz / 1e6  # ms from the chip's first stamp (clocks differ per chip)

    regions = []
    for reg in s["log"]:
        d = {k: v for k, _, v in reg if k in ("start", "end_own", "end_compute", "end_gather")}
        key = next((lane for k, lane, _ in reg if k == "key"), None)
        if not all(k in d for k in ("start", "end_compute", "end_gather")):
            continue
        regions.append((key, d))
    out = {"chips": nchip}
    per_chip = []
    for c in range(nchip):
        r_ = {"over": 0.0, "compute": 0.0, "drain": 0.0, "copy": 0.0, "pack": 0.0}
        for key, d in regions:
            eo = d.get("end_own", d["end_compute"])
            r_["compute"] += t(c, eo) - t(c, d["start"])
            r_["over"] += max(0.0, t(c, d["end_gather"]) - t(c, d["end_compute"]))
        for s2, a, b in s["drain_log"]:
            r_["drain"] += max(0.0, t(c, b) - t(c, a))
        for name, layer, a, b in s["ev"]:
            if b is None:
                continue
            if name.startswith("record_copy"):
                r_["copy"] += t(c, b) - t(c, a)
            elif name.startswith("pack16"):
                r_["pack"] += t(c, b) - t(c, a)
        per_chip.append(r_)
    w = max(range(nchip), key=lambda c: per_chip[c]["over"] + per_chip[c]["drain"])
    out["worst_chip"] = w
    out["worst"] = per_chip[w]
    out["max"] = {k: max(p[k] for p in per_chip) for k in per_chip[0]}
    # the worst chip's timeline: layer starts, copies / packs, sdpa, regions, drains (ms from the first stamp)
    tl = []
    for name, layer, a, b in s["ev"]:
        tl.append((t(w, a), None if b is None else t(w, b), f"L{layer:02d} {name}" if layer is not None else name))
    for key, d in regions:
        eo = d.get("end_own", d["end_compute"])
        tl.append((t(w, d["start"]), t(w, eo), f"region {key} compute"))
        tl.append((t(w, d["end_compute"]), t(w, d["end_gather"]), f"region {key} engine past compute"))
    kinds = s.get("drain_kinds") or [""] * len(s["drain_log"])
    for (s2, a, b), kd in zip(s["drain_log"], kinds):
        tl.append((t(w, a), t(w, b), f"drain source {s2} {kd}".strip()))
    tl.sort(key=lambda x: x[0])
    out["timeline"] = tl
    out["drains"] = [
        (int(s2), kd, max(t(c, b) - t(c, a) for c in range(nchip))) for (s2, a, b), kd in zip(s["drain_log"], kinds)
    ]
    return out


def analyze_stamps(dirn):
    res = {}
    for p in sorted(glob.glob(os.path.join(dirn, "*_s[0-9][0-9].json.gz"))):
        s = load_stamps(p)
        r = stamp_run(s)
        r["device_ms"], r["wall_ms"] = s["device_ms"], s["wall_ms"]
        res.setdefault(s["cell"], {}).setdefault(s["side"], []).append(r)
    return res


def render_stamps(res):
    L = []
    for cell, sides in res.items():
        L.append(
            f"\n### {cell}: device-clock stamps (ms a chunk; the chip with the most engine exposure, median over runs)\n"
        )
        L.append(
            "| side | runs | region compute spans | engine past compute (exposed in regions) | drains (exposed) | "
            "engine exposed total | record copy | 16-bit pack |"
        )
        L.append("|---|---|---|---|---|---|---|---|")
        for side, runs in sides.items():
            f = lambda k: st([r["worst"][k] for r in runs])  # noqa: E731
            tot = st([r["worst"]["over"] + r["worst"]["drain"] for r in runs])
            L.append(
                f"| {side} | {len(runs)} | {stat_cell(f('compute'), 3)} | {stat_cell(f('over'), 3)} | "
                f"{stat_cell(f('drain'), 3)} | {stat_cell(tot, 3)} | {stat_cell(f('copy'), 3)} | "
                f"{stat_cell(f('pack'), 3)} |"
            )
        for side, runs in sides.items():
            dr = defaultdict(list)
            for r in runs:
                for k, (s2, kd, ms) in enumerate(r["drains"]):
                    dr[(k, s2, kd)].append(ms)
            L.append(
                f"\n{side}: each deadline drain, slowest chip, median [min, max] over runs: "
                + "; ".join(
                    f"#{k} source {s2} {kd}: {statistics.median(v):.3f} [{min(v):.3f}, {max(v):.3f}]"
                    for (k, s2, kd), v in sorted(dr.items())
                )
            )
    return "\n".join(L)


def render_stamp_timeline(res, cell, side, run=None, keep=None):
    """One run's worst-chip timeline (the median-device run when ``run`` is None)."""
    runs = res[cell][side]
    if run is None:  # (the median run by device ms, or by wall when the pass ran without the profiler)
        order = sorted(range(len(runs)), key=lambda k: runs[k]["device_ms"] or runs[k]["wall_ms"])
        run = order[len(order) // 2]
    r = runs[run]
    dev = "-" if r["device_ms"] is None else f"{r['device_ms']:.2f}"
    L = [f"\n{cell} {side}, run s{run:02d} (device {dev} ms, wall {r['wall_ms']:.2f} ms), chip {r['worst_chip']}:\n"]
    L.append("| ms start | ms end | dur | event |\n|---|---|---|---|")
    for a, b, name in r["timeline"]:
        if keep is not None and not keep(name):
            continue
        L.append(f"| {a:.3f} | {'' if b is None else f'{b:.3f}'} | {'' if b is None else f'{b - a:.3f}'} | {name} |")
    return "\n".join(L)


if __name__ == "__main__":
    main()


def render_touched(an, min_ms=0.004):
    """Every op that exists on one side only (the format's own ops) or whose median differs beyond its spread, with
    calls, ms a call, ms a chunk (median [IQR]) and host ms a chunk, per side and cell."""
    sides = an["summary"]["sides"]
    a, b = sides[0], sides[-1]
    L = []
    for cell, r in an["cells"].items():
        L.append(f"\n#### {cell}\n")
        L.append(f"| op (section \\| op shape) | side | calls | ms a call | ms a chunk med [IQR] | host ms a chunk |")
        L.append("|---|---|---|---|---|---|")
        rows = []
        for k, v in r["ops"].items():
            only = (v[a]["med"] == 0.0) != (v[b]["med"] == 0.0)
            if (only or v["flag"]) and max(v[a]["med"], v[b]["med"]) >= min_ms:
                rows.append((k, v))
        rows.sort(key=lambda kv: (kv[0].split(" | ")[0], -max(kv[1][a]["med"], kv[1][b]["med"])))
        for k, v in rows:
            for s in (a, b):
                x = v[s]
                if x["med"] == 0.0 and x["calls"] == 0:
                    continue
                per = x["med"] / x["calls"] if x["calls"] else 0.0
                L.append(
                    f"| {k}{' **' if v['flag'] and not ((v[a]['med'] == 0.0) != (v[b]['med'] == 0.0)) else ''} | {s} | "
                    f"{x['calls']:g} | {per:.4f} | {x['med']:.3f} [{x['p25']:.3f}-{x['p75']:.3f}] | {x['host']['med']:.3f} |"
                )
        tot = {s: sum(v[s]["med"] for _, v in rows) for s in (a, b)}
        L.append(f"| sum of the rows above (medians) | | | | {a} {tot[a]:.3f} / {b} {tot[b]:.3f} | |")
    return "\n".join(L)
