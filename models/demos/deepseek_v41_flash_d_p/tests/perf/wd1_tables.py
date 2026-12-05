# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""WD.1 (host only): tables of tests/perf/test_wd1_chunk_time.py's records (json.gz).

Per cell (case|kind|history):
- the ladder's numbers again: wall (plain median), device = Σ program spans on the slowest chip (testing/profiler's
  kernel sum, ladder_common._device), exposed = wall - device;
- the stamped timeline (clean instrumented runs, median per interval; device clock, chip with the latest "end" stamp):
  prologue (begin -> embed), each layer (L<k> -> L<k+1>, the last -> "end"), the end (end stamp -> the host's sync
  return); per interval the device union-busy from the real-time profiled run on the same chip (programs whose start
  lies in the interval, concurrent programs counted once), idle = elapsed - busy, the device's lag behind the host at
  the interval's start / end (stamp time - host enqueue time, both from the begin stamp: ~0 = the device waited for
  the host there), the host ms of the interval (stamp enqueue to stamp enqueue);
- the double count: Σ spans - union busy (programs running concurrently on the gather sub-device, K-83);
- the per-op rows (real-time profiled run): per (phase, op, shape) the calls, ms on the ladder's slowest chip, the
  largest core count of any of its programs, ms a call.

    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd1_tables <wd1.json.gz> [ops CELL]
"""

from __future__ import annotations

import gzip
import json
import re
import statistics
import sys
from collections import defaultdict

LAG_IDLE_MS = 0.05  # (a stamp executed within this of its enqueue: the device was waiting for the host)


def load(path: str) -> dict:
    with gzip.open(path, "rt") as f:
        return json.load(f)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else 0.0


def _phase(key) -> str:
    from models.demos.common.bringup.testing import profiler

    return re.sub(r"[^A-Za-z0-9]+", "_", profiler.phase_of(key)) if key else "(none)"


def _chip_of(prof: dict, ndev: int):
    d2c = {int(k): int(v) for k, v in prof["dev_to_chip"].items()}
    return lambda d: d2c.get(int(d), int(d))


def _intervals(names: list) -> list:
    """Stamp-name intervals in order: (label, start name, end name)."""
    out = []
    for a, b in zip(names, names[1:]):
        out.append((("prologue" if a == "begin" else a), a, b))
    return out


def _stamp_ms(run: dict, ghz: float) -> tuple[list, list]:
    """[chip][stamp] ms from the begin stamp; [stamp] host enqueue ms from the begin stamp's enqueue."""
    names = [s[0] for s in run["stamps"]]
    b = names.index("begin")
    dev = [[(c[i] - c[b]) / ghz / 1e6 for i in range(len(names))] for c in run["clk"]]
    host = [s[1] - run["stamps"][b][1] for s in run["stamps"]]
    return dev, host


def _rt_chip(prof: dict) -> dict:
    """chip -> sorted [(start, end, id, cores)] (ns) of the profiled run."""
    to_chip = _chip_of(prof, 32)
    out = defaultdict(list)
    for rid, d, cores, st, en in prof["recs"]:
        out[to_chip(d)].append((st, en, rid, cores))
    for v in out.values():
        v.sort()
    return out


def _union(progs: list) -> float:
    busy, end = 0.0, None
    for st, en, *_ in progs:
        if end is None or st >= end:
            busy += en - st
            end = en
        elif en > end:
            busy += en - end
            end = en
    return busy


def rt_intervals(prof: dict) -> dict:
    """Per chip: {"sum", "union", "first", "last", per interval label: (busy union, Σ spans, programs, gaps list)};
    intervals delimited by the stamp programs' starts (each stamp's op id)."""
    names = [s[0] for s in prof["stamps"]]
    sid = {s[3]: s[0] for s in prof["stamps"]}  # (a stamp's program id: the id before its call)
    per = _rt_chip(prof)
    out = {}
    for c, progs in per.items():
        bounds = {}
        for st, en, rid, _ in progs:
            if rid in sid:
                bounds[sid[rid]] = st
        if "begin" not in bounds:
            continue
        order = [n for n in names if n in bounds]
        cuts = [bounds[n] for n in order]
        res = {"sum": sum(en - st for st, en, *_ in progs), "union": _union(progs)}
        res["first"], res["last"] = progs[0][0], max(en for _, en, *_ in progs)
        res["begin"] = bounds["begin"]
        iv = defaultdict(list)
        for p in progs:
            k = 0
            while k + 1 < len(cuts) and p[0] >= cuts[k + 1]:
                k += 1
            lab = order[k] if p[0] >= cuts[0] else "before"
            iv["prologue" if lab == "begin" else lab].append(p)
        res["iv"] = {}
        for lab, ps in iv.items():
            gaps, end = [], None
            for st, en, *_ in ps:
                if end is not None and st > end:
                    gaps.append(st - end)
                end = en if end is None else max(end, en)
            res["iv"][lab] = (_union(ps), sum(en - st for st, en, *_ in ps), len(ps), gaps)
        res["bounds"] = {n: bounds[n] for n in order}
        out[c] = res
    return out


def split(cell: dict, ghz: float, chip: str = "ladder") -> dict:
    """The cell's wall split (module docstring) on the ladder's chip (``chip`` "ladder": the largest Σ program spans
    over every rt run, the ladder's device ms) or the chip with the latest end stamp ("crit")."""
    inst, profs = cell["inst"], cell["prof"]
    names = [s[0] for s in inst[0]["stamps"]]
    ivs = _intervals(names)
    # the critical chip: the latest end stamp (median over the runs)
    devs = [_stamp_ms(r, ghz) for r in inst]
    nchip = len(devs[0][0])
    e = names.index("end")
    crit = max(range(nchip), key=lambda c: med([d[0][c][e] for d in devs]))
    rts = [rt_intervals(p) for p in (cell.get("rtl") or []) + profs]  # (busy: every rt run, median)
    if chip == "ladder" and rts:
        crit = max(rts[0], key=lambda c: med([r[c]["sum"] for r in rts if c in r]))
    rtl_dev = [_stamp_ms(p, ghz) for p in (cell.get("rtl") or [])]
    allsum = {c: med([r[c]["sum"] / 1e6 for r in rts if c in r]) for c in (rts[0] if rts else {})}
    ladder = med([p["device_ladder"] for p in profs])
    slow = None
    if rts:
        slow = max(rts[0], key=lambda c: rts[0][c]["sum"])
    rows = []
    for lab, a, b in ivs:
        ia, ib = names.index(a), names.index(b)
        el = med([d[0][crit][ib] - d[0][crit][ia] for d in devs])
        host = med([d[1][ib] - d[1][ia] for d in devs])
        lag_a = med([d[0][crit][ia] - d[1][ia] for d in devs])
        lag_b = med([d[0][crit][ib] - d[1][ib] for d in devs])
        busy = med([r[crit]["iv"].get(lab, (0.0,))[0] / 1e6 for r in rts if crit in r])
        ssum = med([r[crit]["iv"].get(lab, (0.0, 0.0))[1] / 1e6 for r in rts if crit in r])
        nprog = med([r[crit]["iv"].get(lab, (0, 0, 0))[2] for r in rts if crit in r])
        gaps = [g for r in rts[: len(rtl_dev)] if crit in r for g in r[crit]["iv"].get(lab, (0, 0, 0, []))[3]]
        bmax = med([max(v["iv"].get(lab, (0.0,))[0] for v in r.values()) / 1e6 for r in rts])
        # (the light rt runs' own lag at the interval's ends: the device had a backlog throughout -> device-side gaps)
        rl_in = med([d[0][crit][ia] - d[1][ia] for d in rtl_dev]) if rtl_dev else None
        rl_out = med([d[0][crit][ib] - d[1][ib] for d in rtl_dev]) if rtl_dev else None
        rt_el = med(
            [
                (r[crit]["bounds"][b] - r[crit]["bounds"][a]) / 1e6
                for r in rts
                if crit in r and a in r[crit]["bounds"] and b in r[crit]["bounds"]
            ]
        )
        rows.append(
            dict(
                iv=lab,
                elapsed=el,
                busy=busy,
                spans=ssum,
                idle=el - busy,
                host=host,
                lag_in=lag_a,
                lag_out=lag_b,
                progs=nprog,
                rt_elapsed=rt_el,
                busy_max=bmax,
                rt_gaps=len(gaps) / max(1, len(rtl_dev)),
                rt_gap_med_us=med(gaps) / 1e3 if gaps else 0.0,
                rt_gap_sum=sum(gaps) / 1e6 / max(1, len(rtl_dev)),
                rt_lag_in=rl_in,
                rt_lag_out=rl_out,
            )
        )
    wall_inst = med([r["wall"] for r in inst])
    end_ms = med([r["wall"] - d[0][crit][e] for r, d in zip(inst, devs)])
    lag_end = med([d[0][crit][e] - d[1][e] for d in devs])
    host_enq = med([r["host"] for r in inst])
    r0 = rts[0][crit] if rts and crit in rts[0] else None
    rs = rts[0][slow] if rts and slow in rts[0] else None
    return dict(
        crit=crit,
        slow=slow,
        plain=med(cell["plain"]),
        plain_host=med(cell["plain_host"]),
        plain_runs=cell["plain"],
        inst=wall_inst,
        inst_host=host_enq,
        ladder=ladder,
        rows=rows,
        end=end_ms,
        lag_end=lag_end,
        crit_sum=(r0["sum"] / 1e6) if r0 else None,
        crit_union=(r0["union"] / 1e6) if r0 else None,
        slow_sum=(rs["sum"] / 1e6) if rs else None,
        slow_union=(rs["union"] / 1e6) if rs else None,
        prof_wall=med([p["wall"] for p in profs]),
        builds=cell.get("builds"),
        stamps_end=med([d[0][crit][e] for d in devs]),
        chip_sums=allsum,
        crit_busy=med([r[crit]["union"] / 1e6 for r in rts if crit in r]),
        crit_sum_med=med([r[crit]["sum"] / 1e6 for r in rts if crit in r]),
    )


def marks(cell: dict) -> dict:
    """Host ms per Tracker segment (base name; ``L<k>`` = the layer's own launches), median over the instrumented
    runs, summed over its occurrences in a run."""
    acc = defaultdict(list)
    for run in cell["inst"]:
        per = defaultdict(float)
        rows = run["marks"]
        for (a, ta, _), (_, tb, _) in zip(rows, rows[1:]):
            per[a.split("#")[0]] += tb - ta
        for k, v in per.items():
            acc[k].append(v)
    n = len(cell["inst"])
    return {k: med(v + [0.0] * (n - len(v))) for k, v in acc.items()}


def ops(cell: dict, prof_i: int = 0) -> list:
    """Per (phase, op, shape) on the ladder's slowest chip: [phase, op, shape, calls, ms, max cores, progs]."""
    prof = cell["prof"][prof_i]
    per = _rt_chip(prof)
    slow = max(per, key=lambda c: sum(en - st for st, en, *_ in per[c]))
    by_id = {}
    for st, en, rid, cores in per[slow]:
        by_id.setdefault(rid, []).append((st, en, cores))
    allc = defaultdict(int)
    to_chip = _chip_of(prof, 32)
    for rid, d, cores, *_ in prof["recs"]:
        allc[rid] = max(allc[rid], cores)
    stamp_ids = {s[3] for s in prof["stamps"]}
    agg = defaultdict(lambda: [0, 0.0, 0, 0])
    for op, shape, key, layer, ids, host_us in prof["calls"]:
        a, b = ids
        if any(a <= s < b for s in stamp_ids) and op and "chunk_program" in op and b - a == 1:
            continue
        ms = sum(en - st for i in range(a, b) for st, en, _ in by_id.get(i, ())) / 1e6
        cores = max([allc.get(i, 0) for i in range(a, b)] or [0])
        k = (_phase(key), op, shape)
        g = agg[k]
        g[0] += 1
        g[1] += ms
        g[2] = max(g[2], cores)
        g[3] += b - a
    del to_chip
    return sorted(([*k, *v] for k, v in agg.items()), key=lambda r: -r[4])


def fine(cell: dict, ghz: float, crit: int) -> list:
    """The fine runs: per consecutive stamp pair (name -> next name) the device elapsed, host span and the device's
    lag at its start, chip ``crit``, median over the runs (stamps matched by name and occurrence)."""
    acc = defaultdict(lambda: [[], [], [], None])
    order = []
    for run in cell.get("fine") or []:
        dev, host = _stamp_ms(run, ghz)
        names = [s[0] for s in run["stamps"]]
        seen = defaultdict(int)
        keys = []
        for n in names:
            keys.append(f"{n}#{seen[n]}")
            seen[n] += 1
        for i in range(len(names) - 1):
            k = (keys[i], keys[i + 1])
            if k not in acc:
                order.append(k)
            a = acc[k]
            a[0].append(dev[crit][i + 1] - dev[crit][i])
            a[1].append(host[i + 1] - host[i])
            a[2].append(dev[crit][i] - host[i])
    return [(a, b, med(acc[(a, b)][0]), med(acc[(a, b)][1]), med(acc[(a, b)][2])) for a, b in order]


def call_layers(prof: dict) -> list:
    """Each call's interval label (prologue / embed / L<k> / end) by its first op id against the stamps' ids."""
    import bisect

    st = sorted((s[3], s[0]) for s in prof["stamps"])
    ids = [a for a, _ in st]
    out = []
    for c in prof["calls"]:
        k = bisect.bisect_right(ids, c[4][0]) - 1
        lab = st[k][1] if k >= 0 else "before"
        out.append("prologue" if lab == "begin" else lab)
    return out


def host_by_section(prof: dict, layers: set | None = None) -> dict:
    """(interval, section, op) -> [calls, host us] of a profiled run (its host times carry the op patching)."""
    out = defaultdict(lambda: [0, 0.0])
    for lab, c in zip(call_layers(prof), prof["calls"]):
        if layers is not None and lab not in layers:
            continue
        k = (lab, c[2], c[0])
        out[k][0] += 1
        out[k][1] += c[5]
    return out


def fine_sections(cell: dict, ghz: float, chip: int) -> dict:
    """(layer, section) -> [device elapsed, host ms, device busy, min lag]: the fine runs' stamp intervals summed per
    (layer, section) (median over the runs) against the profiled run's busy of that layer's calls of the section on
    ``chip`` (call layer by the stamps' op ids, section by the call's profiler key)."""
    el, ho, lg = defaultdict(list), defaultdict(list), defaultdict(list)
    for run in cell.get("fine") or []:
        dev, host = _stamp_ms(run, ghz)
        names = [s[0] for s in run["stamps"]]
        e, h, lmin = defaultdict(float), defaultdict(float), {}
        for i in range(len(names) - 1):
            n = names[i]
            if ":" not in n:
                continue
            lay, sec = n.split(":", 1)
            k = (lay, re.sub(r"^L\d+\.", "", sec))
            e[k] += dev[chip][i + 1] - dev[chip][i]
            h[k] += host[i + 1] - host[i]
            lmin[k] = min(lmin.get(k, 1e9), dev[chip][i] - host[i])
        for k in e:
            el[k].append(e[k])
            ho[k].append(h[k])
            lg[k].append(lmin[k])
    prof = cell["prof"][0]
    per = _rt_chip(prof)
    by_id = defaultdict(float)
    for st, en, rid, _ in per.get(chip, []):
        by_id[rid] += en - st
    busy = defaultdict(float)
    for lab, c in zip(call_layers(prof), prof["calls"]):
        a, b = c[4]
        busy[(lab, c[2] or "")] += sum(by_id.get(i, 0.0) for i in range(a, b)) / 1e6
    return {k: [med(el[k]), med(ho[k]), busy.get(k, 0.0), med(lg[k])] for k in el}


def _f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def print_cell(key: str, s: dict) -> None:
    print(f"\n### {key}\n")
    print(
        f"plain wall {_f(s['plain'],1)} (runs {s['plain_runs']}), host enqueue {_f(s['plain_host'],1)}; instrumented "
        f"{_f(s['inst'],1)}; ladder device (Σ spans, slowest chip {s['slow']}) {_f(s['ladder'])}; exposed "
        f"{_f(s['plain'] - s['ladder'],1)}; crit chip {s['crit']}: Σ spans {_f(s['crit_sum'])} union "
        f"{_f(s['crit_union'])}; slowest chip union {_f(s['slow_union'])}; stamped begin->end {_f(s['stamps_end'])}; "
        f"end (end stamp -> sync return) {_f(s['end'])}; device lag at end {_f(s['lag_end'])}; builds {s['builds']}"
    )
    print(
        "\n| interval | elapsed | busy | idle | host | lag in | lag out | progs | rt elapsed | rt gaps ms | rt gap med us "
        "| rt lag in / out |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in s["rows"]:
        print(
            f"| {r['iv']} | {_f(r['elapsed'])} | {_f(r['busy'])} | {_f(r['idle'])} | {_f(r['host'])} | "
            f"{_f(r['lag_in'])} | {_f(r['lag_out'])} | {r['progs']:.0f} | {_f(r['rt_elapsed'])} | "
            f"{_f(r['rt_gap_sum'])} | {_f(r['rt_gap_med_us'],1)} | {_f(r['rt_lag_in'])} / {_f(r['rt_lag_out'])} |"
        )


def main(argv):
    d = load(argv[0])
    ghz = d["meta"]["ghz"]
    if len(argv) > 2 and argv[1] == "ops":
        for r in ops(d[argv[2]])[: int(argv[3]) if len(argv) > 3 else 80]:
            print(" | ".join(str(round(x, 4)) if isinstance(x, float) else str(x) for x in r))
        return
    for key, cell in d.items():
        if key == "meta" or not isinstance(cell, dict) or "inst" not in cell:
            continue
        sp = split(cell, ghz)
        print_cell(key, sp)
        if len(argv) > 1 and argv[1] == "fine" and cell.get("fine"):
            print("\n| from | to | device ms | host ms | lag at start |")
            print("|---|---|---|---|---|")
            for a, b, dv, hs, lg in fine(cell, ghz, sp["crit"]):
                print(f"| {a} | {b} | {dv:.3f} | {hs:.3f} | {lg:.3f} |")


if __name__ == "__main__":
    main(sys.argv[1:])
