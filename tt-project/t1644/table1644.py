#!/usr/bin/env python3
"""Task 1644: the per-seed table of the four first + last cells (table floor ON against OFF), seeds 44, 42 and 43.

A seeded version of tt-project/t1622/table1622.py. Its row parser (qual, find), row lists (SHORT, BESIDE, FIRST),
marks (cellfmt) and VBench reader are imported from that file, not copied. Like table1622.py this script judges
nothing itself: every in / tol / OUT mark is the verdict column of a QUAL-<cell>.txt (qual1622.sh for seed 44,
qual1644.sh for seeds 42 and 43; same tools, same rule file), and the limit shown is that table's "line" column.
Each row is read per seed. No row is judged on a mean of seeds; means stand apart, labelled "mean, not judged".
An input that is not there (renders still running) prints "not there yet"; a missing file never stops the script.

  python3 -I table1644.py [--out PATH]      plain text to stdout, and to PATH when given
"""
import argparse
import datetime
import importlib.util
import json
import os
import re
import sys
import textwrap
import zoneinfo

sys.dont_write_bytecode = True  # importing table1622.py must leave no __pycache__ in tt-project/t1622

HERE = os.path.dirname(os.path.abspath(__file__))
T1622 = os.path.normpath(os.path.join(HERE, "..", "t1622", "table1622.py"))
_spec = importlib.util.spec_from_file_location("table1622", T1622)
t = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(t)

SEEDS = (44, 42, 43)  # 44: task 1622's clips and tables; 42, 43: task 1644
CELLS = ["fl10-768x1344", "fl15-768x1344", "fl10-1536x672", "fl15-1536x672"]  # task 1644's render order
ARMS = ("off", "on")
PAIRS = t.PAIRS  # the people's folder; seeds 42 and 43 in PAIRS/s<seed>/
DATA = "/home/smarton/fasth3/data"
POST = f"{DATA}/t1644/post"  # vb/<cell>-s<seed>-<arm>.log, quick/<cell>/quick.json, quickraw/<cell>/quick.json
VBDIMS = ("subject_consistency", "background_consistency", "imaging_quality")
JUDGED = ("HOLD", "TOLERATED MISS", "MISS")
NTY = "not there yet"
WIDTH = 150


def qual_path(cell, seed):
    return f"{PAIRS}/QUAL-{cell}.txt" if seed == 44 else f"{PAIRS}/s{seed}/QUAL-{cell}.txt"


def qual(cell, seed):
    """table1622.qual on this seed's QUAL table, each row with its 'line' column added; None when the table is not there."""
    path = qual_path(cell, seed)
    keep = t.PAIRS
    t.PAIRS = os.path.dirname(path)
    try:
        rows = t.qual(cell)
        for line in open(path):  # the same split as table1622.qual: the line column is the first field after the numbers
            f = re.split(r"\s{2,}", line.strip())
            k = 1
            while k < len(f) and t.NUM.match(f[k]):
                k += 1
            if f[0] in rows:
                rows[f[0]]["line"] = f[k] if k < len(f) else ""
        return rows
    except OSError:
        return None
    finally:
        t.PAIRS = keep


def clipjson(cell, seed, arm):
    task = "t1622" if seed == 44 else "t1644"
    lab = f"flash{arm}-{task}-{cell}"
    size = cell.split("-", 1)[1]
    try:
        return json.load(open(f"{DATA}/{task}/out/{lab}/{lab}-ex4s-z{size}-n{t.FRAMES[cell[:4]]}-f6-e-s{seed}.json"))
    except (OSError, ValueError):
        return None


def vbench(cell, seed, arm):
    """table1622.vbench on this seed's log: the dict of its 'VB {json}' line, {} when the log has none yet, None when no log."""
    keep = t.VB
    if seed != 44:
        t.VB = f"{POST}/vb"
    try:
        return t.vbench(cell if seed == 44 else f"{cell}-s{seed}", arm)
    except (OSError, ValueError):
        return None
    finally:
        t.VB = keep


def quick(cell):
    """quick1644.py's rows by 's<seed>-<arm>': the raw-export basis where it has the clip, else the driver-mp4 basis."""
    out = {}
    for folder in ("quick", "quickraw"):  # quickraw second: it wins
        try:
            j = json.load(open(f"{POST}/{folder}/{cell}/quick.json"))
        except (OSError, ValueError):
            continue
        for key, r in (j.get("clips") or {}).items():
            out[key] = dict(r, basis=j.get("basis", "?"))
    return out


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def fnum(x, spec):
    return format(x, spec) if isinstance(x, (int, float)) and not isinstance(x, bool) else "n/a"


def mean(xs):
    return sum(xs) / len(xs)


def noise12(j):
    ns = j.get("noise_sha256")
    ns = ns.get("video") if isinstance(ns, dict) else ns
    return str(ns)[:12] if ns else ""


def valid_block(w, cell, C, Q):
    on_want, off_want = t.RUNG[cell[:4]]
    w("1. VALID (clip json: each arm's rung is the one asked and the only one seen; start noise equal across arms)")
    w(f"   {'seed':<6}{'OFF rung asked / got / seen':<34}{'ON rung asked / got / seen':<34}{'start noise OFF / ON (video, 12)':<36}"
      f"{'valid':<7}QUAL valid rows")
    for s in SEEDS:
        parts, oks = [], []
        for arm, want in (("off", off_want), ("on", on_want)):
            j = C[s][arm]
            if j is None:
                parts.append(NTY)
                oks.append(None)
                continue
            ok = j.get("bucket") == want and list(j.get("buckets_seen") or []) == [want]
            parts.append(f"{want} / {j.get('bucket')} / {j.get('buckets_seen')} {'ok' if ok else 'NOT OK'}")
            oks.append(ok)
        if None in oks:
            noise, val = NTY, "-"
        else:
            a, b = noise12(C[s]["off"]), noise12(C[s]["on"])
            same = bool(a) and a == b
            noise = f"{a or 'none'} / {b or 'none'} {'equal' if same else 'NOT EQUAL'}"
            val = "yes" if same and all(oks) else "NO"
        if Q[s] is None:
            q = NTY
        else:
            q = ", ".join(f"{name} {(t.find(Q[s], 'valid: ' + key) or {}).get('verdict', 'not in the table')}"
                          for name, key in (("rung", "rung"), ("noise", "start noise")))
        w(f"   {'s%d' % s:<6}{parts[0]:<34}{parts[1]:<34}{noise:<36}{val:<7}{q}")


def lines_block(w, cell, Q):
    have = [s for s in SEEDS if Q[s] is not None]
    w("2. THE WRITTEN LINES, PER SEED (OFF/ON and the QUAL table's verdict: in = HOLD, tol = TOLERATED MISS, OUT = MISS;")
    w("   last column: MISS count / seeds that have a judged row, tolerated misses apart)")
    w(f"   {'row':<32}{'limit (the QUAL line column)':<40}" + "".join(f"{'s%d OFF/ON' % s:<20}" for s in SEEDS) + "misses")
    differ = []
    for key, short in t.SHORT:
        rs = {s: t.find(Q[s], key) for s in have}
        cells = [t.cellfmt(rs[s]) if s in rs else NTY for s in SEEDS]
        lims = list(dict.fromkeys(r["line"] for r in rs.values() if r and r.get("line")))
        if len(lims) > 1:
            differ.append(f"{short}: " + " | ".join(lims))
        lim = (lims[0] + (" (*)" if len(lims) > 1 else "")) if lims else ("-" if have else NTY)
        verd = [rs[s]["verdict"] for s in have if rs[s] and rs[s]["verdict"] in JUDGED]
        nm, nt = verd.count("MISS"), verd.count("TOLERATED MISS")
        last = (f"{nm}/{len(verd)}" + (f" +{nt} tol" if nt else "")) if verd else "-"
        w(f"   {short:<32}{lim:<40}" + "".join(f"{c:<20}" for c in cells) + last)
    for d in differ:
        w(f"   (*) the line column differs between the seeds' QUAL tables: {d}", wrap=6)
    counts = []
    for s in SEEDS:
        if Q[s] is None:
            counts.append(f"s{s} {NTY}")
            continue
        rows = [r for n, r in Q[s].items() if r["verdict"] in JUDGED and not n.startswith("valid")]  # as table1622 counts
        nm = sum(r["verdict"] == "MISS" for r in rows)
        nt = sum(r["verdict"] == "TOLERATED MISS" for r in rows)
        counts.append(f"s{s} {len(rows)} judged: {len(rows) - nm - nt} in, {nt} tol, {nm} OUT")
    w("   judged rows of each QUAL table:  " + "   ".join(counts))
    w("   mean of the seeds that have the row, OFF/ON: mean, not judged (shown from 2 seeds up):")
    shown = False
    for key, short in t.SHORT:
        off, on, first = [], [], None
        for s in have:
            v = (t.find(Q[s], key) or {}).get("v") or []
            a, b = num(v[0]) if v else None, num(v[1]) if len(v) >= 2 else None
            if a is None or (len(v) >= 2 and b is None):
                continue
            first = first or v[0]
            off.append(a)
            if len(v) >= 2:
                on.append(b)
        if len(off) < 2:
            continue
        nd = len(first.split(".")[1]) if "." in first else 0
        body = f"{mean(off):.{nd}f}" + (f"/{mean(on):.{nd}f}" if len(on) == len(off) else "")
        w(f"     {short:<32}{body:<20}mean, not judged ({len(off)} seeds)")
        shown = True
    if not shown:
        w("     no row has 2 seeds yet")
    w("   beside the rows (no line of their own, not judged; first pass = ON against OFF):")
    for key, short in t.BESIDE:
        w(f"   {short:<72}" + "".join(f"{(t.cellfmt(t.find(Q[s], key)) if Q[s] is not None else NTY):<20}" for s in SEEDS))
    for key, short in t.FIRST:
        cells = []
        for s in SEEDS:
            r = t.find(Q[s], key) if Q[s] is not None else None
            cells.append(NTY if Q[s] is None else "n/a" if not (r and r["v"]) else r["v"][1] if len(r["v"]) == 3 else r["v"][0])
        w(f"   {'first pass: ' + short:<72}" + "".join(f"{c:<20}" for c in cells))
    w("   how far outside, as the QUAL tables print it:")
    shown = False
    for s in have:
        for n, r in Q[s].items():
            if r["verdict"] in ("MISS", "TOLERATED MISS"):
                word = "OUT" if r["verdict"] == "MISS" else "tol"
                w(f"     s{s} {word} {n}: {'/'.join(r['v'][:2])}  {r['note']}", wrap=13)
                shown = True
    if not shown:
        w("     no row outside its line in the tables that are there" if have else f"     {NTY}")


def seconds_block(w, cell, C):
    w("3. SECONDS A CALL (clip json call_s; load1 = the 1-minute host load in the clip json; a forward = (end of the last")
    w("   forward - end of the first) / (forwards - 1), as table1622.py)")
    w(f"   {'seed':<6}{'OFF call s (load1)':<21}{'ON call s (load1)':<21}{'ON - OFF s':<12}{'a forward OFF / ON s (ON - OFF)':<34}job OFF / ON")
    dcall, dfwd = [], []
    for s in SEEDS:
        cols, call, fwd, jobs = [], {}, {}, []
        for arm in ARMS:
            j = C[s][arm]
            if j is None:
                cols.append(NTY)
                jobs.append("-")
                continue
            st = j.get("step_t") or []
            call[arm] = j.get("call_s")
            fwd[arm] = (st[-1] - st[0]) / (len(st) - 1) if len(st) > 1 else None
            cols.append(f"{fnum(call[arm], '.3f')} ({fnum((j.get('host') or {}).get('load1'), '.1f')})")
            jobs.append(str(j.get("job")))
        both = len(call) == 2 and None not in call.values()
        d = f"{call['on'] - call['off']:+.3f}" if both else "-"
        if both:
            dcall.append(call["on"] - call["off"])
        if len(fwd) == 2 and None not in fwd.values():
            f = f"{fwd['off']:.3f} / {fwd['on']:.3f} ({fwd['on'] - fwd['off']:+.3f})"
            dfwd.append(fwd["on"] - fwd["off"])
        else:
            f = "-"
        w(f"   {'s%d' % s:<6}{cols[0]:<21}{cols[1]:<21}{d:<12}{f:<34}{' / '.join(jobs)}")
    if len(dcall) >= 2:
        w(f"   mean, not judged ({len(dcall)} seeds): ON - OFF call {mean(dcall):+.3f} s"
          + (f", a forward {mean(dfwd):+.3f} s" if len(dfwd) == len(dcall) else ""))


def quick_block(w, cell, K):
    last = t.FRAMES[cell[:4]] - 1
    at = [0, 60, 120, 240, last]
    w("4. QUICK READ (quick1644.py quick.json, not rule-file rows; basis raw = the raw exports, mp4 = the driver mp4s;")
    w("   raw is taken where it is there; luma = mean Y at that frame)")
    w(f"   {'seed':<6}{'arm':<5}{'basis':<7}{'kept_50':>8}{'kept_100':>9}{'kept_min':>9}   "
      + "".join(f"{'luma f%d' % i if i == 0 else 'f%d' % i:>9}" for i in at) + "  (last frame)")
    for s in SEEDS:
        for arm in ARMS:
            r = K.get(f"s{s}-{arm}")
            if not r:
                w(f"   {'s%d' % s:<6}{arm.upper():<5}{NTY}")
                continue
            luma = r.get("luma") or {}
            w(f"   {'s%d' % s:<6}{arm.upper():<5}{r['basis']:<7}{fnum(r.get('kept_50'), '.3f'):>8}{fnum(r.get('kept_100'), '.3f'):>9}"
              f"{fnum(r.get('kept_min'), '.3f'):>9}   " + "".join(f"{fnum(luma.get(str(i)), '.1f'):>9}" for i in at))


def vbench_block(w, cell):
    w("5. VBENCH (fasth3-score logs; OFF/ON (ON - OFF) per seed)")
    w(f"   {'seed':<6}" + "".join(f"{d:<28}" for d in VBDIMS))
    offs, ons = {d: [] for d in VBDIMS}, {d: [] for d in VBDIMS}
    for s in SEEDS:
        v = {arm: vbench(cell, s, arm) for arm in ARMS}
        if v["off"] is None and v["on"] is None:
            w(f"   {'s%d' % s:<6}{NTY}")
            continue
        cells = []
        for d in VBDIMS:
            o, n = ((v[arm] or {}).get(d) for arm in ARMS)
            if isinstance(o, float) and isinstance(n, float):
                cells.append(f"{o:.4f}/{n:.4f} ({n - o:+.4f})")
                offs[d].append(o)
                ons[d].append(n)
            else:
                cells.append("/".join(fnum(x, ".4f") if x is not None else "-" for x in (o, n)))
        note = "; ".join(f"{arm.upper()} log {NTY}" if v[arm] is None else f"{arm.upper()} log has no VB line yet"
                         for arm in ARMS if not v[arm])
        w(f"   {'s%d' % s:<6}" + "".join(f"{c:<28}" for c in cells) + note)
    if all(len(offs[d]) >= 2 for d in VBDIMS):
        w(f"   {'mean':<6}" + "".join(f"{'%.4f/%.4f (%+.4f)' % (mean(offs[d]), mean(ons[d]), mean(ons[d]) - mean(offs[d])):<28}"
                                  for d in VBDIMS) + f"mean, not judged ({len(offs[VBDIMS[0]])} seeds)")


def build():
    L = []

    def w(line, wrap=None):
        if wrap is not None and len(line) > WIDTH:
            L.extend(textwrap.wrap(line, WIDTH, subsequent_indent=" " * wrap))
        else:
            L.append(line.rstrip())

    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Toronto"))
    w("FLASH FIRST + LAST, TABLE-FLOOR RUNG ON AGAINST OFF AT FOUR SHAPES: ROWS PER SEED (44, 42, 43)")
    w(f"Task 1644 (seed 44 = task 1622's clips and tables). Written {now:%Y-%m-%d %H:%M} EST by tt-project/t1644/table1644.py.")
    w("ON = as served (10 s rung 77824, 15 s 113664). OFF = MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load (82688, 120320).")
    w("Marks and limits are read from each seed's QUAL-<shape>.txt (qual1622.sh for seed 44, qual1644.sh for 42 and 43; rule")
    w("tt-project/t1622/RULE-add-1622.txt and its addendum) with table1622.py's own parser, row list and marks.")
    w("Every row is judged on one seed alone. No mean is judged: a mean stands only in a line labelled 'mean, not judged'.")
    w(f"'{NTY}' = that input file is not on this box yet.")
    for cell in CELLS:
        size = cell.split("-")[1]
        on, off = t.RUNG[cell[:4]]
        Q = {s: qual(cell, s) for s in SEEDS}
        C = {s: {arm: clipjson(cell, s, arm) for arm in ARMS} for s in SEEDS}
        w("")
        w("=" * 110)
        w(f"{cell}: {size}, {t.FRAMES[cell[:4]]} frames, rung ON {on} against OFF {off}")
        valid_block(w, cell, C, Q)
        lines_block(w, cell, Q)
        seconds_block(w, cell, C)
        quick_block(w, cell, quick(cell))
        vbench_block(w, cell)
    w("")
    w("FILES READ (seed 44 | seeds 42 and 43)")
    w(f"   QUAL tables   {PAIRS}/QUAL-<shape>.txt | .../s<seed>/QUAL-<shape>.txt")
    w(f"   clip json     {DATA}/t1622/out/flash<arm>-t1622-<shape>/ | {DATA}/t1644/out/flash<arm>-t1644-<shape>/")
    w(f"   VBench logs   {t.VB}/<shape>-<arm>.log | {POST}/vb/<shape>-s<seed>-<arm>.log")
    w(f"   quick read    all three seeds: {POST}/quickraw/<shape>/quick.json, else .../quick/<shape>/quick.json")
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Task 1644: rows per seed (44, 42, 43) of the four first + last cells, rung ON against OFF.")
    ap.add_argument("--out", metavar="PATH", help="also write the table to this file")
    a = ap.parse_args(argv)
    text = build()
    sys.stdout.write(text)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text)


if __name__ == "__main__":
    main()
