#!/usr/bin/env python3
"""Task 2056: PASSLINE.md applied to one model's reader results, mechanically (no clip is opened). Markdown out.

    python judge2056.py <flash|lx|hf> [--vbench FILE]

Reads <read>/{pic,seam,crop,side}-s<seed>.json and bg.jsonl (read2056.sh) and <out>/rows.jsonl (the driver's rows,
for the valid-pair rows). srv = decode tile overlap 64 as served, ov32 = overlap 32; seeds 42, 43, 44.
One table row a judged number: each seed's value for srv and ov32 (a number of the pair, such as the difference d
or PSNR, stands in the ov32 cell), the bar, and hold or MISS. "64's seed SD" = sample SD of srv over the three seeds.
A missing result, a clip under 243 frames or a pair that is not valid is an ERROR row and the verdict is `error`.
Lines 3 and 10 (the looks) print `look: <files>` for a person; they are never passed here.
Line 8 (VBench) is `pending` without --vbench; FILE holds the `VB {json}` lines of fasth3-score (tag
t2056-<model>-<arm>-s<seed>; the last line of a tag counts). A mean within 0.002 of its bar on the device scorer is
`pending` until the CPU rescore's lines are in FILE.
Ends: `VERDICT <model>: pass-so-far | miss (<lines>) | error` and `deciding miss: yes|no` (yes: background, line 6)."""
import argparse
import json
import re
import statistics as st
from pathlib import Path

import lib2056 as L

ap = argparse.ArgumentParser()
ap.add_argument("model", choices=sorted(L.MODELS))
ap.add_argument("--vbench")
a = ap.parse_args()
M, READ = a.model, L.read_dir(a.model)
S, ARMS = L.SEEDS, L.ARMS
pic = {s: L.load(READ / ("pic-s%s.json" % s)) for s in S}
seam = {s: L.load(READ / ("seam-s%s.json" % s)) for s in S}
crop = {s: L.load(READ / ("crop-s%s.json" % s)) for s in S}
side = {s: L.load(READ / ("side-s%s.json" % s)) for s in S}
bg = {}
if (READ / "bg.jsonl").exists():
    for l in open(READ / "bg.jsonl"):
        if l.strip():
            row = json.loads(l)
            bg[row["label"]] = row
timed = {}
rows_file = L.out_dir(M) / "rows.jsonl"
if rows_file.exists():
    for l in open(rows_file):
        row = json.loads(l) if l.strip() else {}
        if row.get("row") == "clip" and row.get("kind") == "timed":
            timed[(row["arm"], row["seed"])] = row
table, EPS, DEVICE_NOTE = [], 1e-9, []


def dig(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def f(v, n=3):
    if v is None:
        return "-"
    return v if isinstance(v, str) else str(v) if isinstance(v, (int, bool)) else "%.*f" % (n, v)


def add(line, name, cells, bar, result, state):
    table.append({"line": line, "name": name, "cells": cells, "bar": bar, "result": result, "state": state})


def judged(line, name, get, rule, n=3, pair=False):
    """get(seed, arm) -> number or None. pair: one number a seed (ov32's cell). rule(srv list, ov32 list) ->
    (bar text, [(seed, text of the miss)], text of the values against the bar)."""
    v = {(s, arm): (None if pair and arm == "srv" else get(s, arm)) for s in S for arm in ARMS}
    cells = ["" if pair and arm == "srv" else f(v[(s, arm)], n) for s in S for arm in ARMS]
    need = ARMS[1:] if pair else ARMS
    gone = [s for s in S if any(v[(s, arm)] is None for arm in need)]
    if gone:
        add(line, name, cells, "", "ERROR: not read on " + ", ".join("s%s" % s for s in gone), "ERROR")
        return
    bar, bad, note = rule([v[(s, "srv")] for s in S], [v[(s, "ov32")] for s in S])
    if bar is None:
        add(line, name, cells, "", "row, not a line" + (": " + note if note else ""), "row")
    elif bad:
        add(line, name, cells, bar, "MISS " + ", ".join("s%s %s" % (s, t) for s, t in bad), "MISS")
    else:
        add(line, name, cells, bar, "hold" + (" (%s)" % note if note else ""), "hold")


def ratio_rule(limit):
    def rule(lv, rv):
        q = [y / x if x > 0 else float("inf") for x, y in zip(lv, rv)]
        return "ov32 <= %.2f x srv" % limit, [(s, "%.3fx" % k) for s, k in zip(S, q) if k > limit + EPS], "x srv: " + " ".join("%.3f" % k for k in q)

    return rule


def sd_rule(worse, n=3):
    """worse +1: higher at ov32 is worse; -1: lower is worse. Bar: srv's SD over the seeds."""
    def rule(lv, rv):
        b = st.stdev(lv)
        d = [y - x for x, y in zip(lv, rv)]
        bad = [(s, "%+.*f (%s x the SD)" % (n, k, "%.2f" % (k * worse / b) if b > 0 else "inf")) for s, k in zip(S, d) if k * worse > b + EPS]
        return "ov32 not %s srv by more than 64's seed SD %.*f" % ("above" if worse > 0 else "below", n, b), bad, "diff " + " ".join("%+.*f" % (n, k) for k in d)

    return rule


def within(bar, unit, n=3):
    def rule(lv, rv):
        d = [y - x for x, y in zip(lv, rv)]
        return "within %s %s of srv" % (bar, unit), [(s, "%+.*f" % (n, k)) for s, k in zip(S, d) if abs(k) > bar + EPS], "diff " + " ".join("%+.*f" % (n, k) for k in d)

    return rule


def rel(bar):
    def rule(lv, rv):
        q = [y / x - 1 if x else float("inf") for x, y in zip(lv, rv)]
        return "within %.0f %% of srv" % (100 * bar), [(s, "%+.2f %%" % (100 * k)) for s, k in zip(S, q) if abs(k) > bar + EPS], " ".join("%+.2f %%" % (100 * k) for k in q)

    return rule


def top(bar, word="not above"):
    def rule(lv, rv):
        up = word == "not above"
        return "%s %s" % (word, bar), [(s, f(k)) for s, k in zip(S, rv) if (k > bar + EPS if up else k < bar - EPS)], ""

    return rule


row_only = lambda lv, rv: (None, [], "")


def valid():
    """The valid-pair rows (PASSLINE.md 'Valid pair first'): a failure is an ERROR, never a quality row."""
    def fixed(name, get, want, n=0):
        v = {(s, arm): get(s, arm) for s in S for arm in ARMS}
        cells = [f(v[(s, arm)], n) for s in S for arm in ARMS]
        bad = [("s%s %s" % (s, arm)) for s in S for arm in ARMS if v[(s, arm)] is None or not want(arm, v[(s, arm)])]
        bar = "srv 64, ov32 32" if "overlap" in name else "%d" % L.FRAMES if "frames" in name else "%d" % L.MODELS[M] if "forwards" in name else "0"
        add(0, name, cells, bar, "ERROR: " + ", ".join(bad) if bad else "hold", "ERROR" if bad else "hold")

    fixed("valid pair: frames in the clip", lambda s, arm: dig(pic[s], arm, "frames"), lambda arm, x: x >= L.FRAMES)
    if not timed:
        add(0, "valid pair: the driver's rows", [""] * 6, "", "ERROR: no timed clip rows in %s" % rows_file, "ERROR")
    else:
        fixed("valid pair: overlap on the VAE", lambda s, arm: dig(timed.get((arm, s)), "vae_seen", "tile_overlap"), lambda arm, x: x == L.OVERLAP[arm])
        fixed("valid pair: forwards", lambda s, arm: dig(timed.get((arm, s)), "forwards"), lambda arm, x: x == L.MODELS[M])
        drop = lambda s, arm: (
            sum(any(k in l for k in ("released", "releasing", "re-captur", "recaptur")) for l in timed[(arm, s)].get("log") or [])
            if (arm, s) in timed
            else None
        )
        fixed("valid pair: dropped denoise trace lines in the log", drop, lambda arm, x: x == 0)

    def snd(s, arm):
        p = dig(pic[s], "pair") or {}
        if p.get("audio_equal"):
            return 1.0
        sha = [dig(timed.get((x, s)), "audio_sha") for x in ARMS]
        return 1.0 if sha[0] and sha[0] == sha[1] else p.get("audio_cosine")

    judged(0, "valid pair: sound, cosine of ov32 with srv (1 = equal)", snd, top(0.999, "not below"), 5, pair=True)
    judged(0, "valid pair: luma PSNR of ov32 against srv, dB (mean of frames)", lambda s, arm: dig(pic[s], "pair", "psnr_mean"), top(35.0, "not below"), 2, pair=True)
    for t in table:  # a pair that is not valid is an error, not a miss
        if t["state"] == "MISS":
            t["state"], t["result"] = "ERROR", "ERROR: pair not valid: " + t["result"][5:]


def look(line, name, files):
    paths = [p for fs in files.values() for p in (fs or [])]
    gone = ["s%s" % s for s, fs in files.items() if not fs] + [p for p in paths if not Path(p).exists()]
    if gone:
        add(line, name, [""] * 6, "a person's look", "ERROR: not there: " + " ".join(gone), "ERROR")
    else:
        add(line, name, [""] * 6, "a person's look", "look: " + " ".join(paths), "look")


def vbench():
    dims = ("subject_consistency", "background_consistency", "motion_smoothness")
    if not a.vbench:
        for d in dims:
            add(8, "VBench " + d, [""] * 6, "mean of ov32 not below mean of srv - 64's seed SD", "pending", "pending")
        return
    got = {}
    for l in open(a.vbench, errors="replace"):
        if "VB {" in l:
            try:
                v = json.loads(l[l.index("VB {") + 3 :])
            except ValueError:
                continue
            m = re.search(r"(srv|ov32)-s(\d+)", str(v.get("tag", "")))
            if m and ("-%s-" % M) in str(v.get("tag")):
                got[(int(m.group(2)), m.group(1))] = v
    if any(v.get("backend") == "device" for v in got.values()):
        DEVICE_NOTE.append(1)
    for d in dims:
        v = {k: got.get(k, {}).get(d) for k in ((s, arm) for s in S for arm in ARMS)}
        cells = [f(v[(s, arm)], 4) for s in S for arm in ARMS]
        bar_text = "mean of ov32 not below mean of srv - 64's seed SD"
        if any(x is None for x in v.values()):
            add(8, "VBench " + d, cells, bar_text, "pending (%d of 6 clips scored in %s)" % (sum(x is not None for x in v.values()), a.vbench), "pending")
            continue
        x, y = [v[(s, "srv")] for s in S], [v[(s, "ov32")] for s in S]
        bar = st.mean(x) - st.stdev(x)
        back = "/".join(sorted({got[k].get("backend", "cpu") for k in got}))
        txt = "mean srv %.5f, ov32 %.5f, bar %.5f (SD %.5f), scorer %s" % (st.mean(x), st.mean(y), bar, st.stdev(x), back)
        if abs(st.mean(y) - bar) < 0.002 and back != "cpu":
            add(8, "VBench " + d, cells, bar_text, "pending: within 0.002 of its bar, score again on CPU (%s)" % txt, "pending")
        elif st.mean(y) >= bar - 1e-12:
            add(8, "VBench " + d, cells, bar_text, "hold (%s)" % txt, "hold")
        else:
            add(8, "VBench " + d, cells, bar_text, "MISS on the mean by %.5f (%s)" % (bar - st.mean(y), txt), "MISS")


valid()
for key, name in (("c32", "at 32's column borders"), ("row", "at the row borders")):
    for k, what in (("widest", "widest step of a piece"), ("mean", "bands' mean step")):
        judged(1, "seam, own luma: %s %s" % (what, name), lambda s, arm, key=key, k=k: dig(seam[s], arm, key, k), ratio_rule(1.10))
judged(1, "seam, own luma: widest step of a piece at 64's column borders", lambda s, arm: dig(seam[s], arm, "c64", "widest"), row_only)
judged(2, "seam, d = ov32 - srv: widest step of a piece at 32's column borders", lambda s, arm: dig(seam[s], "diff", "c32", "widest"), top(2.48), pair=True)
judged(2, "seam, d: widest step of a piece at the row borders", lambda s, arm: dig(seam[s], "diff", "row", "widest"), top(2.48), pair=True)
judged(2, "seam, d: widest step of a piece at 64's column borders", lambda s, arm: dig(seam[s], "diff", "c64", "widest"), row_only, pair=True)
for key, name in (("c32", "32's column borders"), ("c64", "64's column borders"), ("row", "the row borders")):
    judged(2, "seam, d: bands' mean step at %s" % name, lambda s, arm, key=key: dig(seam[s], "diff", key, "mean"), row_only, pair=True)
for ax in ("column", "row"):
    judged(2, "seam, d: median step over all %s edges (the floor)" % ax, lambda s, arm, ax=ax: dig(seam[s], "diff", "median", ax), row_only, pair=True)
for k in ("widest", "mean"):
    judged(2, "seam, d: 32 borders' %s / 64 borders' %s" % (k, k), lambda s, arm, k=k: dig(seam[s], "diff", "ratio_32_to_64", k), row_only, pair=True)
look(3, "seam, the look: three widest places a seed (srv 2x, ov32 2x, each at 8x local contrast; middle frame and largest d)",
     {s: [p["sheet"] for p in dig(seam[s], "places") or []] for s in S})
for fr in map(str, L.AT):
    judged(4, "detail (Laplacian), share of the start picture, frame " + fr, lambda s, arm, fr=fr: dig(pic[s], arm, "lap_share", fr), sd_rule(-1, 4), 4)
    judged(4, "hair band, share of the start picture, frame " + fr, lambda s, arm, fr=fr: dig(pic[s], arm, "hair_share", fr), sd_rule(-1, 4), 4)
judged(5, "flicker: still pixels, the clip's own mask", lambda s, arm: dig(pic[s], arm, "flicker_own"), sd_rule(+1, 4), 4)
judged(5, "flicker: still quarter, the common mask", lambda s, arm: dig(pic[s], arm, "still_quarter_common"), sd_rule(+1, 4), 4)
swim = lambda s, arm: dig(bg.get("s%s" % s), "dense" if arm == "srv" else "arm", "swim_mean") if dig(bg.get("s%s" % s), "valid") else None
judged(6, "background: swim (bgstab.py, srv's mask)", swim, ratio_rule(1.10), 4)
for fr in tuple(map(str, L.AT)) + ("last",):
    judged(7, "luma: frame mean, frame " + fr, lambda s, arm, fr=fr: dig(pic[s], arm, "luma_mean", fr), within(1.0, "grey level"), 2)
vbench()
judged(8, "motion row: mean abs(frame - previous frame)", lambda s, arm: dig(pic[s], arm, "motion"), rel(0.02), 4)
judged(9, "sound: loudness, LUFS", lambda s, arm: dig(pic[s], arm, "sound", "lufs"), within(1.0, "LU"), 2)
judged(9, "sound: clipped samples", lambda s, arm: dig(pic[s], arm, "sound", "clipped"),
       lambda lv, rv: ("no new clipped samples", [(s, "%d against %d" % (y, x)) for s, x, y in zip(S, lv, rv) if y > x], ""))
look(10, "side-by-side look (srv left, ov32 right): clip, worst frame, 2x crops of still background and subject",
     {s: ([side[s]["file"]] if side[s] else []) + ([pic[s]["worst_sheet"]] if dig(pic[s], "worst_sheet") else []) + (dig(crop[s], "files") or []) if side[s] and pic[s] and crop[s] else [] for s in S})
judged("-", "reported: luma PSNR of ov32 against srv, dB, lowest frame", lambda s, arm: dig(pic[s], "pair", "psnr_min"), row_only, 2, pair=True)
judged("-", "reported: frame of the lowest PSNR", lambda s, arm: dig(pic[s], "pair", "worst_frame"), row_only, 0, pair=True)
judged("-", "reported: luma PCC of ov32 against srv", lambda s, arm: dig(pic[s], "pair", "pcc"), row_only, 5, pair=True)

print(L.NOTE)
print()
print("Task 2056, %s: decode tile overlap 32 (`ov32`) against 64 as served (`srv`), same noise. Results: %s" % (M, READ))
print()
print("| line | read | " + " | ".join("s%s %s" % (s, arm) for s in S for arm in ARMS) + " | bar | result |")
print("|---|---|" + "---|" * 8)
for t in table:
    print("| %s | %s | %s | %s | %s |" % (t["line"], t["name"], " | ".join(t["cells"]), t["bar"], t["result"]))
print()
if DEVICE_NOTE:
    print("device backend: wide sweeps and first reads; CPU scoring: any line within 0.002 of its bar and every figure on a page against Console")
    print()
err = [t for t in table if t["state"] == "ERROR"]
miss = sorted({t["line"] for t in table if t["state"] == "MISS"})
wait = sorted({t["line"] for t in table if t["state"] in ("pending", "look")})
if err:
    print("VERDICT %s: error" % M)
elif miss:
    print("VERDICT %s: miss (%s)" % (M, ", ".join(map(str, miss))))
else:
    print("VERDICT %s: pass-so-far" % M)
print("deciding miss: %s" % ("yes" if 6 in miss else "no"))
if err:
    print("error rows: %d (lines %s)%s" % (len(err), ", ".join(sorted({str(t["line"]) for t in err})), "; misses beside them: lines %s" % ", ".join(map(str, miss)) if miss else ""))
if wait:
    print("not judged here: line(s) %s (3 and 10: a person's look; 8: VBench through fasth3-score)" % ", ".join(map(str, wait)))
