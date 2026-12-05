#!/usr/bin/env python3
"""Task 1333: re-judge task 1315's blur arms on the blur line of 05:40 PST 12-05.

Reads the MARGIN=16 re-read rows (pf16/, made by reread16.sh with the chat's perframe.py),
the whole-frame Console rows (pf/), the device seconds of TABLE-BLUR.txt section 2 and the
VBench logs (vb/). Writes nothing: prints the tables (rejudge) or the VBench means (vbench).

  rejudge.py rejudge   three-seed means at frames 0/8/24/120, pass or miss, flicker, seconds
  rejudge.py vbench    per dimension the three-seed mean and seed spread of the six arms
  rejudge.py q7ah      the q7ah rows by the tool (pf16) beside the lossless read
"""
import glob
import json
import os
import re
import sys

R = "/home/smarton/fasth3/private/blur-4step"
SEEDS = ("44", "42", "43")
FR = (0, 8, 24, 120)
LINE = {8: 1.20, 24: 1.32, 120: 1.22}  # Console's margin row 1.25/1.37/1.27 less 0.05
TARGET_S = 8.0
FLICKER_STEP = 0.03


def read_pf(path):
    """One perframe.py file -> ({frame: detail}, flicker), or None."""
    try:
        lines = open(path).read().splitlines()
    except OSError:
        return None
    flick = frames = detail = None
    for ln in lines:
        m = re.search(r"flicker\s+([0-9.]+)", ln)
        if m:
            flick = float(m.group(1))
        if ln.strip().startswith("frame"):
            frames = [int(x) for x in ln.split(":", 1)[1].split()]
        if ln.strip().startswith("detail"):
            detail = [float(x) for x in ln.split(":", 1)[1].split()]
    if flick is None or not frames or not detail or len(frames) != len(detail):
        return None
    return dict(zip(frames, detail)), flick


def arm_rows(folder, stem, suffix=""):
    """Per-seed rows of one arm: [(seed, {frame: detail}, flicker)]."""
    rows = []
    for s in SEEDS:
        got = read_pf(os.path.join(R, folder, "%s-s%s%s.txt" % (stem, s, suffix)))
        if got:
            rows.append((s, got[0], got[1]))
    return rows


def mean(xs):
    return sum(xs) / len(xs)


def summarize(rows):
    if len(rows) != len(SEEDS):
        return None
    det = {f: round(mean([r[1][f] for r in rows]), 2) for f in FR}
    return det, round(mean([r[2] for r in rows]), 3)


def seconds():
    """TABLE-BLUR.txt section 2 -> {(label, arm): (dn+dec, forwards)}."""
    out = {}
    on = False
    for ln in open(os.path.join(R, "TABLE-BLUR.txt")):
        if ln.startswith("== 2."):
            on = True
            continue
        if on and ln.startswith("== "):
            break
        t = ln.split()
        if on and len(t) >= 14 and t[1] in ("v1t", "v1tm", "q7a", "q7ah"):
            out[(t[1], t[2])] = (float(t[-3]), int(t[4]))
    return out


ARMS = [
    # (group, label, arm, what)
    ("old Eros", "q7a", "sv", "as served: one pass, 4 Euler forwards"),
    ("old Eros", "q7a", "p31", "served + 1 forward from sigma 0.279"),
    ("old Eros", "q7a", "p30", "served + 1 forward from sigma 0.444"),
    ("old Eros", "q7a", "p28", "served + 1 forward from sigma 0.631"),
    ("old Eros", "q7a", "e8", "card's line: 8 Euler forwards"),
    ("old Eros", "q7ah", "sv", "served, higher-fidelity matmuls"),
    ("old Eros", "q7ah", "p30", "p30, higher-fidelity matmuls"),
    ("old Eros", "q7ah", "e8", "8 Euler, higher-fidelity matmuls"),
    ("ErosMax", "v1t", "sv", "as served: one pass, 4 Euler forwards"),
    ("ErosMax", "v1t", "lcm4", "4 LCM forwards"),
    ("ErosMax", "v1t", "r347", "served + 1 forward from sigma 0.347"),
    ("ErosMax", "v1t", "r533", "served + 1 forward from sigma 0.533"),
    ("ErosMax", "v1t", "r3", "served + the card's second pass, 3 forwards"),
    ("ErosMax", "v1t", "2p4", "two passes: 4 small + 3 full, LCM"),
    ("ErosMax", "v1t", "e8", "8 Euler forwards"),
    ("ErosMax", "v1t", "c8", "8 LCM forwards"),
    ("ErosMax", "v1tm", "sv", "served, the tree's own matmuls"),
    ("ErosMax", "v1tm", "r347", "r347, the tree's own matmuls"),
    ("ErosMax", "v1tm", "e8", "8 Euler, the tree's own matmuls"),
]
SERVED = {"old Eros": ("q7a", "sv"), "ErosMax": ("v1t", "sv")}
CHAT = [
    ("soe", "chat clip: old Eros stream path"),
    ("oe4", "chat clip: old Eros, 4 forwards"),
    ("sem", "chat clip: ErosMax stream path (sharpen in it)"),
    ("em4", "chat clip: ErosMax two passes 4+3, first+last"),
    ("em", "chat clip: ErosMax two passes 8+3, start picture"),
]


def verdict(det):
    return "".join("P" if det[f] >= LINE[f] - 1e-9 else "m" for f in (8, 24, 120))


def judge(det, flick, base_flick, sec):
    """(verdict per frame, flicker 3% or more over served, inside the target, passes all)."""
    v = verdict(det)
    over = bool(base_flick) and (flick / base_flick - 1.0) >= FLICKER_STEP
    inside = sec is None or sec <= TARGET_S
    return v, over, inside, v == "PPP" and inside and not over


def row(name, det, flick, base_flick, sec):
    v, over, inside, ok = judge(det, flick, base_flick, sec)
    if base_flick:
        fl = "%.3f %+5.1f%%%s" % (flick, (flick / base_flick - 1.0) * 100.0, " over" if over else "     ")
    else:
        fl = "%.3f   --       " % flick
    if sec is None:
        st = "     -          "
    else:
        st = "%5.2f %+6.2f %s" % (sec, sec - TARGET_S, "in " if inside else "out")
    return "%-16s %4.2f  %4.2f %4.2f %4.2f  %s  %s  %s  %s" % (
        name, det[0], det[8], det[24], det[120], v, fl, st, "PASS" if ok else "miss")


HEAD = "%-16s %4s  %4s %4s %4s  %s  %-15s  %-16s  %s" % (
    "arm", "f0", "f8", "f24", "f120", "8/24/120", "flicker vs served", "dn+dec  vs 8.0", "all")


def rejudge():
    secs = seconds()
    missing = []
    tally = []
    for folder, label in (("pf", "whole frame (MARGIN=0, the table's rows)"),
                          ("pf16", "16-pixel margin left out (MARGIN=16, re-read)")):
        rows = arm_rows(folder, "ttc")
        s = summarize(rows)
        if s:
            print("Console LightX2V, %s: frame 0 %.2f, frames 8/24/120 %.2f / %.2f / %.2f, flicker %.3f"
                  % (label, s[0][0], s[0][8], s[0][24], s[0][120], s[1]))
        else:
            missing.append("ttc " + folder)
    print("line: %.2f / %.2f / %.2f at frames 8 / 24 / 120 (Console's margin row less 0.05)" %
          (LINE[8], LINE[24], LINE[120]))
    for kind, suffix in (("raw export", ""), ("with serving's sharpen (a measure, never the fix)", ".sharp")):
        for group in ("old Eros", "ErosMax"):
            print()
            print("-- %s, %s --" % (group, kind))
            print(HEAD)
            b = summarize(arm_rows("pf16", "%s-ex4fl-10-%s" % SERVED[group], suffix))
            base = b[1] if b else None
            for g, label, arm, what in ARMS:
                if g != group:
                    continue
                s = summarize(arm_rows("pf16", "%s-ex4fl-10-%s" % (label, arm), suffix))
                if not s:
                    missing.append("%s %s%s" % (label, arm, suffix))
                    continue
                sec = secs.get((label, arm), (None, None))[0]
                is_base = (label, arm) == SERVED[group]
                print(row("%s %s" % (label, arm), s[0], s[1], None if is_base else base, sec) + "  " + what)
                tally.append((group, kind) + judge(s[0], s[1], None if is_base else base, sec))
            if not suffix:
                for stem, what in CHAT:
                    if (group == "old Eros") != (stem in ("soe", "oe4")):
                        continue
                    s = summarize(arm_rows("pf16", stem))
                    if not s:
                        missing.append(stem)
                        continue
                    print(row(stem, s[0], s[1], None, None) + "  " + what)
    print()
    print("-- verdict on the line of 05:40 PST (arms of task 1315, three-seed means) --")
    for kind in ("raw export", "with serving's sharpen (a measure, never the fix)"):
        for group in ("old Eros", "ErosMax"):
            t = [x for x in tally if x[:2] == (group, kind)]
            print("%s, %s: %d of %d arms pass; %d clear all three frames, %d are inside %.1f s, %d have flicker 3%% or more over served"
                  % (group, kind, sum(x[5] for x in t), len(t), sum(x[2] == "PPP" for x in t),
                     sum(x[4] for x in t), TARGET_S, sum(x[3] for x in t)))
    if missing:
        print()
        print("no MARGIN=16 row for: " + ", ".join(missing))


def vb_rows():
    out = {}
    for path in sorted(glob.glob(os.path.join(R, "vb", "*.log"))):
        last = None
        for ln in open(path, errors="replace"):
            if ln.startswith("VB {"):
                last = ln[3:]
        if last:
            d = json.loads(last)
            out[d["tag"]] = d
    return out


DIMS = ("subject_consistency", "background_consistency", "imaging_quality")


def vbench():
    rows = vb_rows()
    print("VBench rows read: %d clips" % len(rows))
    for group, label, arms in (("ErosMax", "v1t", ("sv", "2p4", "r347")), ("old Eros", "q7a", ("sv", "p31", "e8"))):
        base = {}
        for arm in arms:
            vals = {d: [rows["%s-ex4fl-10-%s-s%s" % (label, arm, s)][d] for s in SEEDS
                        if "%s-ex4fl-10-%s-s%s" % (label, arm, s) in rows] for d in DIMS}
            if any(len(v) != len(SEEDS) for v in vals.values()):
                print("%s %s: rows missing" % (label, arm))
                continue
            parts = []
            for d in DIMS:
                m, sp = mean(vals[d]), max(vals[d]) - min(vals[d])
                if arm == "sv":
                    base[d] = (m, sp)
                    parts.append("%s %.4f (seed spread %.4f)" % (d.split("_")[0], m, sp))
                else:
                    dl = m - base[d][0]
                    flag = " AGAINST" if dl < -base[d][1] else ""
                    parts.append("%s %.4f (%+.4f%s)" % (d.split("_")[0], m, dl, flag))
            print("%s %s %-5s %s" % (group, label, arm, "; ".join(parts)))


def q7ah():
    loss = {}
    for ln in open(os.path.join(R, "q7ah-lossless.txt"), errors="replace"):
        m = re.match(r"^(q7ah?)-ex4fl-10-(\w+)-s(4[234])\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)", ln)
        if m:
            loss.setdefault((m.group(1), m.group(2)), {})[m.group(3)] = [float(x) for x in m.groups()[3:]]
    for label, arm in (("q7a", "sv"), ("q7ah", "sv"), ("q7a", "p30"), ("q7ah", "p30"), ("q7a", "e8"), ("q7ah", "e8")):
        s = summarize(arm_rows("pf16", "%s-ex4fl-10-%s" % (label, arm)))
        lo = loss.get((label, arm), {})
        if len(lo) == len(SEEDS):
            lm = [round(mean([lo[x][i] for x in SEEDS]), 2) for i in range(4)]
            lt = "%.2f / %.2f / %.2f / %.2f" % tuple(lm)
        else:
            lt = "no lossless read (%d seeds)" % len(lo)
        if s:
            print("%-9s tool (export, margin 16) %.2f / %.2f / %.2f / %.2f flicker %.3f | lossless frames %s"
                  % (label + " " + arm, s[0][0], s[0][8], s[0][24], s[0][120], s[1], lt))


if __name__ == "__main__":
    {"rejudge": rejudge, "vbench": vbench, "q7ah": q7ah}[sys.argv[1] if len(sys.argv) > 1 else "rejudge"]()
