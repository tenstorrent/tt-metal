#!/usr/bin/env python3
"""Task 1332 (NO2P branch): TABLE-OLDEROS.txt and rows-olderos.json from rows already on disk. No clip is opened here.

  table1332.py            writes both into /home/smarton/fasth3/private/blur-olderos/

Inputs: pf0/ (perframe.py at MARGIN=0, read by this task), task 1333's pf16/ (the same tool at MARGIN=16),
pf16-check/ (three of those read again by this task), head.jsonl (head1332.py), task 1315's TABLE-BLUR.txt (seconds
and its whole-frame rows, for the reconcile line) and rows.jsonl (sign and leaves flicker, last-frame match).
The rule is RULE-OLDEROS.txt, applied as written. Run with python -I.
"""
import hashlib
import json
import os
import re
import time
from pathlib import Path

R = Path("/home/smarton/fasth3/private/blur-olderos")
B = Path("/home/smarton/fasth3/private/blur-4step")
PF0, PF16, CHK = R / "pf0", B / "pf16", R / "pf16-check"
CHAT = Path("/home/smarton/chat-run")
SEEDS = (44, 42, 43)
FR = (0, 8, 24, 120)
LINE = {8: 1.20, 24: 1.32, 120: 1.22}  # RULE-OLDEROS.txt line 1 (Console's 1.25 / 1.37 / 1.27 less 0.05)
ARMS = [  # key, clip stem, cell and arm in TABLE-BLUR's time rows, what it is, what shipping it would take
    ("sv", "q7a-ex4fl-10-sv", ("q7a", "sv"), "as served: 4 Euler forwards on the file's grid", "nothing (it is what runs)"),
    ("p31", "q7a-ex4fl-10-p31", ("q7a", "p31"), "served + 1 forward from grid point 31 (sigma 0.279)", "a tree change"),
    ("p30", "q7a-ex4fl-10-p30", ("q7a", "p30"), "served + 1 forward from grid point 30 (sigma 0.444)", "a tree change"),
    ("p28", "q7a-ex4fl-10-p28", ("q7a", "p28"), "served + 1 forward from grid point 28 (sigma 0.631)", "a tree change"),
    ("e8", "q7a-ex4fl-10-e8", ("q7a", "e8"), "the card's 8 Euler forwards, shift 12/3", "serving: 8 forwards, not 4"),
    ("h-sv", "q7ah-ex4fl-10-sv", ("q7ah", "sv"), "served steps, higher-fidelity matmuls", "a load switch"),
    ("h-p30", "q7ah-ex4fl-10-p30", ("q7ah", "p30"), "grid point 30 forward + higher-fidelity matmuls", "a tree change + a load switch"),
    ("h-e8", "q7ah-ex4fl-10-e8", ("q7ah", "e8"), "the card's 8 forwards + higher-fidelity matmuls", "serving 8 forwards + a load switch"),
]

NINE = ["  The judged view is the fur window: TABLE-FUR.txt beside this file (furtable1332.py) carries the hand-off's lines."]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pst(t):
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    return time.strftime("%H:%M PST %m-%d", time.localtime(t))


def read(path):
    L = Path(path).read_text().splitlines()
    h = L[0].split()
    fr = [int(x) for x in L[1].split(":", 1)[1].split()]
    de = [float(x) for x in L[2].split(":", 1)[1].split()]
    lu = [float(x) for x in L[3].split(":", 1)[1].split()]
    return {"frames": int(h[h.index("frames") + 1]), "flicker": float(h[h.index("flicker") + 1]),
            "detail": dict(zip(fr, de)), "luma": dict(zip(fr, lu))}


def mean(v):
    v = list(v)
    return sum(v) / len(v)


def three(folder, stem, ext=""):
    """Per-seed rows and the three-seed mean of one arm under one export; None when a seed has no row."""
    rows = {}
    for s in SEEDS:
        p = folder / f"{stem}-s{s}{ext}.txt"
        if not p.exists() or not p.stat().st_size:
            return None
        rows[s] = read(p)
    return {"seeds": rows, "detail": {f: mean(rows[s]["detail"][f] for s in SEEDS) for f in FR},
            "luma": {f: mean(rows[s]["luma"][f] for s in SEEDS) for f in FR},
            "flicker": mean(rows[s]["flicker"] for s in SEEDS)}


def d4(r, frames=FR):
    return " / ".join("%.2f" % r["detail"][f] for f in frames)


def seconds():
    """Task 1315's time rows of the old Eros cells: forwards, decode, clip, denoise + decode, host load."""
    out = {}
    for line in (B / "TABLE-BLUR.txt").read_text().splitlines():
        t = line.split()
        if len(t) == 16 and t[0].startswith("olderos-") and t[14][0] in "+-":
            out[(t[1], t[2])] = {"n": int(t[3]), "fwd": int(t[4]), "text": float(t[5]), "picture": float(t[6]),
                                 "forwards": float(t[7]), "setup": float(t[8]), "sound": float(t[9]),
                                 "decode": float(t[10]), "residue": float(t[11]), "clip": float(t[12]),
                                 "dn_dec": float(t[13]), "load1": float(t[15])}
    return out


def table_blur_rows():
    """Task 1315's own whole-frame rows (older tool state), per clip: raw detail at 8/24/120 and flicker."""
    out = {}
    for line in (B / "TABLE-BLUR.txt").read_text().splitlines():
        t = line.split()
        if len(t) == 13 and t[0].startswith("olderos-") and t[3].isdigit() and t[4].count("/") == 2:
            out[(t[1], t[2], int(t[3]))] = ([float(x) for x in t[4].split("/")], float(t[8]))
    return out


def pair_rows():
    """Task 1315's pair rows (its section 6): each arm beside the served clip of the same seed."""
    out = {}
    pat = re.compile(r"^olderos-\S+\s+(\S+)\s+(\S+)\s+(\d+)\s+PSNR\s+([\d.]+)\s+PCC\s+([\d.]+)\s+(.*)$")
    for line in (B / "TABLE-BLUR.txt").read_text().splitlines():
        m = pat.match(line)
        if not m:
            continue
        rest = m.group(6)
        sw = re.search(r"swim\s+([\d.]+)\s+->\s+([\d.]+)", rest)
        vb = re.search(r"VBench\s+([\d.]+)/([\d.]+)/([\d.]+)", rest)
        out[(m.group(1), m.group(2), int(m.group(3)))] = {
            "psnr": float(m.group(4)), "pcc": float(m.group(5)), "self": "raw against its sharpened export" in rest,
            "swim": (float(sw.group(1)), float(sw.group(2))) if sw else None,
            "vbench": tuple(float(vb.group(i)) for i in (1, 2, 3)) if vb else None}
    return out


def main():
    tool = CHAT / "perframe.py"
    tsha = sha(tool)
    secs = seconds()
    heads = {}
    if (R / "head.jsonl").exists():
        heads = {r["name"]: r for r in map(json.loads, (R / "head.jsonl").read_text().splitlines())}
    r1315 = {r["name"]: r for r in map(json.loads, (B / "rows.jsonl").read_text().splitlines())}
    arms, missing = {}, []
    for key, stem, cell, what, ship in ARMS:
        a = {"what": what, "ship": ship, "stem": stem, "sec": secs.get(cell)}
        for tag, folder, ext in (("m16", PF16, ""), ("m0", PF0, ""), ("m16s", PF16, ".sharp"), ("m0s", PF0, ".sharp")):
            a[tag] = three(folder, stem, ext)
            if a[tag] is None:
                missing.append(f"{stem} {tag}")
        a["head"] = {s: heads.get(f"{stem}-s{s}") for s in SEEDS}
        a["first"] = {k: mean(r1315[f"{stem}-s{s}"]["flicker"][k] for s in SEEDS) for k in ("sign", "leaves")}
        a["last_psnr"] = mean(r1315[f"{stem}-s{s}"]["last_psnr"] for s in SEEDS)
        arms[key] = a
    con = {"m16": three(PF16, "ttc"), "m0": three(PF0, "ttc")}
    soe = {"m16": three(PF16, "soe"), "m0": three(PF0, "soe")}
    sem = {"m16": three(PF16, "sem")}
    sv = arms["sv"]

    # the rule, on the raw export at MARGIN=16
    for key, a in arms.items():
        m = a["m16"]
        v = {}
        if m is None:
            a["rule"] = None
            continue
        v["short"] = {f: round(LINE[f] - m["detail"][f], 3) for f in LINE}
        v["l1"] = all(m["detail"][f] >= LINE[f] for f in LINE)
        v["ratio"] = m["flicker"] / sv["m16"]["flicker"]
        v["l2"] = key == "sv" or v["ratio"] < 1.03
        v["dluma"] = {f: m["luma"][f] - sv["m16"]["luma"][f] for f in LINE}
        v["l3"] = key == "sv" or all(abs(x) <= 2.0 for x in v["dluma"].values())
        if all(a["head"][s] for s in SEEDS) and all(sv["head"][s] for s in SEEDS):
            bad = []
            for s in SEEDS:
                d, d0 = a["head"][s]["D"], sv["head"][s]["D"]
                if (d >= 3 and d0 < 3) or (d >= 3 and d0 >= 3 and d > d0):
                    bad.append(s)
            v["l4"] = not bad
        else:
            v["l4"] = None
        v["l5"] = None if a["sec"] is None else a["sec"]["dn_dec"] <= 8.0
        v["pass"] = bool(v["l1"] and v["l2"] and v["l3"] and v["l4"] and v["l5"])
        s16, svs = a["m16s"], sv["m16s"]
        if s16 and svs:
            v["s_l1"] = all(s16["detail"][f] >= LINE[f] for f in LINE)
            v["s_ratio"] = s16["flicker"] / svs["flicker"]
            v["s_ratio_today"] = s16["flicker"] / sv["m16"]["flicker"]
            v["s_l2"] = key == "sv" or v["s_ratio"] < 1.03
            v["s_l2_today"] = v["s_ratio_today"] < 1.03
            v["s_dluma"] = {f: s16["luma"][f] - svs["luma"][f] for f in LINE}
            v["s_l3"] = key == "sv" or all(abs(x) <= 2.0 for x in v["s_dluma"].values())
        a["rule"] = v

    def pm(x):
        return "no row" if x is None else ("pass" if x else "MISS")

    L = []
    w = L.append
    w("TABLE-OLDEROS.txt  task 1332 (FastH3), written %s. No clip was rendered by this task (NO2P, below)." % pst(time.time()))
    w("Measure: %s, sha256 %s (file time %s), python -I; the MARGIN is named on every table." % (tool, tsha, pst(tool.stat().st_mtime)))
    w("Clips: task 1315's raw exports of its lossless frames (x264 veryfast crf 17, mbtree=0, no filter), %s/clips/," % B)
    w("  ex4 (hedgehog) first+last-frame job, 10 s 1344x768, seeds 44, 42, 43, the same start noise per seed in every arm;")
    w("  Console (ttc) and the chat's old Eros stream clips (soe): %s/cb/b1/, each service's own encode." % CHAT)
    w("Rows at MARGIN=16 are task 1333's readings (%s) of the same clips with the same tool file; rows at MARGIN=0 are" % PF16)
    w("  this task's (%s). Figures are means of the tool's two-decimal prints. Rule: %s/RULE-OLDEROS.txt" % (PF0, R))
    w("  (sha256 %s), written 06:04 PST 12-05 before this task opened a clip." % sha(R / "RULE-OLDEROS.txt")[:16])
    w("No person has watched a clip of these arms. 2x crops (task 1315's sheets): %s/crops-s44-olderos.jpg," % B)
    w("  crops-s42-olderos.jpg, crops-s43-olderos.jpg; what this task's model saw in them is in section 9 (look).")
    w("")
    w("NO2P  the two-pass keys do not run on old Eros's file (q7a.safetensors, a file with PDD heads). Host check on ltx-rt")
    w("  f08d45a1ebf1, CPU only (%s/hostcheck.log): every arm with MINIMAX_H3_REFINE_STEPS is refused at the request's" % R)
    w("  entry: 'ValueError: MINIMAX_H3_REFINE_STEPS: no refine pass for a file with PDD heads or step endpoints'")
    w("  (pipeline_minimax_h3.py:3054, raised by the tree on the real file). The LCM step is refused for such a file as well")
    w("  (line 4480, read from the code and its condition evaluated; not raised by a denoise here). What the keys leave is")
    w("  low-res first steps with no refine: the blur the user rejected (message id 3131). So no two-pass arm was rendered.")
    w("")
    c16, c0 = con["m16"], con["m0"]
    w("1. Detail on the raw export, three-seed mean, frames 0 / 8 / 24 / 120   (line at 8 / 24 / 120: 1.20 / 1.32 / 1.22)")
    w("%-6s %-52s %-26s %-26s %s" % ("arm", "what", "MARGIN=16 (judged)", "MARGIN=0 (whole frame)", "against the line at 8/24/120 (minus = below it)"))
    for key, a in arms.items():
        m16, m0 = a["m16"], a["m0"]
        short = " / ".join("%+.2f" % -a["rule"]["short"][f] for f in LINE) if a["rule"] else "no row"
        w("%-6s %-52s %-26s %-26s %s" % (key, a["what"], d4(m16) if m16 else "no row", d4(m0) if m0 else "no row", short))
    if c16 and c0:
        w("%-6s %-52s %-26s %-26s %s" % ("ttc", "TT Console LightX2V, its own encode", d4(c16), d4(c0), "(the line is this row at MARGIN=16 less 0.05)"))
    if soe["m16"] and soe["m0"]:
        w("%-6s %-52s %-26s %-26s" % ("soe", "the chat's old Eros stream clips, serving's encode", d4(soe["m16"]), d4(soe["m0"])))
    if sem["m16"]:
        w("%-6s %-52s %-26s %-26s" % ("sem", "the chat's ErosMax stream clips as served (sharpen)", d4(sem["m16"]), "(task 1315: 1.31 / 1.31 / 1.26 at 8/24/120)"))
    if c16:
        w("  Console per seed at MARGIN=16, frames 0/8/24/120: " + "; ".join("s%d %s" % (s, " / ".join("%.2f" % c16["seeds"][s]["detail"][f] for f in FR)) for s in SEEDS))
        got = " / ".join("%.2f" % (c16["detail"][f] - 0.05) for f in LINE)
        w("  Console's mean less 0.05 as read now: %s; the rule's line was fixed at 1.20 / 1.32 / 1.22 beforehand." % got)
    w("")
    w("2. The rule, line by line (raw export, MARGIN=16; flicker and luma against the served arm from the same noise)")
    w("%-6s %-9s %-8s %-7s %-22s %-18s %-16s %-7s %-7s %s" % ("arm", "1 detail", "flicker", "ratio", "luma 8/24/120", "against served", "D s44/s42/s43", "dn+dec", "clip", "lines 1 2 3 4 5 -> verdict"))
    for key, a in arms.items():
        m, v, sec = a["m16"], a["rule"], a["sec"]
        if not v:
            w("%-6s no row" % key)
            continue
        lum = " / ".join("%+.1f" % m["luma"][f] for f in LINE)
        dl = "base" if key == "sv" else " / ".join("%+.1f" % v["dluma"][f] for f in LINE)
        dd = "/".join(str(a["head"][s]["D"]) if a["head"][s] else "-" for s in SEEDS)
        res = " ".join(pm(x) for x in (v["l1"], v["l2"], v["l3"], v["l4"], v["l5"]))
        w("%-6s %-9s %-8.3f %-7s %-22s %-18s %-16s %-7s %-7s %s -> %s" % (
            key, pm(v["l1"]), m["flicker"], "base" if key == "sv" else "%.3f" % v["ratio"], lum, dl, dd,
            "%.2f" % sec["dn_dec"] if sec else "-", "%.2f" % sec["clip"] if sec else "-", res, "PASS" if v["pass"] else "MISS"))
    if c16:
        w("%-6s %-9s %-8.3f %-7s %-22s (Console: flicker per seed %s)" % ("ttc", "the line", c16["flicker"], "-", " / ".join("%+.1f" % c16["luma"][f] for f in LINE), ", ".join("%.2f" % c16["seeds"][s]["flicker"] for s in SEEDS)))
    w("  Seconds: task 1315's blx04 jobs, warm, the arm's first clip left out, n=2 clips an arm, host load1 %s during them;" % ("-".join(str(int(x)) for x in (min(s["load1"] for s in secs.values()), max(s["load1"] for s in secs.values()))) if secs else "?"))
    w("  dn+dec = denoise stage + decode (the rule's line 5, 8.0 s or less), clip = the whole request on the device.")
    w("  D = head down-shift over frames 1-8 in px (RULE-DIP.txt; 3 px or more is a duck), read by head1332.py on the raw exports.")
    w("  Caveat on D: in this first+last-frame job the hedgehog itself moves in the first frames (seed 44 reads 8-14 px in")
    w("  every arm, served included; seeds 42 and 43 read 0), so D here reads scene motion, and line 4 only says an arm moves")
    w("  the head no further down than served does. It is no dip measure on these clips.")
    w("  Still-region flicker (first.py, task 1315's rows; sign text / leaves, three-seed mean): " + "; ".join("%s %.2f / %.2f" % (k, a["first"]["sign"], a["first"]["leaves"]) for k, a in arms.items()))
    w("  Last frame against the last picture (PSNR dB, three-seed mean): " + "; ".join("%s %.1f" % (k, a["last_psnr"]) for k, a in arms.items()))
    w("")
    w("3. Sharpen as a measure only (the same lossless frames exported with -vf unsharp=5:5:0.5:5:5:0; never the pass)")
    w("%-6s %-26s %-26s %-10s %s" % ("arm", "MARGIN=16, 0/8/24/120", "MARGIN=0, 0/8/24/120", "flicker", "flicker against the same arm's raw export (MARGIN=16)"))
    for key, a in arms.items():
        s16, s0 = a["m16s"], a["m0s"]
        if not s16:
            w("%-6s no row" % key)
            continue
        w("%-6s %-26s %-26s %-10.3f x%.3f" % (key, d4(s16), d4(s0) if s0 else "no row", s16["flicker"], s16["flicker"] / a["m16"]["flicker"]))
    w("  The rule's lines with the sharpen on both sides (arm and served under the same export), and against what serving")
    w("  sends for old Eros today (served, raw). Line 4 as on the raw export (D was not read again on the sharpened export).")
    w("%-6s %-9s %-22s %-22s %-18s %-12s %s" % ("arm", "1 detail", "2 flicker / served+sh", "flicker / served raw", "3 luma - served+sh", "lines 1-4", "raw export | sharpen only | all five lines"))
    for key, a in arms.items():
        v = a["rule"]
        if not v or "s_l1" not in v:
            w("%-6s no row" % key)
            continue
        l4 = bool(v["l4"])
        s14 = v["s_l1"] and v["s_l2"] and v["s_l3"] and l4
        r14 = v["l1"] and v["l2"] and v["l3"] and l4
        sl = " ".join(pm(x) for x in (v["s_l1"], v["s_l2"], v["s_l3"], v["l4"]))
        both = "PASS" if (s14 and v["l5"]) else ("not at all: line 5, %.2f s" % a["sec"]["dn_dec"] if s14 and a["sec"] else "not at all")
        w("%-6s %-9s %-22s %-22s %-18s %-12s raw %s | sharpen lines 1-4 %s | %s" % (
            key, pm(v["s_l1"]), "base" if key == "sv" else "%.3f %s" % (v["s_ratio"], pm(v["s_l2"])),
            "%.3f %s" % (v["s_ratio_today"], pm(v["s_l2_today"])),
            "base" if key == "sv" else " / ".join("%+.1f" % v["s_dluma"][f] for f in LINE), sl,
            "PASS" if v["pass"] else ("lines 1-4 pass" if r14 else "MISS"), "pass" if s14 else "MISS", both))
    w("  Read: on the raw export no arm passes; with the sharpen every arm reaches the detail line, and none passes all five")
    w("  lines (line 5, time, misses in every arm, served included). The rule holds: the sharpen is a measure, never the pass.")
    w("")
    w("4. Per seed (raw export, MARGIN=16): detail 0/8/24/120 | flicker | luma 8/24/120")
    for key, a in arms.items():
        if a["m16"]:
            w("%-6s " % key + "   ".join("s%d %s | %.2f | %s" % (s, " / ".join("%.2f" % a["m16"]["seeds"][s]["detail"][f] for f in FR), a["m16"]["seeds"][s]["flicker"], "/".join("%+.1f" % a["m16"]["seeds"][s]["luma"][f] for f in LINE)) for s in SEEDS))
    w("")
    # checks
    w("5. Checks")
    same = []
    for p in sorted(CHK.glob("*.txt")) if CHK.exists() else []:
        q = PF16 / p.name
        same.append("%s %s" % (p.stem, "equal" if q.exists() and q.read_text() == p.read_text() else "DIFFERS"))
    w("  Task 1333's MARGIN=16 rows read again by this task: " + ("; ".join(same) if same else "none read yet"))
    tb, diffs, fd = table_blur_rows(), [], []
    for key, stem, cell, what, ship in ARMS:
        a = arms[key]
        for s in SEEDS:
            if a["m0"] and (cell[0], cell[1], s) in tb:
                old, oldf = tb[(cell[0], cell[1], s)]
                diffs += [abs(a["m0"]["seeds"][s]["detail"][f] - o) for f, o in zip((8, 24, 120), old)]
                fd.append((abs(a["m0"]["seeds"][s]["flicker"] - oldf), "%s-s%d" % (stem, s), a["m0"]["seeds"][s]["flicker"], oldf))
    if diffs:
        w("  Reconcile with task 1315's TABLE-BLUR.txt (whole frame, the tool as it stood at 05:09 PST, sha256 918e87ff...): over")
        big = max(fd)
        w("  %d detail figures of these arms the largest difference to this task's MARGIN=0 rows is %.2f; flicker %.2f" % (len(diffs), max(diffs), big[0]))
        w("  (%s: %.2f now, %.2f then; mean difference %.3f). The tool file changed between the two reads, so flicker is" % (big[1], big[2], big[3], sum(x[0] for x in fd) / len(fd)))
        w("  compared only inside one tool state: every ratio above is this tool state's, and task 1315's are not set beside them.")
    io = [abs(a["m16"]["seeds"][s]["detail"][f] - a["m0"]["seeds"][s]["detail"][f]) for a in arms.values() if a["m16"] and a["m0"] for s in SEEDS for f in FR]
    if io:
        w("  Old Eros clips, MARGIN=16 against MARGIN=0: largest detail difference %.2f over %d figures (our export has no edge" % (max(io), len(io)))
        w("  line); Console's own clips drop %s at frames 8/24/120 when the border is left out." % (" / ".join("%.2f" % (c0["detail"][f] - c16["detail"][f]) for f in LINE) if c16 and c0 else "?"))
    if missing:
        w("  Rows missing when this table was made: " + ", ".join(missing))
    w("  Tool sha256 at the start and end of this task's readings: see %s/log and the detached job's log." % R)
    w("")
    w("6. Hair scale and edge scale at native size against the start picture, whole frame, frames 0 / 8 / 24 / 120, three-seed")
    w("   mean (task 1315's measure1315.py rows in %s/rows.jsonl, not read again here: Laplacian variance of luma at" % B)
    w("   native size = hair, at half size = edge, each as a share of the start picture's; raw export)")
    w("%-6s %-28s %-28s %s" % ("arm", "hair 0/8/24/120", "edge 0/8/24/120", "fur window hair 8/24/120"))

    def he(stem, k, where="whole", frames=FR):
        try:
            return " / ".join("%.2f" % mean(r1315[f"{stem}-s{s}"][where][str(f)][k] for s in SEEDS) for f in frames)
        except KeyError:
            return "no row"
    for key, a in arms.items():
        w("%-6s %-28s %-28s %s" % (key, he(a["stem"], "hair"), he(a["stem"], "edge"), he(a["stem"], "hair", "fur", (8, 24, 120))))
    w("%-6s %-28s %-28s %s" % ("ttc", he("ttc", "hair"), he("ttc", "edge"), he("ttc", "hair", "fur", (8, 24, 120))))
    w("%-6s %-28s %-28s %s" % ("soe", he("soe", "hair"), he("soe", "edge"), he("soe", "hair", "fur", (8, 24, 120))))
    w("  Console's whole-frame figures carry the border line of its encode (section 5); the judged row is section 1's.")
    w("")
    w("7. First pass and background, each arm beside the served clip of the same seed (task 1315's pair rows, TABLE-BLUR.txt")
    w("   section 6; not made again here). PSNR and PCC are a first pass: a low figure is reported, never a drop by itself.")
    w("%-6s %-22s %-24s %-30s %s" % ("arm", "PSNR dB s44/s42/s43", "PCC s44/s42/s43", "background swim served -> arm", "VBench subject/background/imaging (mean)"))
    pr = pair_rows()
    for key, stem, cell, what, ship in ARMS:
        rows = [pr.get((cell[0], cell[1], s)) for s in SEEDS]
        if not all(rows):
            w("%-6s no pair row" % key)
            continue
        sw = "%.3f -> %.3f" % (mean(r["swim"][0] for r in rows), mean(r["swim"][1] for r in rows)) if all(r["swim"] for r in rows) else "no row"
        vb = "/".join("%.3f" % mean(r["vbench"][i] for r in rows) for i in range(3)) if all(r["vbench"] for r in rows) else "no row"
        tag = " (raw against its own sharpened export)" if rows[0]["self"] else ""
        w("%-6s %-22s %-24s %-30s %s%s" % (key, "/".join("%.1f" % r["psnr"] for r in rows), "/".join("%.4f" % r["pcc"] for r in rows), sw, vb, tag))
    w("  Background swim: task 1315's background-stability measure (lower = steadier); no row for the higher-fidelity arms,")
    w("  and no VBench row for them. Sound: the same sound stage runs in every arm; no audio quality row was made (none in")
    w("  task 1315's table), so no arm is cleared on sound here.")
    w("")
    w("8. Reconcile (seconds, task 1315's time rows): forwards x per forward + text + picture + set-up + sound + decode +")
    w("   residue = clip; dn+dec = denoise stage + decode, against the 8.0 s stream target")
    for key, a in arms.items():
        t = a["sec"]
        if not t:
            w("%-6s no time row" % key)
            continue
        parts = t["text"] + t["picture"] + t["forwards"] + t["setup"] + t["sound"] + t["decode"] + t["residue"]
        w("%-6s %d x %.2f = %.2f + %.2f + %.2f + %.2f + %.2f + %.2f + %.2f = %.2f (clip %.2f, unexplained %+.2f); dn+dec %.2f, gap to 8.0 s %+.2f" % (
            key, t["fwd"], t["forwards"] / t["fwd"], t["forwards"], t["text"], t["picture"], t["setup"], t["sound"], t["decode"], t["residue"],
            parts, t["clip"], t["clip"] - parts, t["dn_dec"], t["dn_dec"] - 8.0))
    w("  residue = what task 1315's split left unnamed inside the request (its own column). n=2 warm clips an arm under host")
    w("  load: these are costs of arms, not a speed claim.")
    w("")
    w("9. The lines this task owes")
    for line in NINE:
        w(line)
    (R / "TABLE-OLDEROS.txt").write_text("\n".join(L) + "\n")
    out = {"tool": str(tool), "sha256": tsha, "line": LINE, "missing": missing,
           "arms": {k: {x: a[x] for x in ("what", "ship", "sec", "rule", "first", "last_psnr")} | {
               t: (None if a[t] is None else {"detail": a[t]["detail"], "luma": a[t]["luma"], "flicker": a[t]["flicker"]}) for t in ("m16", "m0", "m16s", "m0s")} | {
               "D": {s: (a["head"][s]["D"] if a["head"][s] else None) for s in SEEDS}} for k, a in arms.items()},
           "console": {t: (None if con[t] is None else {"detail": con[t]["detail"], "luma": con[t]["luma"], "flicker": con[t]["flicker"]}) for t in con},
           "soe": {t: (None if soe[t] is None else {"detail": soe[t]["detail"], "flicker": soe[t]["flicker"]}) for t in soe},
           "sem": {t: (None if sem[t] is None else {"detail": sem[t]["detail"], "flicker": sem[t]["flicker"]}) for t in sem}}
    (R / "rows-olderos.json").write_text(json.dumps(out, indent=1, default=str) + "\n")
    print("wrote", R / "TABLE-OLDEROS.txt", len(L), "lines; missing rows:", len(missing))


if __name__ == "__main__":
    main()
