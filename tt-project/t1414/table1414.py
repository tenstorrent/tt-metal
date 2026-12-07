#!/usr/bin/env python3
"""task 1414: the table and the P2 / P3 / P3x lines of RULE-POSTSTEP.txt from rows-<set>.jsonl.
usage: table1414.py [look.json]   look.json: {"A2": "P1 words", ...} (the AI look, written by the worker)"""
import json
import sys

D = "/home/smarton/fasth3/data/t1414"
ARMS = "K U A1 A2 A3 B1 B2 B3 B2g6 C H HA2 HC".split()
VF = {"K": "(no filter)", "U": "x1.2 lanczos", "A1": "x1.2 + cas 0.4", "A2": "x1.2 + cas 0.67", "A3": "x1.2 + cas 0.9",
      "B1": "A1 + grain 3", "B2": "A2 + grain 3", "B3": "A3 + grain 3", "B2g6": "A2 + grain 6", "C": "cas 0.67, no upscale",
      "H": "hqdn3d (serving today)", "HA2": "hqdn3d, then A2", "HC": "hqdn3d, then C"}
R = {}
for s in "s42 s43 s44 l44 card c42 c43 c44".split():
    for line in open(f"{D}/rows-{s}.jsonl"):
        r = json.loads(line)
        R[(s, r["arm"], r["read"])] = r
S3 = ("s42", "s43", "s44")
look = json.load(open(sys.argv[1])) if len(sys.argv) > 1 else {}


def mean(sets, arm, read, key):
    v = [R[(s, arm, read)].get(key) for s in sets]
    return None if any(x is None for x in v) else sum(v) / len(v)


def fmt(v, p=2):
    return "   -  " if v is None else f"{v:6.{p}f}"


def big(arm):
    return (S3[0], arm, "back") in R


def line(sets, arm, read, base):
    fk = "fl_own" if (read == "out" and big(arm)) or arm in ("K", "asis") else "fl_ctl"
    sg, bs = mean(sets, arm, read, "sign"), mean(sets, base, "out", "sign")
    size = R[(sets[0], arm, read)]["size"] if read == "out" else "1614x922 read at 1344x768"
    return (f"{arm:5s} {size:26s} {fmt(mean(sets, arm, read, 'd8'))} {fmt(mean(sets, arm, read, 'd24'))} "
            f"{fmt(mean(sets, arm, read, 'd120'))} | {fmt(mean(sets, arm, read, fk), 3)} {fmt(mean(sets, arm, read, 'fl_own'), 3)} "
            f"{fmt(mean(sets, arm, read, 'fl_all'), 3)} | {fmt(sg, 3)} {sg / bs:5.3f} {fmt(mean(sets, arm, read, 'leaves'), 3)} "
            f"{fmt(mean(sets, arm, read, 'whole'), 3)} | {fmt(mean(sets, arm, read, 'psnr'), 1)} "
            f"{fmt(mean(sets, arm, read, 'l24'), 1)} {mean(sets, arm, read, 'bytes') / 1e6:5.1f}")


HEAD = ("arm   size of the row              detail at 8     24    120 | fur flicker: judged, own still px, all px | sign    x base leaves "
        " whole |  PSNR  luma24  MB")


def block(title, sets, console=False):
    print(title)
    print(HEAD)
    for arm in ARMS:
        if (sets[0], arm, "out") not in R:
            continue
        base = "H" if arm in ("HA2", "HC") else "K"
        if big(arm):
            print(line(sets, arm, "back", base))
        print(line(sets, arm, "out", base))
    if (sets[0], "asis", "out") in R:
        print(line(sets, "asis", "out", "K") + "   (the source clip itself, no second encode)")
    if console:
        cs = tuple("c" + s[1:] for s in sets)
        print(line(cs, "asis", "out", "asis").replace("asis ", "TTC  ", 1) + "   (TT Console as delivered)")
        print(line(cs, "K", "out", "asis").replace("K    ", "TTC-K", 1) + "   (TT Console through the control's decode and encode)")
    print()


print("task 1414: an EXPORT-STEP CANDIDATE for old Eros (served h3-10eros). Rule: RULE-POSTSTEP.txt. BOX=100,330,320,240 MARGIN=16.")
print("Not the 12-05 blur rule (raw export against TT Console less 0.3): no row here counts for it.")
print("detail = head-fur detail against the start picture's same window. fur flicker judged = on the control's still pixels")
print("(1344x768 rows) or the clip's own (1614x922 rows, control, TT Console). sign x base = sign-text flicker over the control's")
print("(over H's for HA2 and HC). PSNR = luma against the control, frames 8..last. MB = file size of the 10 s clip.\n")
block("S3, JUDGED: served seeds 42/43/44 from the raw mp4, three-seed mean", S3, console=True)
for s in S3:
    block(f"S3, seed {s[1:]} alone", (s,), console=True)
block("L44, check: seed 44 from the lossless frames, one encode", ("l44",))
block("CARD, beside: the card's CPU clip (seed 44, 39 frames; flicker over frames 8..38, not comparable with 243-frame rows)", ("card",))

con = mean(("c42", "c43", "c44"), "asis", "out", "fl_own")
still_min = min(R[k]["still_pct"] for k in R if k[0] in S3 + ("c42", "c43", "c44") and k[1] in ("K", "asis"))
allpx = still_min < 5
if allpx:
    con = mean(("c42", "c43", "c44"), "asis", "out", "fl_all")
print(f"Lines. P2: fur flicker, three-seed mean, not above TT Console's {con:.3f} (lowest still share of the window {still_min:.1f}%"
      f"{': under 5%, all pixels judge' if allpx else ''}). P3: sign-text flicker under 1.03 x the base's. P3x: P3 on L44.")
verdict = {}
for arm in ARMS[1:]:
    if arm == "H":
        continue
    base = "H" if arm in ("HA2", "HC") else "K"
    reads = ["back", "out"] if big(arm) else ["out"]
    p2 = [(mean(S3, arm, rd, "fl_all") if allpx else mean(S3, arm, rd, "fl_own" if (rd == "out" and big(arm)) else "fl_ctl")) for rd in reads]
    p3 = [mean(S3, arm, rd, "sign") / mean(S3, base, "out", "sign") for rd in reads]
    p3x = [R[("l44", arm, rd)]["sign"] / R[("l44", base, "out")]["sign"] for rd in reads]
    ok2, ok3, ok3x = max(p2) <= con, max(p3) < 1.03, max(p3x) < 1.03
    verdict[arm] = {"P2": ok2, "P3": ok3, "P3x": ok3x, "p2": max(p2), "p3": max(p3), "p3x": max(p3x)}
    p1 = look.get(arm, "look not written yet")
    allok = ok2 and ok3 and ok3x and p1.startswith("holds")
    print(f"{arm:5s} {VF[arm]:22s} P2 {'holds' if ok2 else 'FAILS'} ({max(p2):.3f})  P3 {'holds' if ok3 else 'FAILS'} (x{max(p3):.3f})  "
          f"P3x {'holds' if ok3x else 'FAILS'} (x{max(p3x):.3f})  P1 {p1}  => {'PASS' if allok else 'no pass'}")
json.dump(verdict, open(f"{D}/verdict-numbers.json", "w"), indent=1)
