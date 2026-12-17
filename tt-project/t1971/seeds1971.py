#!/usr/bin/env python3
"""Task 1971: seeds 45-50 on the two seed-43 lines (update of 16:03 PST 12-16, message id 6722), read by the lines
that NOTES.md wrote at 16:22 PST 12-16, before the job existed (never rewritten, message id 1701).

    python3 seeds1971.py <job out dir> [<read dir>]

fl10p4x  flick1923 still quarter, on minus off, worse = higher: bar 0.004 (off's SD over seeds 42-44, 0.00384)
st6x     hair share at frame 120, on minus off, worse = lower: bar 0.034 (0.03386)
Pass: the mean inside the bar, at most 1 of the 6 seeds past the bar, no seed past twice the bar.
Before a line counts, per seed: both arms timed with the same seed, shift and frames; the on arm (switch unset) took
the device step from the tree's table (lcm_on_device [True]), the off arm (=0) did not ([False]); the two clips differ.
A seed that fails this is to be rendered again, not dropped: the line then reads 'not judged'.
"""
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
read = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/home/smarton/fasth3/data/t1971/read")
SEEDS = (45, 46, 47, 48, 49, 50)
SHEETS = "/home/smarton/fasth3/private/lcm-device-step-cells"
LINES = (  # cell, the line's name, the note's head, worse direction, bar, digits, the value of one side of a row
    ("fl10p4x", "flick1923 still quarter", "VERDICT fl10p4 flicker 45-50:", +1, 0.004, 4,
     lambda side: side["flick1923"]["still_quarter"]),
    ("st6x", "hair share f120", "VERDICT st6 hair 45-50:", -1, 0.034, 3, lambda side: side["bands"]["120"]["hair"]),
)
clips = {}
if (out / "clips.jsonl").exists():
    for line in open(out / "clips.jsonl"):
        r = json.loads(line)
        if r.get("row") == "clip" and r.get("kind") == "timed":
            clips[(r["arm"], r["seed"])] = r
print("luma lines are read on raw clips; the serving host corrects them for users")
rc = 0
for cell, name, head, worse, bar, n, value in LINES:
    bad = []
    for s in SEEDS:
        off, on = clips.get((cell + "-off", s)), clips.get((cell + "-on", s))
        if not off or not on:
            bad.append("s%d: %s arm not timed" % (s, "off" if not off else "on"))
            continue
        if (off["shift"], off["frames"]) != (on["shift"], on["frames"]):
            bad.append("s%d: shift or frames differ" % s)
        if off.get("lcm_on_device") != [False] or on.get("lcm_on_device") != [True]:
            bad.append("s%d: device step off %s, on %s" % (s, off.get("lcm_on_device"), on.get("lcm_on_device")))
        if off["sha"] == on["sha"]:
            bad.append("s%d: the two clips are the same bytes" % s)
        if "MINIMAX_H3_LCM_DEVICE_STEP" in on["env"] or off["env"].get("MINIMAX_H3_LCM_DEVICE_STEP") != "0":
            bad.append("s%d: switch off arm %r, on arm %r" % (s, off["env"].get("MINIMAX_H3_LCM_DEVICE_STEP"),
                                                             on["env"].get("MINIMAX_H3_LCM_DEVICE_STEP", "unset")))
    rows = {}
    f = read / cell / ("rows-%s.jsonl" % cell)
    if f.exists():
        for line in open(f):
            r = json.loads(line)
            L, R = r["names"]
            rows[int(r["tag"].rsplit("-s", 1)[1])] = (value(r[L]), value(r[R]))
    bad += ["s%d: no rows" % s for s in SEEDS if s not in rows]
    print("\n%s  (%s, on minus off, bar %s%g, twice the bar %s%g)" % (cell, name, "+-"[worse < 0], bar, "+-"[worse < 0], 2 * bar))
    d = {}
    for s in SEEDS:
        if s in rows:
            x, y = rows[s]
            d[s] = y - x
            over = d[s] * worse > bar
            print("  seed %d: off %.*f, on %.*f, on - off %+.*f%s   pair %s/%s/%s-s%d.mp4" % (
                s, n, x, n, y, n, d[s], "" if not over else "  PAST TWICE THE BAR" if d[s] * worse > 2 * bar else "  past the bar",
                SHEETS, cell, cell, s))
    if bad:
        rc = 1
        print("  not judged: " + "; ".join(bad))
        print("%s not judged (%d of 6 seeds read)" % (head, len(d)))
        continue
    mean = sum(d.values()) / len(d)
    past = [s for s in SEEDS if d[s] * worse > bar]
    twice = [s for s in SEEDS if d[s] * worse > 2 * bar]
    ok = mean * worse <= bar and len(past) <= 1 and not twice
    print("  mean %+.*f (%s the bar), seeds past the bar %d of 6 (%s), past twice the bar %d (%s)" % (
        n, mean, "inside" if mean * worse <= bar else "past", len(past), " ".join("s%d" % s for s in past) or "none",
        len(twice), " ".join("s%d" % s for s in twice) or "none"))
    print("%s %s" % (head, "pass" if ok else "miss"))
sys.exit(rc)
