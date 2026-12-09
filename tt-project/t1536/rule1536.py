#!/usr/bin/env python3
"""rule1536.py BGSHIFT.json: RULE.txt's three conditions per clip and window, from bgshift1446.py's rows.
1. sway: the largest shift of the window against frame 24 (track_max), bar 3.0 px
2. held: the longest run of frames in a row whose shift is 3.0 px or more, bar 12 frames
3. moved as a whole: flicker with the shift taken out is lower than the flicker
It prints the rows and which conditions hold; the answer is given only after the videos and crops agree."""
import json
import sys

BAR, RUN = 3.0, 12
res = json.load(open(sys.argv[1]))
for name, clip in res.items():
    for key, row in clip.items():
        if key == "frames":
            continue
        size = [(dx * dx + dy * dy) ** 0.5 for dx, dy in row["track_series"]]
        best = cur = 0
        start = at = None
        for i, s in enumerate(size):
            if s >= BAR:
                if cur == 0:
                    start = i
                cur += 1
                if cur > best:
                    best, at = cur, start
            else:
                cur = 0
        c1 = row["track_max"] >= BAR
        c2 = best >= RUN
        c3 = row["flicker_shift_out"] < row["flicker"]
        if c1 and c2 and c3:
            read = "moves as a camera move (all three hold)"
        elif c1:
            read = "repaints or jumps, not a camera move (3.0 px or more, but condition 2 or 3 fails)"
        elif row["track_max"] <= 0.5:
            read = "holds still (0.5 px or less)"
        else:
            read = "under 3.0 px: moves the background by %.2f px" % row["track_max"]
        print("RULE %-8s %-6s sway %.2f px at frame %d (1: %s) | 3.0 px or more for %d frames in a row%s (2: %s) | "
              "flicker %.4f, shift out %.4f (3: %s) | %s" % (
                  name, key, row["track_max"], row["track_max_at"], "yes" if c1 else "no", best,
                  " from frame %d" % (at + 24) if best else "", "yes" if c2 else "no",
                  row["flicker"], row["flicker_shift_out"], "yes" if c3 else "no", read))
