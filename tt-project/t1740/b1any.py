#!/usr/bin/env python3
"""b1any.py <printed rows of dark.py or of a copy with another last frame>...: line B1 of tt-project/t1712/RULE.txt
read as tt-project/t1712/tmp/lines2dp.py reads it, for whatever frames the rows hold (a 107-frame clip has frame 96
in place of 120, a 39-frame clip its own last frame).
  pic                = 16 + 0.8588 * picture mean (601 full)       the picture's mean in the clip's limited range
  offset at frame 0  = (mean Y of frame 0 - pic) * 255/219         full-range grey levels
  offset at frame N  = offset at frame 0 + (a*Y0 + b - Y0) * 255/219 with the still-pixel fit of frame N on frame 0
  ends               = the fit's dark-end and bright-end offsets * 255/219
It prints numbers and holds/MISSED against the bar of 2.0; no verdict.
"""
import re, sys
K = 255.0 / 219.0
for path in sys.argv[1:]:
    clips, cur = [], None
    for l in open(path):
        if "tags range=" in l:
            cur = {"clip": l.split()[0], "fits": {}}
            clips.append(cur)
        elif cur is None:
            continue
        elif "mean Y / U / V" in l:
            cur["y"] = {int(a): float(b) for a, b in re.findall(r"f(\d+) ([\d.]+)/", l)}
        elif "frame 0 vs start picture" in l:
            m = re.search(r"601 full: Y0 = ([\d.]+)\*pic ([+-][\d.]+).*picture mean 601 ([\d.]+)", l)
            cur["f0"] = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        elif "vs frame 0 on still pixels" in l:
            m = re.search(r"frame (\d+)\s+vs frame 0 on still pixels: Y = ([\d.]+)\*Y0 ([+-][\d.]+)\s+\(dark end ([+-][\d.]+) at Y0=30, bright end ([+-][\d.]+)", l)
            cur["fits"][int(m.group(1))] = tuple(float(m.group(i)) for i in (2, 3, 4, 5))
    print("== " + path)
    for c in clips:
        if "y" not in c or "f0" not in c:
            continue
        pic = 16 + 0.8588 * c["f0"][2]
        y0 = c["y"][0]
        off = {0: (y0 - pic) * K}
        for n, (a, b, d, br) in sorted(c["fits"].items()):
            off[n] = off[0] + (a * y0 + b - y0) * K
        ends = [(n, d * K, br * K) for n, (a, b, d, br) in sorted(c["fits"].items())]
        worst = max([abs(v) for v in off.values()] + [max(abs(d), abs(br)) for _, d, br in ends])
        print("  %-36s B1 offset %s | ends dark/bright %s | f0 fit %.3f*pic %+.1f | worst %.2f (%s)" % (
            c["clip"][:36], " ".join("f%d %+.2f" % (n, v) for n, v in sorted(off.items())),
            " ".join("f%d %+.2f/%+.2f" % e for e in ends), c["f0"][0], c["f0"][1], worst, "holds" if worst <= 2.0 else "MISSED"))
