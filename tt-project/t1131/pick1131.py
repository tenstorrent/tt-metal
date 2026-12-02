#!/usr/bin/env python3
"""pick1131.py CLIP: the two static windows of a clip with no fixed picture (RULE-text.txt), picked on this clip alone.
192 px windows on a 96 px grid (32 px border left out); of the quarter that moves least over frames 24..last, the most
textured is still1 and the next most textured that does not overlap it is still2. Prints T1131_WIN and T1131_REG lines
for look1131.py and each window's motion and texture."""
import json, subprocess, sys
import numpy as np

S, GRID, EDGE = 192, 96, 32
clip = sys.argv[1]
r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", clip],
                   capture_output=True, text=True, check=True)
st = json.loads(r.stdout)["streams"][0]
W, H = int(st["width"]), int(st["height"])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout
y = np.frombuffer(raw, np.uint8).reshape(-1, H, W).astype(np.float32)
mot = np.abs(y[25:] - y[24:-1]).mean(0)
m = y[len(y) // 2]
lap = np.zeros_like(m)
lap[1:-1, 1:-1] = np.abs(4 * m[1:-1, 1:-1] - m[:-2, 1:-1] - m[2:, 1:-1] - m[1:-1, :-2] - m[1:-1, 2:])
wins = [(x, yy) for yy in range(EDGE, H - EDGE - S + 1, GRID) for x in range(EDGE, W - EDGE - S + 1, GRID)]
mov = np.array([mot[yy:yy + S, x:x + S].mean() for x, yy in wins])
tex = np.array([lap[yy:yy + S, x:x + S].mean() for x, yy in wins])
still = np.argsort(mov, kind="stable")[: len(wins) // 4]
by_tex = sorted(still, key=lambda i: -tex[i])
s1 = by_tex[0]
s2 = next(i for i in by_tex[1:] if abs(wins[i][0] - wins[s1][0]) >= S or abs(wins[i][1] - wins[s1][1]) >= S)
win = {"still1": [*wins[s1], S], "still2": [*wins[s2], S]}
reg = {k: [x - EDGE, yy - EDGE, S + 2 * EDGE] for k, (x, yy, _) in win.items()}
print("T1131_WIN='%s'" % json.dumps(win))
print("T1131_REG='%s'" % json.dumps(reg))
for k, i in (("still1", s1), ("still2", s2)):
    print("%s (%d,%d,%d): motion %.2f (median of all windows %.2f), texture %.2f (median %.2f)" % (k, *wins[i], S, mov[i], np.median(mov), tex[i], np.median(tex)))
