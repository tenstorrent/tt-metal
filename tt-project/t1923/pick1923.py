# Task 1923: the low-motion frame of each seed (the frame whose 9-frame window has the least mean |frame - previous|
# at 672x384 grey, summed over arms a, d, e at sharpen 0; frames 24..234), and one full-size PNG of arm a there to
# place the crops. Project host, CPU, under fasth3-cpu.
#   pick1923.py <clips folder> <out folder>
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure1923 import read_gray

D, O = sys.argv[1], sys.argv[2]
os.makedirs(O, exist_ok=True)
pick = {}
for seed in (42, 43, 44):
    tot = 0
    for arm in ("a", "d", "e"):
        g = read_gray(os.path.join(D, f"{arm}-s{seed}-u00.mp4"), size=(672, 384)).astype(np.float32)
        tot = tot + np.abs(g[1:] - g[:-1]).mean(axis=(1, 2))  # index i: frame i+1 against i
    win = np.convolve(tot, np.ones(9) / 9, mode="same")
    lo = 24 + int(np.argmin(win[24:230]))
    pick[seed] = {"frame": lo + 1, "window_motion": round(float(win[lo]) / 3, 4), "clip_motion": round(float(tot.mean()) / 3, 4)}
    out = os.path.join(O, f"look-a-s{seed}-f{lo + 1}.png")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", os.path.join(D, f"a-s{seed}-u00.mp4"), "-vf", f"select=eq(n\\,{lo + 1})", "-frames:v", "1", out], check=True)
json.dump(pick, open(os.path.join(O, "pick.json"), "w"))
print("T1923 PICK " + json.dumps(pick))
