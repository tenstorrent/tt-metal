#!/usr/bin/env python3
"""ftypes.py (task 1397): picture types (I, P, B) of every clip in clips.txt, in presentation order, and the types
at the VAE chunk starts. Read only on the clips. One ffprobe at a time.
A chunk start is decode frame 17k (k >= 2, as joins.py reads frames 24 on); the chunk step is the change into it,
and the fade is frames 17k..17k+4.
SHIFT = how many frames the file holds ahead of the decode's frame 0 (set per clip by aligncheck.py's result):
the six served mp4s hold 243 frames (a full decode to rawvideo repeats the first, so joins.py's OFF is 1 there but
SHIFT is 0); the drop1 clips hold decode frames 1..242 (SHIFT -1); else SHIFT = the clip's OFF.
usage: ftypes.py clips.txt OUT.txt"""
import collections
import re
import subprocess
import sys

clips, out = sys.argv[1:3]
SERVED = re.compile(r"^(hf|lx)-s4[234]$")
lines = []
for line in open(clips):
    if line.startswith("#") or not line.strip():
        continue
    p = [x.strip() for x in line.split("|")]
    label, off, path = p[0], int(p[1]), p[2]
    if path.endswith(".yuv"):
        continue
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pict_type",
                        "-of", "compact=p=0:nk=0", path], capture_output=True, text=True).stdout
    types = "".join(re.findall(r"pict_type=([IPB])", r))
    if not types:
        lines.append(f"FT {label} | OFF {off} | no frame types read (ffprobe gave: {r[:80]!r})")
        continue
    shift = 0 if SERVED.match(label) else (-1 if "drop1" in label else off)
    starts = [17 * k + shift for k in range(2, 15) if 17 * k + shift + 4 < len(types)]
    at = "".join(types[i] for i in starts)
    fade = "".join(types[i + j] for i in starts for j in range(1, 5))
    allc, atc, fc = collections.Counter(types), collections.Counter(at), collections.Counter(fade)
    n = len(types)
    lines.append(f"FT {label} | OFF {off} SHIFT {shift} | frames in file {n} | whole clip I {allc['I']} P {allc['P']} B {allc['B']} "
                 f"(B {100 * allc['B'] / n:.0f}%) | at the {len(at)} chunk starts (file frames {starts[0]}, {starts[1]}, ..): {at} "
                 f"= I {atc['I']} P {atc['P']} B {atc['B']} (B {100 * atc['B'] / len(at):.0f}%) | the 4 fade frames after each: "
                 f"I {fc['I']} P {fc['P']} B {fc['B']} (B {100 * fc['B'] / len(fade):.0f}%) | {types}")
open(out, "w").write("\n".join(lines) + "\n")
print("FT done", len(lines), "clips")
