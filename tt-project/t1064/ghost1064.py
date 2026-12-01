#!/usr/bin/env python3
"""ghost1064.py: look.py sheets on a moving edge (task 1064, CPU only, a quick script).

  ghost1064.py pick CLIP ...                 per clip the 96x96 window of frames 100..107 with the strongest moving edge
  ghost1064.py sheet OUT.png LABEL=CLIP:x:y ...   the chat agent's look.py, run as it is in this process (python -I)

pick: gray frames 100..107; per 96x96 window on a 48 px grid the mean of |frame difference| x |horizontal + vertical
gradient| (a fast-moving sharp edge scores high); the frame border (48 px) is left out. A blended frame shows such an
edge twice (a ghost); a frame of its own shows it once.
"""
import os
import runpy
import subprocess
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
LOOK = "/home/smarton/chat-run/look.py"


def pick(path):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", path],
                       capture_output=True, text=True, check=True)
    w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "1", "-i", path, "-vf", "select=between(n\\,100\\,107)", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True).stdout
    g = np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)
    d = np.abs(g[1:] - g[:-1])
    gy, gx = np.gradient(g[:-1], axis=(1, 2))
    s = (d * (np.abs(gx) + np.abs(gy))).mean(0)
    best = max(((float(s[y:y + 96, x:x + 96].mean()), x, y) for y in range(48, h - 143, 48) for x in range(48, w - 143, 48)))
    return best[1], best[2]


if __name__ == "__main__":
    if sys.argv[1] == "pick":
        for c in sys.argv[2:]:
            print("%s:%d:%d" % ((c,) + pick(c)), flush=True)
    elif sys.argv[1] == "sheet":
        sys.argv = [LOOK, *sys.argv[2:]]
        runpy.run_path(LOOK, run_name="__main__")
    else:
        sys.exit(__doc__)
