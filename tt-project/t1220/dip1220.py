#!/usr/bin/env python3
"""dip1220.py LABEL=DIR [...]: where the softer start of a levelled clip shows (task #1220, CPU only, read only).
For each chained clip c2..cN in DIR: the chat's detail measure D (stat8.py's) of the clip before's last frame and of this
clip's frames 0, 2, 4, 6, 8, 12, 16, 24, and the mean abs grey change from the last frame before to frame 0 (the cut) and
from frame 0 to frame 8 (the pin's blend). Run through fasth3-cpu with the serving venv's python -I."""
import os, subprocess, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1215"))
from stat8 import lap, REF, W, H
from PIL import Image

PICK = [0, 2, 4, 6, 8, 12, 16, 24]


def frames(clip, head=None):
    cmd = ["ffmpeg", "-v", "error", "-threads", "4"] + (["-sseof", "-0.5"] if head is None else []) + ["-i", clip]
    cmd += (["-frames:v", str(head)] if head else []) + ["-vf", f"scale={W}:{H}", "-pix_fmt", "gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True, stdin=subprocess.DEVNULL).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def main():
    ref = lap(np.asarray(Image.open(REF).convert("L").resize((W, H), Image.LANCZOS)))
    print("D of the last frame before, then of frames " + " ".join(map(str, PICK)) + "; cut = change last frame -> frame 0; blend = change frame 0 -> frame 8")
    for arg in sys.argv[1:]:
        label, d = arg.split("=", 1)
        print(f"{label}")
        i = 2
        while os.path.exists(f"{d}/c{i}.mp4"):
            last = frames(f"{d}/c{i - 1}.mp4")[-1]
            f = frames(f"{d}/c{i}.mp4", head=25)
            cut = float(np.abs(f[0].astype(np.int16) - last.astype(np.int16)).mean())
            blend = float(np.abs(f[8].astype(np.int16) - f[0].astype(np.int16)).mean())
            print(f"  clip {i}: before {lap(last) / ref:.2f} | " + " ".join(f"{lap(f[k]) / ref:.2f}" for k in PICK) + f" | cut {cut:.2f} blend {blend:.2f}", flush=True)
            i += 1


if __name__ == "__main__":
    main()
