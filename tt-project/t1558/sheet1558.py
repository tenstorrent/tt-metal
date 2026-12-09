#!/usr/bin/env python3
"""sheet1558.py: the look of task 1558's rule. For each clip a row of centre crops of frames 59, 60, 61, 83, 84, 85
with the step into that frame written on it (step1553's phase-correlation shift and its ratio to the 12 neighbours
each side), a fixed yellow line to judge the shift by eye, and a plot of the step of every frame.
  sheet1558.py <step.json> <out dir> <label>=<row title> ...
"""
import json
import subprocess
import sys

import cv2
import numpy as np

FR = [59, 60, 61, 83, 84, 85]
CW, CH = 400, 300


def frames(path, w, h):
    sel = "+".join(f"eq(n\\,{f})" for f in FR)
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vf", f"select='{sel}'", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    assert len(a) == len(FR), (path, len(a))
    return a


def ratio(mag, i):
    nb = np.r_[mag[max(0, i - 12):i], mag[i + 1:i + 13]]
    return mag[i] / np.median(nb)


def main():
    d = json.load(open(sys.argv[1])); out = sys.argv[2]
    rows = []; curves = {}
    for arg in sys.argv[3:]:
        lab, title = arg.split("=", 1); c = d[lab]; w, h = c["size"]
        mag = np.array([np.hypot(p[0], p[1]) for p in c["pc"]])  # index i = step into frame i + 1
        curves[title] = mag
        fs = frames(c["path"], w, h); x0, y0 = (w - CW) // 2, (h - CH) // 2
        tiles = []
        for f, im in zip(FR, fs):
            t = im[y0:y0 + CH, x0:x0 + CW].copy()
            cv2.line(t, (CW // 2, 0), (CW // 2, CH), (0, 255, 255), 1)
            txt = f"f{f}: step {mag[f - 1]:.1f} px, {ratio(mag, f - 1):.2f}x"
            cv2.rectangle(t, (0, 0), (CW, 24), (0, 0, 0), -1)
            cv2.putText(t, txt, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(t)
        bar = np.zeros((26, CW * len(FR), 3), np.uint8)
        cv2.putText(bar, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
        rows += [bar, np.hstack(tiles)]
    cv2.imwrite(f"{out}/sheet-frames-59-61-83-85.png", np.vstack(rows))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4), dpi=110)
    for title, mag in curves.items():
        ax.plot(range(1, len(mag) + 1), mag, lw=1.3, label=title)
    for f in (60, 84, 108):
        ax.axvline(f, color="grey", lw=0.6, ls=":")
    ax.set_xlabel("frame"); ax.set_ylabel("camera step into the frame (px)"); ax.set_ylim(0, None)
    ax.set_title("Flash 6 forwards, pan prompt 'mo', seed 44, 124 frames, 1344x768: step of each frame"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(f"{out}/step-per-frame.png")
    for title, mag in curves.items():
        print(title, "| median", round(float(np.median(mag)), 2), "|", ", ".join(f"f{f} {mag[f-1]:.1f} px {ratio(mag, f-1):.2f}x" for f in (59, 60, 61, 83, 84, 85, 107, 108, 109)))


main()
