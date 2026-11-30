#!/usr/bin/env python3
"""findwin.py SHEET.png ROW CLIP: where in CLIP the 96x96 crop of row ROW (0-based) of a look.py sheet was taken.
A look.py row is 8 crops of frames 100..107 at 3x nearest; this matches crop 1 (frame 101; the label covers a corner
of crop 0) against frame 101 of the clip and prints x, y and the match score (1.0 = the same pixels)."""
import subprocess, sys
import cv2
import numpy as np

sheet, row, clip = sys.argv[1], int(sys.argv[2]), sys.argv[3]
im = cv2.imread(sheet)[:, :, ::-1]
tile = im[row * 288 + 1 : row * 288 + 288 : 3, 288 + 1 : 576 : 3].astype(np.float32)
p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0", clip], capture_output=True, text=True)
w, h = (int(x) for x in p.stdout.strip().split(",")[:2])
raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "select=eq(n\\,101)", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
frame = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)[0].astype(np.float32)
res = cv2.matchTemplate(frame, tile, cv2.TM_SQDIFF)
_, _, loc, _ = cv2.minMaxLoc(res)
x, y = loc
err = float(np.abs(frame[y : y + 96, x : x + 96] - tile).mean())
print({"clip": clip.rsplit("/", 1)[-1], "row": row, "x": x, "y": y, "mean_abs_err": round(err, 3), "size": [w, h]})
