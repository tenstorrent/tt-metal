# Task 1923: 3x crops (nearest neighbour) of the mouth (teeth and lips) and of the knit, per seed, same frame for
# every arm of a seed. Mouth frame: the frame 24..238 with the most near-white pixels in the mouth box in every arm
# (the least arm counts), so the teeth show; knit frame: the seed's low-motion frame of pick1923.py. Writes one PNG a
# crop, one labelled sheet a seed and region, and a 3x crop video of 49 frames around the frame (x264 crf 12).
# Project host, CPU, under fasth3-cpu.
#   crops1923.py <clips folder> <out folder>
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

D, O = sys.argv[1], sys.argv[2]
FF = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-threads", "4"]
MOUTH = (608, 280, 160, 80)  # x, y, w, h at 1344x768
KNIT = (416, 548, 160, 112)
COLS = [("a", 25, "fast 3+1 Euler, sharpen 0.25 (as served)"), ("a", 10, "fast, sharpen 0.10"), ("a", 0, "fast, no sharpen"),
        ("b", 0, "3+1 LCM, no sharpen"), ("c", 0, "3+2 Euler, no sharpen"), ("d", 0, "3+2 LCM (fh3p2), no sharpen"),
        ("e", 0, "2+2 LCM (fh2p2), no sharpen"), ("d", 25, "3+2 LCM, sharpen 0.25")]
pick = json.load(open(os.path.join(O, "pick.json")))


def box_frames(path, box):
    x, y, w, h = box
    raw = subprocess.run(FF + ["-i", path, "-vf", f"crop={w}:{h}:{x}:{y}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


out = {}
for seed in (42, 43, 44):
    cache = {}
    for arm, sh, _ in COLS:
        p = os.path.join(D, f"{arm}-s{seed}-u{sh:02d}.mp4")
        cache[(arm, sh)] = (box_frames(p, MOUTH), box_frames(p, KNIT))
    score = np.stack([(cache[(arm, 0)][0].min(axis=3) > 185).sum(axis=(1, 2)) for arm in ("a", "b", "c", "d", "e")])
    low = score.min(axis=0).astype(np.float64)
    low[:24] = -1
    low[239:] = -1
    fm = int(np.argmax(low))
    fk = pick[str(seed)]["frame"]
    out[seed] = {"mouth_frame": fm, "teeth_px_per_arm": [int(v) for v in score[:, fm]], "knit_frame": fk}
    for region, idx, f, box in (("mouth", 0, fm, MOUTH), ("knit", 1, fk, KNIT)):
        w3, h3 = box[2] * 3, box[3] * 3
        sheet = Image.new("RGB", (4 * (w3 + 6) + 6, 2 * (h3 + 22) + 6), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for i, (arm, sh, label) in enumerate(COLS):
            fr = cache[(arm, sh)][idx]
            im = Image.fromarray(fr[f]).resize((w3, h3), Image.NEAREST)
            im.save(os.path.join(O, f"{region}-{arm}-s{seed}-u{sh:02d}.png"))
            cx, cy = 6 + (i % 4) * (w3 + 6), 6 + (i // 4) * (h3 + 22)
            sheet.paste(im, (cx, cy + 16))
            dr.text((cx, cy + 2), label, fill=(235, 235, 235))
            lo, hi = max(0, f - 24), min(len(fr), f + 25)
            vid = os.path.join(O, f"{region}-{arm}-s{seed}-u{sh:02d}.mp4")
            subprocess.run(FF + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{box[2]}x{box[3]}", "-r", "24", "-i", "-", "-vf", f"scale={w3}:{h3}:flags=neighbor",
                                 "-c:v", "libx264", "-preset", "veryfast", "-crf", "12", "-pix_fmt", "yuv420p", "-an", vid], input=fr[lo:hi].tobytes(), check=True)
        sheet.save(os.path.join(O, f"sheet-{region}-s{seed}.png"))
json.dump(out, open(os.path.join(O, "crops.json"), "w"))
print("T1923 CROPS " + json.dumps(out))
