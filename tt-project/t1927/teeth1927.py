# Task 1927: the teeth of arms a (3+1 Euler) and b (3+1 LCM) on the none exports (first generation, hqdn3d only),
# and the head shift and brightness of frames 0 to 8 against the start picture.
#   picks   six frames a seed, the same frame numbers in both arms, by teeth pixels (task 1923's count: mouth-box
#           pixels with min(r, g, b) > 185), score = the smaller count of the two arms, frames 24..238, greedy with
#           at least 20 frames between picks. Written to picks.json before any crop is made.
#   crops   3x nearest-neighbour crops of the mouth box at each pick, one sheet a seed (row a, row b).
#   rows    per arm and seed: teeth pixels at the picks, and the mouth box's shimmer over frames 24..238
#           (task 1923's shimmer measure with the 5x5 mean taken inside the crop), on all crop pixels and on teeth
#           pixels alone.
#   head    task 1260's block match (HEAD window of the start picture found in frame t, whole pixels, each of dx, dy
#           within -24..24, least mean squared error, ties to the smaller shift; dy > 0 is down), D = largest
#           down-shift over frames 1-8; brightness = mean grey of frame t minus the start picture's, whole frame
#           and inside the head window. HEAD was picked from the picture alone before any clip was read (NOTES.md).
#           Luma lines are read on raw clips; the serving host corrects them for users.
#   teeth1927.py <clips folder> <crops folder> <start picture>
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import uniform_filter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "t1923"))
import measure1923 as m  # noqa: E402

MOUTH = (608, 280, 160, 80)  # task 1923's mouth box, x y w h
HEAD = (576, 136, 224, 208)
SEEDS, ARMS = (42, 43, 44), ("a", "b")
CLIPS, CROPS, PIC = sys.argv[1], sys.argv[2], sys.argv[3]


def mouth_rgb(path):
    x, y, w, h = MOUTH
    cmd = m.FF + ["-i", path, "-vf", f"crop={w}:{h}:{x}:{y}", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    p = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, h, w, 3)


def shimmer(rgb, mask):
    g = rgb[24:239].astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    hp = g - uniform_filter(g, size=(1, 5, 5), mode="reflect")
    d2 = np.abs((hp[:-2] + hp[2:]) / 2 - hp[1:-1])
    k = mask[24:239][1:-1]
    return round(float(d2.mean()), 4), round(float(d2[k].mean()), 4) if k.any() else None


def shift(a0, yt):
    x0, y0, w, h = HEAD
    best = None
    for dy in range(-24, 25):
        for dx in range(-24, 25):
            e = float(np.mean((yt[y0 + dy : y0 + dy + h, x0 + dx : x0 + dx + w] - a0) ** 2))
            key = (e, dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return best[1], best[2]


os.makedirs(CROPS, exist_ok=True)
rgb = {(a, s): mouth_rgb(os.path.join(CLIPS, f"{a}-s{s}-u00.mp4")) for s in SEEDS for a in ARMS}
teeth = {k: v.min(axis=3) > 185 for k, v in rgb.items()}
picks = {}
for s in SEEDS:
    n = {a: teeth[(a, s)].sum(axis=(1, 2)) for a in ARMS}
    score = np.minimum(n["a"], n["b"]).astype(np.int64)
    score[:24] = -1
    score[239:] = -1
    got = []
    for f in np.argsort(-score, kind="stable"):
        if score[f] >= 0 and all(abs(int(f) - g) >= 20 for g in got):
            got.append(int(f))
        if len(got) == 6:
            break
    got.sort()
    picks[str(s)] = {"frames": got, "teeth_px": {a: [int(n[a][f]) for f in got] for a in ARMS}}
with open(os.path.join(CROPS, "picks.json.tmp"), "w") as f:
    json.dump({"rule": "min over arms a, b of mouth-box pixels with min(r,g,b) > 185; frames 24..238; six picks at least 20 frames apart", "picks": picks}, f, indent=1)
os.replace(os.path.join(CROPS, "picks.json.tmp"), os.path.join(CROPS, "picks.json"))
print("T1927 PICKS " + json.dumps(picks), flush=True)

x, y, w, h = MOUTH
for s in SEEDS:
    fr = picks[str(s)]["frames"]
    sheet = Image.new("RGB", (60 + len(fr) * (3 * w + 8), 24 + 2 * (3 * h + 8)), "white")
    d = ImageDraw.Draw(sheet)
    for j, f in enumerate(fr):
        d.text((60 + j * (3 * w + 8) + 4, 6), f"frame {f}", fill="black")
    for i, a in enumerate(ARMS):
        d.text((4, 24 + i * (3 * h + 8) + 3 * h // 2), f"{a}: " + ("Euler" if a == "a" else "LCM"), fill="black")
        for j, f in enumerate(fr):
            c = Image.fromarray(rgb[(a, s)][f]).resize((3 * w, 3 * h), Image.NEAREST)
            c.save(os.path.join(CROPS, f"teeth-{a}-s{s}-f{f}.png"))
            sheet.paste(c, (60 + j * (3 * w + 8), 24 + i * (3 * h + 8)))
    sheet.save(os.path.join(CROPS, f"sheet-teeth-s{s}.png"))

pic = m.read_gray(PIC)[0]
x0, y0, w0, h0 = HEAD
a0 = pic[y0 : y0 + h0, x0 : x0 + w0]
rows = []
for s in SEEDS:
    for a in ARMS:
        p = os.path.join(CLIPS, f"{a}-s{s}-u00.mp4")
        sm_all, sm_teeth = shimmer(rgb[(a, s)], teeth[(a, s)])
        yy = m.read_gray(p, first=0, last=8)
        sh = [shift(a0, yy[t]) for t in range(9)]
        row = {
            "arm": a,
            "seed": s,
            "teeth_px_at_picks": picks[str(s)]["teeth_px"][a],
            "mouth_shimmer_24_238": sm_all,
            "teeth_shimmer_24_238": sm_teeth,
            "shift_dx": [v[0] for v in sh],
            "shift_dy": [v[1] for v in sh],
            "D_1_8": max(0, max(v[1] for v in sh[1:])),
            "bright_frame": [round(float(yy[t].mean() - pic.mean()), 2) for t in range(9)],
            "bright_head": [round(float(yy[t][y0 : y0 + h0, x0 : x0 + w0].mean() - a0.mean()), 2) for t in range(9)],
        }
        rows.append(row)
        print("T1927 TEETH " + json.dumps(row), flush=True)
with open(os.path.join(CROPS, "teeth.jsonl.tmp"), "w") as f:
    f.write("".join(json.dumps(r) + "\n" for r in rows))
os.replace(os.path.join(CROPS, "teeth.jsonl.tmp"), os.path.join(CROPS, "teeth.jsonl"))
print("T1927 TEETH DONE", flush=True)
