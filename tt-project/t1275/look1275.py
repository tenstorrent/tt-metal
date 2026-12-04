"""look1275.py: numbers beside the eye read of task 1275 (CPU only, run with -I through fasth3-cpu).

Per clip, on the x264 crf 17 exports decoded back: the largest frame-to-frame change of the mean level and of the pixels
(a flash shows as a spike), and tiles of the with-step videos for the look. Also twin against ltx-rt's own clip (job 477).
"""
import json
import subprocess
from pathlib import Path

import numpy as np

C = Path("/home/smarton/fasth3/data/t1275/out/cmp")
PAGE = Path("/home/smarton/fasth3/private/lx-ref-dark/shift")
L = Path("/home/smarton/fasth3/data/t1275/tmp/look")
W, H = 1344, 768


def dec(k):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(C / f"{k}-crf17.mp4"), "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


out = {}
keep = {}
for k in ("ours", "S", "twin", "main", "mainc"):
    y = dec(k)
    m = y.reshape(len(y), -1).mean(1)
    step = np.array([float(np.mean(np.abs(y[t].astype(np.int16) - y[t - 1].astype(np.int16)))) for t in range(1, len(y))])
    dm = np.abs(np.diff(m))
    med = float(np.median(step))
    out[k] = {"frames": int(len(y)), "level_step_max": [round(float(dm.max()), 2), int(dm.argmax()) + 1],
              "level_step_max_after_8": [round(float(dm[8:].max()), 2), int(dm[8:].argmax()) + 9],
              "pixel_step_median": round(med, 2), "pixel_step_max": [round(float(step.max()), 2), int(step.argmax()) + 1],
              "pixel_step_max_after_8": [round(float(step[8:].max()), 2), int(step[8:].argmax()) + 9],
              "frames_over_2x_median_after_8": [int(i) + 9 for i in np.nonzero(step[8:] > 2 * med)[0]][:12]}
    if k in ("ours", "twin", "main"):
        keep[k] = y
    print(k, json.dumps(out[k]))


def pp(a, b):
    ps, pc = [], []
    for t in range(len(a)):
        x, y = a[t].astype(np.float32), b[t].astype(np.float32)
        ps.append(10 * np.log10(255.0 ** 2 / max(float(np.mean((x - y) ** 2)), 1e-9)))
        pc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    return {"psnr_mean": round(float(np.mean(ps)), 2), "psnr_min": round(float(np.min(ps)), 2), "pcc_mean": round(float(np.mean(pc)), 4)}


for a, b in (("twin", "ours"), ("twin", "main"), ("ours", "main")):
    out[f"{a}_vs_{b}"] = pp(keep[a], keep[b])
    print(a, "vs", b, json.dumps(out[f"{a}_vs_{b}"]))
json.dump(out, open(L / "look-numbers.json", "w"), indent=1)

SEL = "eq(n,1)+eq(n,3)+eq(n,6)+eq(n,8)+eq(n,24)+eq(n,60)+eq(n,120)+eq(n,150)"
for name in ("S-with-step", "ours-with-step"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(PAGE / f"{name}.mp4"), "-vf",
                    f"select='{SEL}',scale=336:384,tile=8x1", "-vsync", "0", "-frames:v", "1", str(L / f"{name}-tiles.jpg")], check=True)
for name in ("pair-S-ours", "pair-twin-main", "pair-mainc-main"):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(PAGE / f"{name}.mp4"), "-vf",
                    "select='eq(n,0)+eq(n,8)+eq(n,60)+eq(n,150)',scale=672:384,tile=2x2", "-vsync", "0", "-frames:v", "1", str(L / f"{name}-tiles.jpg")], check=True)
print("LOOK1275 done")
