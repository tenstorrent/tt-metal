#!/usr/bin/env python3
"""t1018: first-pass compare of this job's clips with job 276's of the same arm and seed (task 1006, head 0d828f26e65b):
luma PSNR and PCC per frame (every 3rd frame), audio cosine, file hash, and per seed a strip image (rows: this job's
default clip, job 276's default clip; 4 frames at half size). The yardstick line is job 276's own default clip against
its H3_SOL_COUNT_LOWRES=0 clip of the same seed: what one changed forward does to a clip. CPU only, nothing is judged.
usage: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1018/cmp1018.py <new out> <job 276 out> <strip folder>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H = 1344, 768
FRAMES = (0, 80, 160, 242)


def luma(path, step=3):
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"select=not(mod(n\\,{step}))", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H, W)


def frames(path):
    sel = "+".join(f"eq(n\\,{i})" for i in FRAMES)
    out = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"select={sel},scale={W // 2}:{H // 2}", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, check=True).stdout
    return np.frombuffer(out, np.uint8).reshape(-1, H // 2, W // 2, 3)


def psnr_pcc(a, b):
    psnr, pcc = [], []
    for x, y in zip(a, b):
        x, y = x.astype(np.float32), y.astype(np.float32)
        psnr.append(float(10 * np.log10(255.0**2 / max(float(np.mean((x - y) ** 2)), 1e-9))))
        pcc.append(float(np.corrcoef(x.ravel(), y.ravel())[0, 1]))
    return {"frames": [len(a), len(b)], "psnr_mean": round(float(np.mean(psnr)), 2), "psnr_min": round(min(psnr), 2),
            "pcc_mean": round(float(np.mean(pcc)), 4), "pcc_min": round(min(pcc), 4)}


def cosine(pa, pb):
    a, b = (np.load(str(p)[:-4] + ".audio.npy").astype(np.float64).ravel() for p in (pa, pb))
    m = min(len(a), len(b))
    return round(float(a[:m] @ b[:m] / max(np.linalg.norm(a[:m]) * np.linalg.norm(b[:m]), 1e-12)), 4)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]


new, ref, strips = (Path(p) for p in sys.argv[1:4])
strips.mkdir(parents=True, exist_ok=True)
for seed in range(5):
    n = {arm: new / f"{arm}_s{seed}.mp4" for arm in ("sol", "def")}
    r = {arm: ref / f"{arm}_s{seed}.mp4" for arm in ("sol", "def")}
    lr = {arm: luma(r[arm]) for arm in r}
    row = {"seed": seed, "yardstick job 276 default vs its count-lowres-0": psnr_pcc(lr["sol"], lr["def"])}
    for arm, name in (("sol", "default"), ("def", "count-lowres-0")):
        if not n[arm].exists():
            row[name] = "no clip"
            continue
        row[name] = {**psnr_pcc(luma(n[arm]), lr[arm]), "audio_cosine": cosine(n[arm], r[arm]), "same_file": sha(n[arm]) == sha(r[arm])}
    if n["sol"].exists():
        sheet = np.concatenate([np.concatenate(list(frames(p)), axis=1) for p in (n["sol"], r["sol"])], axis=0)
        Image.fromarray(sheet).save(strips / f"strip_s{seed}.png")
        row["strip"] = str(strips / f"strip_s{seed}.png")
    print("CMP " + json.dumps(row), flush=True)
