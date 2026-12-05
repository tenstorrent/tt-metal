#!/usr/bin/env python3
"""t1312: longest run of samples in a row at full scale, per channel (the reading of RULE-SHAPES.txt (ii) c
from message id 3135). Usage: runs1312.py <audio .aud.npy | .mp4> ...   (an mp4 is decoded with ffmpeg to f32)"""
import json
import subprocess
import sys

import numpy as np

THR = (1.0, 0.9999, 0.999, 0.99)  # 1.0 is full scale; 0.999 is the measuring script's "clipped" bound


def load(p):
    if p.endswith(".npy"):
        a = np.load(p).astype(np.float64)
        a = a.reshape(-1, a.shape[-1]) if a.ndim > 2 else a
        if a.ndim == 2 and a.shape[0] < a.shape[1]:
            a = a.T
        return a.reshape(len(a), -1), "saved before export"
    ch = int(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels", "-of", "csv=p=0", p]).split()[0])  # fmt: skip
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", p, "-map", "0:a:0", "-f", "f32le", "-"])
    return np.frombuffer(raw, "<f4").astype(np.float64).reshape(-1, ch), "exported mp4 (AAC, decoded)"


def longest(mask):
    """Longest run of True and the index it starts at."""
    if not mask.any():
        return 0, None
    d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    i = int(np.argmax(e - s))
    return int(e[i] - s[i]), int(s[i])


for p in sys.argv[1:]:
    a, kind = load(p)
    row = {"file": p.rsplit("/", 1)[-1], "source": kind, "samples": len(a), "channels": a.shape[1], "peak": round(float(np.abs(a).max()), 6)}  # fmt: skip
    for t in THR:
        per = []
        for c in range(a.shape[1]):
            m = np.abs(a[:, c]) >= t
            n, at = longest(m)
            per.append({"channel": c, "samples_at_or_over": int(m.sum()), "longest_run": n, "run_starts_at": at})
        row[f">={t}"] = per
    print(json.dumps(row))
