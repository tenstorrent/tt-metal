# t832: each clip's audio judged by its own quality (the user's order in message id 1179), the default and
# the arms measured alike; nothing here compares a clip with the default's waveform.
# Usage: audioq832.py <phase dir>...   (dirs holding t2v_fox_f<fw>_<arm>_s<seed>.mp4 and .audio.npy)
#   LUFS, LRA, true peak: ffmpeg's ebur128 (EBU R128) on the mp4's audio track, i.e. what a viewer hears
#   clipped %: samples at |x| >= 0.999 in the .audio.npy (1, 2, N float32, 32 kHz) before encoding
#   floor dBFS: 10th percentile of the 50 ms frame levels (the noise floor); silent %: frames under -60 dBFS
# Speech and sync are not measured: the prompt (a fox in a snowy meadow) asks for no speech.
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def measure(mp4):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(mp4), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    tail = err[err.rfind("Summary:"):]
    num = lambda key: float(m.group(1)) if (m := re.search(key + r":\s+(-?[\d.]+|-?inf)", tail)) else float("nan")
    w = np.load(mp4.with_suffix("").with_suffix(".audio.npy")).reshape(2, -1).astype(np.float64)
    n = 1600 * (w.shape[1] // 1600)
    lev = 10 * np.log10(np.maximum((w[:, :n].mean(0).reshape(-1, 1600) ** 2).mean(1), 1e-12))
    return {"lufs": num("I"), "lra": num("LRA"), "tp": num("Peak"), "clip": 100.0 * (np.abs(w) >= 0.999).mean(),
            "floor": float(np.percentile(lev, 10)), "silent": 100.0 * (lev < -60).mean(), "bad": int((~np.isfinite(w)).sum())}


KEYS = ("lufs", "lra", "tp", "clip", "floor", "silent")
print("audio by its own quality: LUFS | LRA LU | true peak dBTP | clipped % | floor dBFS | silent %  (flags at the row's end)")
for d in map(Path, sys.argv[1:]):
    cells = defaultdict(dict)
    for mp4 in sorted(d.glob("t2v_fox_f*_s*.mp4")):
        fw, arm, seed = re.fullmatch(r"t2v_fox_f(\d+)_(k\w+?)_s(\d+)", mp4.stem).groups()
        cells[int(fw), arm][int(seed)] = measure(mp4)
    print(f"\n== {d}")
    for (fw, arm), seeds in sorted(cells.items()):
        base = cells.get((fw, "k0"), {})
        for seed, c in sorted(seeds.items()):
            flags = []
            if c["tp"] > -0.1 or c["clip"] > 0.01:
                flags.append("CLIPS")
            if c["bad"]:
                flags.append(f"{c['bad']} NON-FINITE")
            if c["lufs"] < -40 or c["silent"] > 50:
                flags.append("NEAR SILENT")
            b = base.get(seed)
            if arm != "k0" and b:
                if abs(c["lufs"] - b["lufs"]) > 3:
                    flags.append(f"level {c['lufs'] - b['lufs']:+.1f} LU from the default")
                if c["floor"] - b["floor"] > 6:
                    flags.append(f"floor {c['floor'] - b['floor']:+.1f} dB over the default")
            print(f"   f{fw} {arm:7} s{seed}: " + " | ".join(f"{c[k]:7.2f}" for k in KEYS) + ("   " + "; ".join(flags) if flags else ""))
