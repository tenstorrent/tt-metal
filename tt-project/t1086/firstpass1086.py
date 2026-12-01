#!/usr/bin/env python3
"""t1086 first pass: each arm's frames and sound against the dense arm of the same size and seed (dddd is the reference).
PSNR: ffmpeg's psnr filter on the crc-checked lossless copies, all 243 frames. PCC: Pearson over the luma of every 6th
frame. Sound: cosine of the two waveforms the pipeline wrote (.aud.npy). Writes data/t1086/meas/firstpass.json and prints
one line a pair. Run through harness/bin/fasth3-cpu; safe to rerun (pairs on record are skipped)."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np

DATA = Path("/home/smarton/fasth3/data/t1086")
O, EXP, OUT = DATA / "out" / "ad0eadcc6592-all", DATA / "exports", DATA / "meas" / "firstpass.json"
KEYS = ("c4-s42", "c4-s43", "ca-s6")
PAIRS = [(f"{a}-{k}", f"{b}-{k}") for k in KEYS for a, b in (("ddds-1344", "dddd-1344"), ("ddds-1024", "dddd-1024"), ("dense6-1024", "dddd-1024"))]


def luma(path, w, h):
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", "select=not(mod(n\\,6))", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def main():
    got = json.loads(OUT.read_text()) if OUT.exists() else {}
    for arm, ref in PAIRS:
        key = f"{arm} against {ref}"
        if key not in got:
            w = 1344 if "-1344-" in arm else 1024
            p = subprocess.run(["/usr/bin/ffmpeg", "-v", "info", "-nostats", "-threads", "2", "-i", str(EXP / f"{arm}.mp4"), "-i", str(EXP / f"{ref}.mp4"),
                                "-lavfi", "psnr", "-f", "null", "-"], capture_output=True, text=True)  # fmt: skip
            m = re.search(r"PSNR.*?average:([0-9.]+|inf)", p.stderr)
            a, b = luma(EXP / f"{arm}.mp4", w, 768), luma(EXP / f"{ref}.mp4", w, 768)
            n = min(len(a), len(b))
            sa, sb = (np.load(O / f"{x}.aud.npy").astype(np.float64).ravel() for x in (arm, ref))
            k = min(len(sa), len(sb))
            got[key] = {"psnr_db": float(m.group(1)) if m else None, "pcc": round(float(np.corrcoef(a[:n].ravel(), b[:n].ravel())[0, 1]), 4),
                        "frames_pcc": int(n), "audio_cosine": round(float(sa[:k] @ sb[:k] / (np.linalg.norm(sa[:k]) * np.linalg.norm(sb[:k]) + 1e-12)), 4),
                        "audio_samples": [int(len(sa)), int(len(sb))]}  # fmt: skip
            tmp = OUT.with_suffix(".tmp")
            tmp.write_text(json.dumps(got, indent=1))
            tmp.rename(OUT)
        print(key, json.dumps(got[key]), flush=True)


if __name__ == "__main__":
    main()
