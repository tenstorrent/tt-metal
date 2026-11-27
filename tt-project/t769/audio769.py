#!/usr/bin/env python3
# t769: audio judged by its own quality (user msg 1179), the same measures for today's output and each arm:
# loudness and range (EBU R128), true peak, clipped share, noise floor, how much of the track is active and how much
# of its energy sits in the voice band. Nothing here compares an arm's waveform with base's.
# Usage: fasth3-cpu python -I audio769.py <q dir> <out.txt>     CPU only, a few seconds a clip, 15 clips.
import re
import subprocess
import sys

import numpy as np

ARMS, SEEDS, RATE, WIN = ("base", "balanced", "lofi"), range(5), 32000, 1600  # 50 ms windows
COLS = ("LUFS", "LRA", "peak dBTP", "clipped %", "floor dBFS", "active %", "voice band %")


def measure(mp4):
    log = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-i", mp4, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, timeout=120).stderr.split("Summary:")[-1]
    lufs, lra, peak = (float(re.search(p, log).group(1)) for p in (r"I:\s+(-?[\d.]+) LUFS", r"LRA:\s+(-?[\d.]+) LU",
                                                                   r"Peak:\s+(-?[\d.]+) dBFS"))
    pcm = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", mp4, "-vn", "-ac", "1", "-ar", str(RATE), "-f",
                          "f32le", "-"], capture_output=True, timeout=120).stdout
    x = np.frombuffer(pcm, dtype=np.float32).astype(np.float64)
    rms = 20 * np.log10(np.sqrt((x[: len(x) // WIN * WIN].reshape(-1, WIN) ** 2).mean(axis=1)) + 1e-9)
    power, freq = np.abs(np.fft.rfft(x)) ** 2, np.fft.rfftfreq(len(x), 1 / RATE)
    voice = power[(freq >= 300) & (freq <= 3400)].sum() / power.sum()
    return (lufs, lra, peak, 100 * (np.abs(x) >= 0.999).mean(), np.percentile(rms, 10), 100 * (rms > -50).mean(),
            100 * voice)


def main(q, out):
    rows = {a: np.array([measure(f"{q}/out_{a}_f243/t2v_ex1_s{s}.mp4") for s in SEEDS]) for a in ARMS}
    lines = ["t769 audio quality, 10Eros-Max 10 s clips, t2v ex1, seeds 0-4; mean (sd over seeds) per arm",
             "arm       " + "".join(f"{c:>20}" for c in COLS)]
    for a in ARMS:
        lines.append(f"{a:<10}" + "".join(f"{m:>12.2f} ({s:5.2f})" for m, s in zip(rows[a].mean(0), rows[a].std(0, ddof=1))))
    lines.append("per clip:")
    for a in ARMS:
        lines += [f"{a}_s{s:<4}" + "".join(f"{v:>20.2f}" for v in rows[a][s]) for s in SEEDS]
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(*sys.argv[1:3])
