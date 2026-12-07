#!/usr/bin/env python3
"""audio1420.py REF_EXPORT.mp4 NAME=CLIP.aud.npy ...: the sound's own quality per clip, task 1420. The reference's sound is
read from the authors' export (AAC in mp4, decoded by ffmpeg to float at 32 kHz stereo); a twin's is the tree's waveform
before any encode (2 x N float32 at 32 kHz): not like for like in the codec, so the figures are read side by side, not as a
pass line. Per clip: seconds, peak and RMS (dBFS), share of samples at or over 0.999 (clipping), the quiet floor and the
loud level (10th and 90th percentile of the RMS of 50 ms windows, dBFS), share of energy over 8 kHz (hiss).
First pass, beside each twin: cosine of the 50 ms loudness curves against the reference's (similar timing of the sound)."""
import subprocess, sys
import numpy as np
SR = 32000
ref_mp4, pairs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
def db(v):
    return 20 * np.log10(max(float(v), 1e-9))
def env(x):
    m = x.mean(0)
    n = len(m) // 1600
    return np.sqrt((m[:n * 1600].reshape(n, 1600) ** 2).mean(1))
def row(name, x, ref_env=None):
    e = env(x)
    spec = np.abs(np.fft.rfft(x.mean(0))) ** 2
    f = np.fft.rfftfreq(x.shape[1], 1 / SR)
    line = "%-4s %.2f s | peak %+.1f dBFS | rms %+.1f dBFS | clipped %.4f%% | floor %+.1f, loud %+.1f dBFS | over 8 kHz %.2f%%" % (
        name, x.shape[1] / SR, db(np.abs(x).max()), db(np.sqrt((x ** 2).mean())), 100 * float((np.abs(x) >= 0.999).mean()),
        db(np.percentile(e, 10)), db(np.percentile(e, 90)), 100 * float(spec[f > 8000].sum() / spec.sum()))
    if ref_env is not None:
        n = min(len(e), len(ref_env))
        line += " | loudness-curve cosine to ref %.3f" % float((e[:n] * ref_env[:n]).sum() / (np.linalg.norm(e[:n]) * np.linalg.norm(ref_env[:n]) + 1e-12))
    print(line)
    return e
raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-i", ref_mp4, "-vn", "-ac", "2", "-ar", str(SR), "-f", "f32le", "-"],
                     capture_output=True).stdout
re = row("ref", np.frombuffer(raw, np.float32).reshape(-1, 2).T.astype(np.float64))
for name, path in pairs:
    row(name, np.load(path).astype(np.float64), re)
