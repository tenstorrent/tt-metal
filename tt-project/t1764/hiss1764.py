#!/usr/bin/env python3
"""task 1764: the sound's high-frequency share of a clip, by the measure of the serving project's 11-14 A/B
(ltx-server run 12852, audio_stats.py lines 24-26, field hf_above8k_pct): the sound track of the exported mp4 decoded
to float at its own rate, mono = mean of the channels, one Hann-windowed FFT over the whole clip, power above 8000 Hz
over all power, in percent. Beside it that file's peak_dbfs, rms_dbfs, lr_corr and clipped_pct, and the share above
4000 Hz. The decode is PyAV's (the lane has no ffmpeg binary), the same libavcodec AAC decoder.
Usage: hiss1764.py <clip.mp4>...   one JSON line a clip."""
import json
import os
import sys

import av
import numpy as np


def sound(path):
    c = av.open(path)
    s = c.streams.audio[0]
    sr = int(s.codec_context.sample_rate)
    rs = av.AudioResampler(format="fltp")
    out = []

    def take(o):
        for f in o if isinstance(o, list) else [o]:
            if f is not None:
                out.append(f.to_ndarray())

    for fr in c.decode(s):
        take(rs.resample(fr))
    try:
        take(rs.resample(None))
    except Exception:
        pass
    codec, br = s.codec_context.name, s.bit_rate
    c.close()
    return np.concatenate(out, axis=1).T.astype(np.float64), sr, codec, br


def stats(a, sr):
    x = a.mean(1)
    X = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    d = {"sr": sr, "ch": a.shape[1], "dur_s": round(len(x) / sr, 3),
         "hf_above8k_pct": round(float(X[f > 8000].sum() / X.sum() * 100), 3),
         "hf_above4k_pct": round(float(X[f > 4000].sum() / X.sum() * 100), 3),
         "peak_dbfs": round(float(20 * np.log10(np.abs(a).max() + 1e-9)), 2),
         "rms_dbfs": round(float(20 * np.log10(np.sqrt((a ** 2).mean()) + 1e-9)), 2),
         "clipped_pct": round(float((np.abs(a) >= 0.999).mean() * 100), 4)}
    if a.shape[1] > 1:
        d["lr_corr"] = round(float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), 3)
    return d


for p in sys.argv[1:]:
    row = {"clip": os.path.basename(p)[:-4]}
    try:
        a, sr, codec, br = sound(p)
        row.update(stats(a, sr), codec=codec, bit_rate=br)
    except Exception as e:  # a clip that does not read is a row, not a stop
        row["error"] = repr(e)[:200]
    print("HISS " + json.dumps(row), flush=True)
