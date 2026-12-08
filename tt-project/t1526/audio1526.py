#!/usr/bin/env python3
"""audio1526.py <root> <label> [<label> ...]: each arm's own audio quality (RULE-port-add-1526.txt, AUDIO). CPU light.
Reads <root>/out/<label>/frames/<label>-<clip>.audio.npy of every timed clip (a warm clip, w*, is never read): the
float32 samples the driver kept (drive_flash1526.py: out.audio[0]), shape (channels, samples), 2 channels; the sample
rate is the clip's json `sampling_rate` (32000 Hz; that value is taken, and said, when the json is not there).
Per clip, and per label the mean over its clips (the three seeds; the mean of the clips' numbers):
  LUFS     integrated loudness, ITU-R BS.1770 / EBU R128 (K-weighting, 400 ms blocks, gates at -70 LUFS and -10 LU).
           Method, the first that works: pyloudnorm; ffmpeg's ebur128 filter on a float wav in a temp dir; this file's
           own BS.1770 code. AUDIO1526_LUFS=pyloudnorm|ffmpeg|own picks one. One method for the whole run; the first
           output line names it. The column `own` is this file's own BS.1770 figure, a check beside it.
  clipped  share of the samples (all channels) with |x| >= 0.999
  floor    noise floor: RMS level (dB re full scale 1.0, all channels) of each whole 50 ms window; the mean of the
           levels (each no lower than -120 dB) of the quietest tenth of the windows
Last, for every label <kind>-<scene> given together with flashoff-<scene>: the rule's three lines against OFF's mean
(LUFS within 2 LU of it; clipped share not above it; floor not more than 3 dB above it), HOLD or MISS each. For a
flashld-* label (DENSE2, the spread arm) the differences are the tolerated miss and the words decide nothing.
Exit 0; 1 when no clip was read; 2 on a usage error.
Run on blx04: harness/bin/fasth3-cpu python_env/bin/python -I audio1526.py <root> <label>...
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

RATE = 32000  # the driver's out.sampling_rate when a clip's json is not there
CLIP_AT, WINDOW_S, FLOOR_DB = 0.999, 0.050, -120.0


def lufs_own(x, fs):
    """BS.1770-4 integrated loudness of x (channels, samples); channel weights 1 (mono, left, right)."""
    from scipy.signal import lfilter

    # the K-weighting of BS.1770 at any sample rate (the two biquads the standard tabulates at 48 kHz)
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10 ** (g / 20)
    vb = vh**0.4996667741545416
    a0 = 1 + k / q + k * k
    b1, a1 = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0], [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / fs)
    a0 = 1 + k / q + k * k
    b2, a2 = [1, -2, 1], [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    y = lfilter(b2, a2, lfilter(b1, a1, x.astype(np.float64), axis=1), axis=1)
    block, hop = int(round(0.4 * fs)), int(round(0.1 * fs))
    if y.shape[1] < block:
        return None
    c = np.concatenate([np.zeros((y.shape[0], 1)), np.cumsum(y * y, axis=1)], axis=1)
    starts = np.arange(0, y.shape[1] - block + 1, hop)
    z = ((c[:, starts + block] - c[:, starts]) / block).sum(axis=0)  # per block: the channels' mean squares, summed
    loud = -0.691 + 10 * np.log10(np.maximum(z, 1e-30))
    keep = loud > -70.0
    if not keep.any():
        return -70.0
    rel = -0.691 + 10 * math.log10(z[keep].mean()) - 10.0
    keep &= loud > rel
    return -0.691 + 10 * math.log10(z[keep].mean()) if keep.any() else -70.0


def lufs_ffmpeg(x, fs):
    from scipy.io import wavfile

    with tempfile.TemporaryDirectory(prefix="audio1526-") as d:
        wav = os.path.join(d, "a.wav")
        wavfile.write(wav, int(fs), np.ascontiguousarray(x.T.astype(np.float32)))
        r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-threads", "1", "-i", wav, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    m = re.findall(r"\bI:\s+(-?\d+(?:\.\d+)?) LUFS", r.stderr.split("Summary:")[-1]) if "Summary:" in r.stderr else []
    return float(m[0]) if r.returncode == 0 and m else None


def lufs_pyloudnorm(x, fs):
    import pyloudnorm

    return float(pyloudnorm.Meter(int(fs)).integrated_loudness(x.T.astype(np.float64)))


METHODS = {"pyloudnorm": lufs_pyloudnorm, "ffmpeg": lufs_ffmpeg, "own": lufs_own}
NAMES = {"pyloudnorm": "pyloudnorm (BS.1770-4 meter)", "ffmpeg": "ffmpeg's ebur128 filter on a float wav in a temp dir (0.1 LU steps)", "own": "this file's own BS.1770-4 code"}


def pick(x, fs):
    """The first loudness method that gives a number on this clip: (name, why the ones before it did not)."""
    want, why = os.environ.get("AUDIO1526_LUFS"), []
    if want and want not in METHODS:
        sys.exit(f"AUDIO1526_LUFS={want}: pyloudnorm, ffmpeg or own")
    for name in [want] if want else ["pyloudnorm", "ffmpeg", "own"]:
        try:
            if METHODS[name](x, fs) is not None:
                return name, why
            why.append(f"{name}: no number")
        except Exception as e:
            why.append(f"{name}: {type(e).__name__}: {e}"[:90])
    return None, why


def measure(x, fs, method):
    out = {"seconds": x.shape[1] / fs, "channels": x.shape[0], "peak": float(np.abs(x).max()) if x.size else 0.0}
    try:
        out["lufs"] = METHODS[method](x, fs) if method else None
    except Exception as e:
        out["lufs"], out["lufs_why"] = None, f"{type(e).__name__}: {e}"[:90]
    out["own"] = lufs_own(x, fs)
    out["clipped_n"] = int((np.abs(x) >= CLIP_AT).sum())
    out["clipped"] = out["clipped_n"] / max(x.size, 1)
    win = int(round(WINDOW_S * fs))
    n = x.shape[1] // win
    if n:
        ms = (x[:, : n * win].astype(np.float64) ** 2).reshape(x.shape[0], n, win).mean(axis=(0, 2))
        level = np.maximum(10 * np.log10(np.maximum(ms, 1e-30)), FLOOR_DB)
        out["floor"], out["windows"] = float(np.sort(level)[: max(1, n // 10)].mean()), n
    else:
        out["floor"], out["windows"] = None, 0
    return out


def load(root, label):
    """(clip name, samples (channels, samples), sample rate, note) of the label's timed clips, in name order."""
    d = root / "out" / label
    for f in sorted((d / "frames").glob(f"{label}-*.audio.npy")):
        tok = f.name[len(label) + 1 : -len(".audio.npy")]
        if tok.startswith("w"):
            continue
        x, note = np.load(f), ""
        x = x[None, :] if x.ndim == 1 else x.reshape(-1, x.shape[-1]) if x.ndim > 2 else x
        if x.shape[0] > x.shape[1]:  # (samples, channels): not what the driver writes
            x, note = x.T, " [read as (samples, channels)]"
        try:
            j = json.loads((d / f"{label}-{tok}.json").read_text())
            j = j[0] if isinstance(j, list) else j
            fs = int(j["sampling_rate"])
        except Exception:
            fs, note = RATE, note + f" [no sampling_rate in the clip's json: {RATE} taken]"
        yield f"{label}-{tok}", x, fs, note


def fmt(v, nd, unit=""):
    return "n/a" if v is None else f"{v:.{nd}f}{unit}"


def main(argv):
    if len(argv) < 2:
        print("usage: audio1526.py <root> <label> [<label> ...]")
        return 2
    root, labels = Path(argv[0]), argv[1:]
    method, means, lines, read = None, {}, [], 0
    for label in labels:
        rows = []
        for name, x, fs, note in load(root, label):
            if method is None:
                method, why = pick(x, fs)
                print(f"AUDIO own quality (task 1526). LUFS by {NAMES.get(method, 'no method that works')}" + (f"; not {'; not '.join(why)}" if why else "") + ".")
                print("clipped = share of samples with |x| >= 0.999; floor = mean level of the quietest tenth of the 50 ms windows (dB re full scale); own = this file's BS.1770 code, a check.")
                method = method or ""
            m = measure(x, fs, method)
            rows.append(m)
            read += 1
            print(
                f"{name:<40} {m['seconds']:6.2f} s  {fs} Hz  {m['channels']} ch  LUFS {fmt(m['lufs'], 2):>7}  own {fmt(m['own'], 2):>7}  clipped {100 * m['clipped']:.6f} % ({m['clipped_n']} samples)"
                f"  floor {fmt(m['floor'], 2):>7} dB ({m['windows']} windows)  peak {m['peak']:.4f}{note}" + (f" [LUFS: {m['lufs_why']}]" if m.get("lufs_why") else "")
            )
        if not rows:
            lines.append(f"MEAN {label}: no timed clip with audio under {root / 'out' / label / 'frames'}")
            continue
        mean = {}
        for k in ("lufs", "own", "clipped", "floor"):
            v = [r[k] for r in rows if r[k] is not None]
            mean[k] = sum(v) / len(v) if len(v) == len(rows) else None
        means[label] = mean
        lines.append(f"MEAN {label}: {len(rows)} clips  LUFS {fmt(mean['lufs'], 2)}  own {fmt(mean['own'], 2)}  clipped {fmt(None if mean['clipped'] is None else 100 * mean['clipped'], 6)} %  floor {fmt(mean['floor'], 2)} dB")
    print("\n".join(lines))
    for label in labels:
        kind, _, scene = label.partition("-")
        base = f"flashoff-{scene}"
        if kind == "flashoff" or not scene or label not in means or base not in means:
            continue
        a, b, parts = means[label], means[base], []
        for k, unit, nd, scale, rule, ok in (
            ("lufs", " LU", 2, 1, "within 2 LU", lambda d: abs(d) <= 2.0),
            ("clipped", " points", 6, 100, "not above", lambda d: d <= 0),
            ("floor", " dB", 2, 1, "not more than 3 dB above", lambda d: d <= 3.0),
        ):
            if a[k] is None or b[k] is None:
                parts.append(f"{k} n/a")
                continue
            d = (a[k] - b[k]) * scale
            parts.append(f"{k} {d:+.{nd}f}{unit} ({rule}: {'HOLD' if ok(d) else 'MISS'})")
        print(f"AGAINST {base}, {label}{' (the spread arm: decides nothing)' if kind == 'flashld' else ''}: " + "; ".join(parts))
    return 0 if read else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
