"""Audio quality of every clip on the sheet, each clip by itself (user msg 1179): loudness, peak, clipping, noise floor, voiced share.

Reads the audio track of each mp4 with ffmpeg. Writes <WORK>/audio.json ({"<cell>_dense" | "<cell>_<arm>": numbers}) and
<PUB>/audio/<same key>.m4a (the track itself) for the page's audio players. Run through harness/bin/fasth3-cpu; a rerun skips
clips it already has.

- lufs, lra, peak: ffmpeg's ebur128 filter (integrated loudness, loudness range, true peak).
- clipped: share of decoded samples at or above 0.999 of full scale, in percent.
- floor: the 10th percentile of the level of 50 ms frames, dBFS (the quietest tenth of the clip).
- voiced: share of 64 ms frames with a clear pitch at 80-400 Hz (window-corrected autocorrelation peak above 0.5) and a level
  10 dB above the floor, in percent. It marks any pitched sound in the voice range (speech, singing, an animal call, a tone),
  so it is an upper bound for speech, not a speech recogniser.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells828 as C  # noqa: E402

OUT = C.WORK / "audio.json"
PUBA = C.PUB / "audio"


def pcm(path, rate=None):
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-i", path, "-vn"] + (["-ac", "1", "-ar", str(rate)] if rate else []) + ["-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, stdout=subprocess.PIPE, check=True).stdout, dtype=np.float32)


def ebur(path):
    err = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-threads", "2", "-i", path, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
        stderr=subprocess.PIPE, stdout=subprocess.DEVNULL, text=True, check=True,
    ).stderr
    s = err[err.rfind("Summary:"):]

    def g(pat):
        m = re.search(pat, s)
        return float(m.group(1)) if m else None

    return g(r"\bI:\s+(-?[\d.]+) LUFS"), g(r"LRA:\s+(-?[\d.]+) LU"), g(r"Peak:\s+(-?[\d.]+) dBFS")


def voiced(x, rate=16000, n=1024):
    k = len(x) // n
    f = x[: k * n].reshape(k, n).astype(np.float64)
    f = f - f.mean(axis=1, keepdims=True)
    lev = 10 * np.log10((f**2).mean(axis=1) + 1e-12)
    w = np.hanning(n)
    ac = np.fft.irfft(np.abs(np.fft.rfft(f * w, 2 * n)) ** 2)[:, :n]
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * n)) ** 2)[:n]
    lo, hi = rate // 400, rate // 80
    peak = (ac[:, lo:hi] / (ac[:, :1] + 1e-12) / (wac[lo:hi] / wac[0])).max(axis=1)
    return float(((peak > 0.5) & (lev > np.percentile(lev, 10) + 10)).mean())


def measure(path):
    info = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels", "-of", "default=nw=1", path],
        stdout=subprocess.PIPE, text=True, check=True,
    ).stdout
    rate, ch = (int(re.search(k + r"=(\d+)", info).group(1)) for k in ("sample_rate", "channels"))
    x = pcm(path)
    x = x[: len(x) // ch * ch].reshape(-1, ch)
    mono = x.mean(axis=1).astype(np.float64)
    n = int(rate * 0.05)
    fr = mono[: len(mono) // n * n].reshape(-1, n)
    lev = 10 * np.log10((fr**2).mean(axis=1) + 1e-12)
    lufs, lra, peak = ebur(path)
    return dict(
        lufs=lufs, lra=lra, peak=peak, clipped=float((np.abs(x) >= 0.999).mean() * 100), floor=float(np.percentile(lev, 10)),
        voiced=voiced(pcm(path, 16000)) * 100, seconds=len(mono) / rate, rate=rate, channels=ch,
    )


def main():
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    PUBA.mkdir(parents=True, exist_ok=True)
    for c in C.cells():
        if not c["source"]:
            continue
        for key, stem in [(f"{c['id']}_dense", c["dense"])] + [(f"{c['id']}_{a['arm']}", a["stem"]) for a in c["arms"]]:
            src = stem + ".mp4"
            if not Path(src).exists():
                continue
            if out.get(key, {}).get("src") != src:
                out[key] = dict(measure(src), src=src)
                tmp = OUT.with_suffix(".tmp")
                tmp.write_text(json.dumps(out, indent=1))
                tmp.replace(OUT)
                m = out[key]
                print(f"[audio828] {key}: {m['lufs']} LUFS, range {m['lra']} LU, peak {m['peak']} dBTP, clipped {m['clipped']:.4f}%, "
                      f"floor {m['floor']:.1f} dBFS, voiced {m['voiced']:.1f}%, {m['seconds']:.2f} s", flush=True)
            m4a = PUBA / f"{key}.m4a"
            if not m4a.exists() or m4a.stat().st_mtime < Path(src).stat().st_mtime:
                if subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-vn", "-c:a", "copy", str(m4a)]).returncode:
                    subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", src, "-vn", "-c:a", "aac", "-b:a", "192k", str(m4a)], check=True)
    print(f"[audio828] {len(out)} clip(s) measured", flush=True)


if __name__ == "__main__":
    main()
