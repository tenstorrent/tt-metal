"""Task 1980 check A: a raw vocoder waveform against its served form.

Served form = serving's own chain, emulated on CPU with serving's own module (read only):
lift (one clip-wide gain) -> limit (smooth peak limiter) -> s16 -> ffmpeg native AAC 192k at the
source rate -> decoded back. Each step's output is set beside the raw waveform.

  export1980.py <raw.npy|raw.wav> <tag> <target dB> <lower 0|1> <out dir> [--frames N]
"""
import json
import subprocess
import sys
import importlib.util
import wave
from pathlib import Path

import numpy as np
from scipy import signal

sys.dont_write_bytecode = True
RATE = 32000
LIMIT_PY = "/home/sulphur/ltx-server/ltx_server/audio_limit.py"
AAC_ARGS = ["-c:a", "aac", "-b:a", "192k", "-ac", "2"]  # h3.py:1837


def load(p):
    p = Path(p)
    if p.suffix == ".npy":
        a = np.load(p).astype(np.float64)
        a = a.reshape(-1, a.shape[-1]) if a.ndim > 2 else a
        if a.shape[0] > a.shape[-1]:
            a = a.T
        return a
    w = wave.open(str(p))
    assert w.getframerate() == RATE and w.getsampwidth() == 2
    a = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).T
    return a.astype(np.float64) / 32768.0


def write_wav(p, a):
    pcm = (np.clip(a, -1, 1).T * 32767).astype("<i2")
    with wave.open(str(p), "wb") as w:
        w.setnchannels(a.shape[0])
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(pcm.tobytes())


def lufs(p):
    r = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(p), "-af", "ebur128", "-f", "null", "-"],
                       capture_output=True, text=True)
    v = [l for l in r.stderr.splitlines() if l.strip().startswith("I:")]
    return float(v[-1].split()[1]) if v else float("nan")


def band(a, lo, hi):
    if lo <= 0:
        sos = signal.butter(8, hi, "low", fs=RATE, output="sos")
    elif hi >= RATE / 2:
        sos = signal.butter(8, lo, "high", fs=RATE, output="sos")
    else:
        sos = signal.butter(8, [lo, hi], "band", fs=RATE, output="sos")
    return signal.sosfiltfilt(sos, a, axis=-1)


def above_db(a, hz):
    f, p = signal.welch(a, RATE, nperseg=4096, axis=-1)
    p = p.mean(0)
    return 10 * np.log10(p[f >= hz].sum() / p.sum())


def align(ref, x):
    """Shift x by the lag that best matches ref (AAC priming), then cut both to one length."""
    n = min(ref.shape[1], x.shape[1], RATE * 4)
    c = signal.correlate(x[0, :n], ref[0, :n], "full", "fft")
    lag = int(c.argmax()) - (n - 1)
    if lag > 0:
        x = x[:, lag:]
    elif lag < 0:
        ref = ref[:, -lag:]
    m = min(ref.shape[1], x.shape[1])
    return ref[:, :m], x[:, :m], lag


def rows(ref, x):
    ref, x, lag = align(ref, x)
    g = float((ref * x).sum() / (x * x).sum())  # best gain of x onto ref
    out = {"lag_samples": lag, "gain_db_to_raw": round(20 * np.log10(abs(g)), 2),
           "corr": round(float(np.corrcoef(ref.ravel(), x.ravel())[0, 1]), 5),
           "resid_db": round(float(10 * np.log10(((ref - g * x) ** 2).sum() / (ref ** 2).sum())), 1)}
    for lo, hi in ((0, 4000), (4000, 8000), (8000, 12000), (12000, 16000)):
        a, b = band(ref, lo, hi), band(x, lo, hi)
        out[f"corr_{lo // 1000}-{hi // 1000}k"] = round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 4)
        out[f"level_{lo // 1000}-{hi // 1000}k_db"] = round(
            float(10 * np.log10((b ** 2).sum() / (a ** 2).sum())) - 20 * np.log10(abs(1 / g)), 2)
    return out


def one(a):
    return {"peak_dbfs": round(float(20 * np.log10(np.abs(a).max() + 1e-12)), 2),
            "at_full_scale": int((np.abs(a) >= 32767 / 32768).sum()),
            "over_1.0": int((np.abs(a) > 1.0).sum()),
            "rms_dbfs": round(float(10 * np.log10((a ** 2).mean())), 2),
            **{f"above_{k}k_db": round(float(above_db(a, k * 1000)), 1) for k in (4, 8, 12)}}


def main():
    src, tag, target, lower, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] == "1", Path(sys.argv[5])
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location("audio_limit", LIMIT_PY)
    al = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(al)
    raw = load(src)
    if "--frames" in sys.argv:  # serving cuts the sound to the video's length (h3.py:3458)
        raw = raw[:, : round(int(sys.argv[sys.argv.index("--frames") + 1]) * RATE / 24)]
    res = {"src": src, "samples": raw.shape[1], "seconds": round(raw.shape[1] / RATE, 3), "target_db": target,
           "lower": lower, "raw": one(raw)}
    lifted = np.asarray(al.lift(raw.astype(np.float32), RATE, target, lower), np.float64)
    res["lift_db"] = round(float(10 * np.log10((lifted ** 2).sum() / (raw ** 2).sum())), 2)
    res["lifted"] = {**one(lifted), **rows(raw, lifted)}
    limited = np.asarray(al.limit(lifted.astype(np.float32), RATE, al.LIMIT_CEILING), np.float64)
    gr = np.abs(limited).max(0) / np.maximum(np.abs(lifted).max(0), 1e-9)
    res["limited"] = {**one(limited), **rows(raw, limited),
                      "samples_gain_reduced_pct": round(float((gr < 0.999).mean() * 100), 3),
                      "max_reduction_db": round(float(20 * np.log10(max(gr.min(), 1e-9))), 2)}
    pcm = (np.clip(limited, -1, 1).T * 32767).astype("<i2")
    s16 = pcm.T.astype(np.float64) / 32768.0
    res["s16"] = {**one(s16), **rows(raw, s16)}
    m4a = out / f"{tag}-served.m4a"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "s16le", "-ar", str(RATE), "-ac", "2",
                    "-i", "-", *AAC_ARGS, str(m4a)], input=pcm.tobytes(), check=True)
    dec = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(m4a), "-f", "s16le", "-ar",
                          str(RATE), "-ac", "2", "-"], capture_output=True, check=True).stdout
    aac = np.frombuffer(dec, "<i2").reshape(-1, 2).T.astype(np.float64) / 32768.0
    res["aac192"] = {**one(aac), **rows(raw, aac), "decoded_samples": aac.shape[1]}
    res["aac192_vs_s16"] = rows(s16, aac)
    # the listening pair: raw | served at the same loudness (the raw one gets the served one's clip-wide gain)
    r2, a2, _ = align(raw, aac)
    g = float(np.sqrt((a2 ** 2).mean() / (r2 ** 2).mean()))
    rawp, servp = out / f"{tag}-raw.wav", out / f"{tag}-served.wav"
    write_wav(rawp, r2 * g)
    write_wav(servp, a2)
    res["pair"] = {"raw": str(rawp), "served": str(servp), "raw_gain_db": round(20 * np.log10(g), 2),
                   "raw_clipped_by_gain": int((np.abs(r2 * g) > 1).sum()),
                   "lufs_raw_as_made": lufs_of(raw, out, tag), "lufs_raw_pair": lufs(rawp), "lufs_served": lufs(servp)}
    (out / f"{tag}-rows.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def lufs_of(a, out, tag):
    p = out / f".{tag}-tmp.wav"
    write_wav(p, a)
    v = lufs(p)
    p.unlink()
    return v


if __name__ == "__main__":
    main()
