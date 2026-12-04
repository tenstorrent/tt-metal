"""Task 1286: where the full-scale sound samples of three two-pass clips sit, read on CPU from saved files.

Reads (never writes) the pair clips of task 1253 and the raw waveforms its driver kept before the export.
Writes snd1286.json beside this file and 1 s wav cuts under private/two-pass-shapes/sound/.
Run: fasth3-cpu python -I snd1286.py
"""
import json
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

X = Path("/home/smarton/fasth3/private/two-pass-shapes")
R = Path("/home/smarton/fasth3/data/t1253/out/v1t")
T = Path(__file__).resolve().parent
S = X / "sound"
SHAPES = [("1344x768", 10), ("768x1344", 10), ("768x768", 8)]
ARMS = {"two-pass": ("f8", "2p"), "one-pass": ("f6", "eu")}
TH = 0.999
P1236 = Path("/home/smarton/fasth3/private/two-pass-erosmax/clips/v1t-ex4s-10-f8-2p-s44.mp4")


def db(x):
    return round(float(20 * np.log10(max(float(x), 1e-9))), 2)


def load_raw(stem):
    a = np.load(R / f"{stem}.aud.npy").astype(np.float64)
    if a.ndim == 1:
        a = a[:, None]
    if a.shape[0] <= 8 < a.shape[1]:
        a = a.T
    return a, int(json.loads((R / f"{stem}.json").read_text())["sampling_rate"])


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate,channels", "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout  # fmt: skip
    rate, ch = out.strip().split(",")[:2]
    return int(rate), int(ch)


def decode(path):
    rate, ch = probe(path)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vn", "-map", "0:a:0", "-f", "f32le",
                          "-c:a", "pcm_f32le", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, "<f4").reshape(-1, ch).astype(np.float64), rate


def ebur(a, rate):
    """Integrated loudness (LUFS) and true peak (dBFS) by ffmpeg's ebur128 filter."""
    err = subprocess.run(["ffmpeg", "-nostats", "-f", "f32le", "-ar", str(rate), "-ac", str(a.shape[1]), "-i", "-",
                          "-af", "ebur128=peak=true", "-f", "null", "-"], input=a.astype("<f4").tobytes(),
                         capture_output=True, check=True).stderr.decode()  # fmt: skip
    i = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    p = re.findall(r"Peak:\s+(-?[\d.]+) dBFS", err)
    return (float(i[-1]) if i else None), (float(p[-1]) if p else None)


def runs(a, rate):
    out = []
    for c in range(a.shape[1]):
        idx = np.flatnonzero(np.abs(a[:, c]) >= TH)
        if not len(idx):
            continue
        for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            out.append({"channel": c, "index": int(g[0]), "time_s": round(g[0] / rate, 5), "frame24": int(g[0] / rate * 24),
                        "run_samples": len(g), "value": round(float(a[g[np.argmax(np.abs(a[g, c]))], c]), 6)})  # fmt: skip
    return sorted(out, key=lambda r: (r["index"], r["channel"]))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def around(a, c, i, n, rate):
    """The samples 5 ms each side of a run [i, i+n) and what they say about it."""
    x = a[:, c]
    w = int(round(0.005 * rate))
    lo, hi = max(i - w, 0), min(i + n + w, len(x))
    seg = lambda s: x[max(i - int(s * rate), 0) : i + n + int(s * rate)]
    nb = max(abs(x[i - 1]), abs(x[min(i + n, len(x) - 1)]))
    d = np.abs(np.diff(seg(0.5)))
    step = max(abs(x[i] - x[i - 1]), abs(x[min(i + n, len(x) - 1)] - x[i + n - 1]))
    row = {
        "window_5ms": [round(float(v), 4) for v in x[lo:hi]],
        "neighbours_-3..+3": [round(float(v), 4) for v in x[i - 3 : i + n + 3]],
        "jump_vs_neighbours_db": round(db(abs(x[i])) - db(nb), 2),
        "rms_5ms_dbfs": db(rms(x[lo:hi])), "rms_50ms_dbfs": db(rms(seg(0.05))), "rms_500ms_dbfs": db(rms(seg(0.5))),
        "peak_5ms_other": round(float(np.max(np.abs(np.r_[x[lo:i], x[i + n : hi]]))), 4),
        "samples_over_0.9_in_50ms": int((np.abs(seg(0.05)) >= 0.9).sum()),
        "samples_over_0.7_in_50ms": int((np.abs(seg(0.05)) >= 0.7).sum()),
        "step_to_neighbour": round(float(step), 4),
        "step_percentile_in_1s": round(float((d < step).mean() * 100), 2),
        "step_p99_in_1s": round(float(np.percentile(d, 99)), 4), "step_max_in_1s": round(float(d.max()), 4),
    }  # fmt: skip
    if n == 1 and 4 <= i < len(x) - 4:  # what an 8-point band-limited fit through the neighbours expects here
        est = (56 * (x[i - 1] + x[i + 1]) - 28 * (x[i - 2] + x[i + 2]) + 8 * (x[i - 3] + x[i + 3]) - (x[i - 4] + x[i + 4])) / 70
        row["fit_from_neighbours"] = round(float(est), 4)
        row["clamp_cut_estimate"] = round(float(max(abs(est) - 1.0, 0.0)), 4)
        row["clamp_cut_vs_rms_5ms_db"] = round(db(max(abs(est) - 1.0, 1e-9)) - row["rms_5ms_dbfs"], 1)
    return row


def lag_of(raw, dec):
    """Samples by which the decoded clip trails the raw waveform (cross-correlation of the mono mixes)."""
    n = min(len(raw), len(dec))
    a, b = raw[:n].mean(1), dec[:n].mean(1)
    f = np.fft.irfft(np.fft.rfft(b, 2 * n) * np.conj(np.fft.rfft(a, 2 * n)))
    k = int(np.argmax(np.r_[f[-4096:], f[:4096]])) - 4096
    return k


def cut(a, rate, i, path):
    lo = max(i - rate // 2, 0)
    seg = a[lo : lo + rate]
    with wave.open(str(path), "wb") as f:
        f.setnchannels(seg.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(seg, -1, 1) * 32767).astype("<i2").tobytes())
    return round(lo / rate, 4)


def aac_round(a, rate, tag):
    """The export's sound path alone: clip to 16 bit, AAC 192k, decode again."""
    tmp = T / "tmp"
    tmp.mkdir(exist_ok=True)
    w, m = tmp / f"{tag}.wav", tmp / f"{tag}.m4a"
    with wave.open(str(w), "wb") as f:
        f.setnchannels(a.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(w), "-c:a", "aac", "-b:a", "192k", str(m)], check=True)
    d, _ = decode(m)
    w.unlink()
    m.unlink()
    return d


def figures(a, rate):
    i, tp = ebur(a, rate)
    return {"samples": len(a), "channels": a.shape[1], "rate": rate, "seconds": round(len(a) / rate, 4),
            "peak": round(float(np.abs(a).max()), 6), "peak_dbfs": db(np.abs(a).max()), "true_peak_dbfs": tp,
            "integrated_lufs": i, "rms": round(rms(a), 4), "at_or_over_0.999": int((np.abs(a) >= TH).sum()),
            "exactly_1.0": int((np.abs(a) == 1.0).sum()), "over_1.0": int((np.abs(a) > 1.0).sum()),
            "channels_equal": bool(a.shape[1] > 1 and np.array_equal(a[:, 0], a[:, 1]))}  # fmt: skip


def main():
    res = {"threshold": TH, "clips": {}}
    for size, sec in SHAPES:
        for arm, (fw, tag) in ARMS.items():
            name = f"erosmax-{sec}s-{size}-{arm}-{fw}-s44"
            stem = f"v1t-ex4s-{sec}-{size}-{fw}-{tag}-s44"
            row = res["clips"][name] = {"mp4": str(X / "clips" / f"{name}.mp4"), "raw": str(R / f"{stem}.aud.npy")}
            raw, rate = load_raw(stem)
            dec, drate = decode(X / "clips" / f"{name}.mp4")
            row["raw"], row["export"] = figures(raw, rate), figures(dec, drate)
            # other saved renders of the same request (timed copy -w, cold copy)
            row["raw_copies"] = {}
            for suf in ("-w", "-cold"):
                if (R / f"{stem}{suf}.aud.npy").exists():
                    o, _ = load_raw(stem + suf)
                    row["raw_copies"][suf] = {"equal": bool(o.shape == raw.shape and np.array_equal(o, raw)), "peak": round(float(np.abs(o).max()), 6),
                                              "runs": [(r["channel"], r["time_s"], r["run_samples"]) for r in runs(o, rate)]}  # fmt: skip
            lag = lag_of(raw, dec) if drate == rate else None
            row["export_lag_samples"] = lag
            rr = runs(raw, rate)
            for r in rr:
                r.update(around(raw, r["channel"], r["index"], r["run_samples"], rate))
                if lag is not None:
                    j = r["index"] + lag
                    c = min(r["channel"], dec.shape[1] - 1)
                    r["export_same_time"] = [round(float(v), 4) for v in dec[j - 3 : j + r["run_samples"] + 3, c]]
            row["raw_runs"] = rr
            er = runs(dec, drate)
            for r in er:
                r.update(around(dec, r["channel"], r["index"], r["run_samples"], drate))
                r.pop("window_5ms")
            row["export_runs"] = er
            # the export's sound path alone, on the raw waveform
            again = aac_round(raw, rate, name)
            n = min(len(again), len(dec))
            row["aac_alone"] = {"peak_in": row["raw"]["peak"], "peak_out": round(float(np.abs(again).max()), 6),
                                "gain_db": round(db(np.abs(again).max()) - db(np.abs(raw).max()), 2),
                                "at_or_over_0.999_out": int((np.abs(again) >= TH).sum()), "over_1.0_out": int((np.abs(again) > 1.0).sum()),
                                "max_diff_to_clip_sound": round(float(np.abs(again[:n] - dec[:n]).max()), 6)}  # fmt: skip
            # 1 s cuts around the worst full-scale run (longest, then largest jump); else around the peak
            pick = max(rr, key=lambda r: (r["run_samples"], r["jump_vs_neighbours_db"]))["index"] if rr else int(np.argmax(np.abs(raw).max(1)))
            row["cut_start_s"] = cut(raw, rate, pick, S / f"{name}-raw-before-export-1s.wav")
            if lag is not None:
                cut(dec, drate, pick + lag, S / f"{name}-as-exported-1s.wav")
            row["cut_around_s"] = round(pick / rate, 4)
            row["cut_is"] = "worst full-scale sample" if rr else "the clip's own peak (no full-scale sample)"
    # task 1236's clip of the same request, from before commit 68ead95632ea
    if P1236.exists():
        a, ra = decode(P1236)
        b, _ = decode(X / "clips" / "erosmax-10s-1344x768-two-pass-f8-s44.mp4")
        res["task1236_clip"] = {"mp4": str(P1236), "sound_equal_to_1253_clip": bool(a.shape == b.shape and np.array_equal(a, b)),
                                "max_diff": round(float(np.abs(a[: min(len(a), len(b))] - b[: min(len(a), len(b))]).max()), 6), **figures(a, ra)}  # fmt: skip
    # raw peaks of every ErosMax pair clip of task 1253, by arm
    allp = {}
    for p in sorted(R.glob("v1t-ex4s-*-s44.aud.npy")):
        a = np.abs(np.load(p))
        allp[p.name[: -len(".aud.npy")]] = [round(float(a.max()), 4), int((a >= TH).sum()), int((a >= 0.95).sum())]
    res["all_raw_peaks"] = allp
    (T / "snd1286.json").write_text(json.dumps(res, indent=1))
    for name, row in res["clips"].items():
        print(name)
        for k in ("raw", "export"):
            f = row[k]
            print(f"  {k}: {f['seconds']} s {f['rate']} Hz {f['channels']} ch (equal {f['channels_equal']}); peak {f['peak']} ({f['peak_dbfs']} dBFS), true peak {f['true_peak_dbfs']} dBTP, "
                  f"I {f['integrated_lufs']} LUFS; >=0.999: {f['at_or_over_0.999']}, ==1.0: {f['exactly_1.0']}, >1.0: {f['over_1.0']}")  # fmt: skip
        print(f"  copies: {row['raw_copies']}; export lag {row['export_lag_samples']}; aac alone {row['aac_alone']}")
        for k in ("raw_runs", "export_runs"):
            for r in row[k][:12]:
                print(f"  {k[:-5]} ch{r['channel']} t={r['time_s']} s (frame {r['frame24']}) run {r['run_samples']} val {r['value']} nb {r['neighbours_-3..+3']} jump {r['jump_vs_neighbours_db']} dB; "
                      f"rms 5ms/50ms/500ms {r['rms_5ms_dbfs']}/{r['rms_50ms_dbfs']}/{r['rms_500ms_dbfs']} dBFS; other peak in 5 ms {r['peak_5ms_other']}; >=0.9 in 50 ms: {r['samples_over_0.9_in_50ms']}, >=0.7: {r['samples_over_0.7_in_50ms']}; "
                      f"step {r['step_to_neighbour']} (pct {r['step_percentile_in_1s']}, p99 {r['step_p99_in_1s']}, max {r['step_max_in_1s']}); fit {r.get('fit_from_neighbours')} cut {r.get('clamp_cut_estimate')} ({r.get('clamp_cut_vs_rms_5ms_db')} dB re rms); export there {r.get('export_same_time')}")  # fmt: skip
            if len(row[k]) > 12:
                print(f"  {k}: {len(row[k])} runs in all")
        print(f"  cut: {row['cut_is']} at {row['cut_around_s']} s, wav from {row['cut_start_s']} s")
    print("task 1236 clip:", {k: v for k, v in res.get("task1236_clip", {}).items()})
    two = sorted((v[0], k) for k, v in allp.items() if "-2p-" in k)
    one = sorted((v[0], k) for k, v in allp.items() if "-eu-" in k)
    print("raw peaks two-pass:", [v for v, _ in two])
    print("raw peaks one pass:", [v for v, _ in one])
    print("arrays with a sample >= 0.999:", {k: v for k, v in allp.items() if v[1]})


main()
