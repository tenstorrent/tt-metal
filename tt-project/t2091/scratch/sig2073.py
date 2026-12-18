"""Task 2073: signal rows and spectrogram pictures of a clip's sound, from files only.
  python sig2073.py <out dir> <label>=<wav|npy> ...
Per clip: peak, samples at full scale (count, share, longest flat run), RMS and LUFS (ffmpeg ebur128), left against
right (correlation, side against mid whole / voice band 300-3400 Hz / 1-2 kHz / 2-4 kHz, share of 20 ms frames with the
channels in opposite phase), the noise floor (5th percentile of the 50 ms frame level, and the level under 60 Hz and
over 12 kHz), per-second rows, and a spectrogram PNG (mid, side, waveform). JSON rows: <out dir>/rows-signal.json."""
import json
import re
import subprocess
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import soundfile as sf  # noqa: E402
from scipy import signal  # noqa: E402


def db(x):
    return round(float(20 * np.log10(max(float(x), 1e-10))), 2)


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if x.size else 0.0


def band(x, rate, lo, hi):
    sos = signal.butter(6, [lo, min(hi, rate / 2 - 100)], btype="band", fs=rate, output="sos")
    return signal.sosfiltfilt(sos, x)


def load(path):
    if path.endswith(".npy"):
        x = np.load(path, allow_pickle=False).astype(np.float32)
        return (x if x.ndim == 2 else x[None]), 32000, "float32 array"
    info = sf.info(path)
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    return x.T, rate, info.subtype


def lufs(path, x, rate, tmp):
    src = path
    if path.endswith(".npy"):
        src = str(tmp / "lufs.wav")
        sf.write(src, np.clip(x.T, -1, 1), rate, subtype="FLOAT")
    out = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", src, "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
    ).stderr
    tail = out[out.rfind("Summary:") :]
    got = {}
    for key, pat in (
        ("lufs", r"I:\s+(-?[\d.]+) LUFS"),
        ("lra", r"LRA:\s+(-?[\d.]+) LU"),
        ("true_peak_dbfs", r"Peak:\s+(-?[\d.]+) dBFS"),
    ):
        mm = re.search(pat, tail)
        got[key] = float(mm.group(1)) if mm else None
    return got


def flat_run(x, full):
    hit = np.abs(x) >= full
    best = run = 0
    for h in hit:
        run = run + 1 if h else 0
        best = max(best, run)
    return int(hit.sum()), int(best)


def stereo(l, r, rate):
    mid, side = (l + r) / 2, (l - r) / 2
    row = {
        "corr": round(float(np.corrcoef(l, r)[0, 1]), 4) if rms(l) and rms(r) else None,
        "side_vs_mid_db": round(db(rms(side)) - db(rms(mid)), 2),
        "level_l_db": db(rms(l)),
        "level_r_db": db(rms(r)),
    }
    for name, lo, hi in (
        ("voice_300_3400", 300, 3400),
        ("1_2k", 1000, 2000),
        ("2_4k", 2000, 4000),
        ("4_8k", 4000, 8000),
    ):
        row["side_vs_mid_db_" + name] = round(db(rms(band(side, rate, lo, hi))) - db(rms(band(mid, rate, lo, hi))), 2)
    n = int(0.02 * rate)
    k = l.size // n
    L, Rr = l[: k * n].reshape(k, n), r[: k * n].reshape(k, n)
    num = (L * Rr).sum(1)
    den = np.sqrt((L * L).sum(1) * (Rr * Rr).sum(1)) + 1e-12
    c = num / den
    loud = np.sqrt((L * L).mean(1)) > 10 ** (-50 / 20)
    row["frames_opposite_phase_share"] = round(float((c[loud] < 0).mean()), 4) if loud.any() else None
    row["frame_corr_median"] = round(float(np.median(c[loud])), 3) if loud.any() else None
    return row


def measure(label, path, out):
    x, rate, kind = load(path)
    ch = x.shape[0]
    mono = x.mean(0)
    full = 32767 / 32768 if kind.startswith("PCM_16") else 1.0
    clipped, run = 0, 0
    for c in x:
        a, b = flat_run(c, full)
        clipped, run = clipped + a, max(run, b)
    row = {
        "label": label,
        "path": path,
        "kind": kind,
        "rate": rate,
        "channels": ch,
        "seconds": round(x.shape[1] / rate, 3),
        "peak": round(float(np.abs(x).max()), 5),
        "samples_at_full_scale": clipped,
        "share_at_full_scale": round(clipped / x.size, 7),
        "longest_flat_run": run,
        "samples_over_0p99": int((np.abs(x) >= 0.99).sum()),
        "rms_db": db(rms(x)),
        "crest_db": round(db(np.abs(x).max()) - db(rms(x)), 2),
        "dc": [round(float(c.mean()), 5) for c in x],
    }
    row.update(lufs(path, x, rate, out))
    n = int(0.05 * rate)
    k = mono.size // n
    lv = 20 * np.log10(np.sqrt((mono[: k * n].reshape(k, n) ** 2).mean(1)) + 1e-10)
    row["frame_level_db_p5"], row["frame_level_db_p50"], row["frame_level_db_p95"] = (
        round(float(np.percentile(lv, p)), 2) for p in (5, 50, 95)
    )
    row["share_frames_under_minus50"] = round(float((lv < -50).mean()), 3)
    row["hum_under_60hz_db"] = db(
        rms(signal.sosfiltfilt(signal.butter(6, 60, btype="low", fs=rate, output="sos"), mono))
    )
    if rate >= 32000:
        row["hiss_over_12k_db"] = db(
            rms(signal.sosfiltfilt(signal.butter(6, 12000, btype="high", fs=rate, output="sos"), mono))
        )
    f, pxx = signal.welch(mono, rate, nperseg=4096)
    tot = pxx.sum()
    for name, lo, hi in (("0_300", 0, 300), ("300_3400", 300, 3400), ("3400_8k", 3400, 8000), ("8k_up", 8000, 1e9)):
        row["energy_share_" + name] = round(float(pxx[(f >= lo) & (f < hi)].sum() / tot), 4)
    if ch == 2:
        row["stereo"] = stereo(x[0].astype(np.float64), x[1].astype(np.float64), rate)
    secs = []
    for s in range(int(np.ceil(x.shape[1] / rate))):
        seg = x[:, s * rate : (s + 1) * rate]
        r = {
            "s": s,
            "rms_db": db(rms(seg)),
            "peak": round(float(np.abs(seg).max()), 4),
            "full_scale": int((np.abs(seg) >= full).sum()),
        }
        if ch == 2 and seg.shape[1] > rate // 4:
            l, rr = seg[0].astype(np.float64), seg[1].astype(np.float64)
            r["corr"] = round(float(np.corrcoef(l, rr)[0, 1]), 3) if rms(l) and rms(rr) else None
            r["side_vs_mid_db"] = round(db(rms((l - rr) / 2)) - db(rms((l + rr) / 2)), 2)
        secs.append(r)
    row["per_second"] = secs
    png = out / f"spec-{label}.png"
    side = (x[0] - x[1]) / 2 if ch == 2 else None
    fig, ax = plt.subplots(3 if ch == 2 else 2, 1, figsize=(15, 9 if ch == 2 else 6.5), sharex=True)
    t = np.arange(x.shape[1]) / rate
    ax[0].plot(t, x[0], lw=0.3, color="tab:blue", label="left")
    if ch == 2:
        ax[0].plot(t, x[1], lw=0.3, color="tab:red", alpha=0.6, label="right")
    ax[0].axhline(1, color="k", lw=0.5, ls=":")
    ax[0].axhline(-1, color="k", lw=0.5, ls=":")
    ax[0].set_ylim(-1.05, 1.05)
    ax[0].legend(loc="upper right", fontsize=7)
    ax[0].set_title(
        f"{label}: peak {row['peak']}, full-scale samples {clipped}, {row['lufs']} LUFS, {Path(path).name}", fontsize=9
    )
    for a, sig_, name in ((ax[1], mono, "mid (L+R)/2"),) + (((ax[2], side, "side (L-R)/2"),) if ch == 2 else ()):
        a.specgram(sig_, NFFT=1024, Fs=rate, noverlap=768, cmap="magma", vmin=-130, vmax=-30)
        a.set_ylabel(name + " Hz")
        a.set_ylim(0, min(rate / 2, 16000))
    ax[-1].set_xlabel("s")
    ax[-1].set_xticks(np.arange(0, t[-1] + 0.5, 0.5))
    fig.tight_layout()
    fig.savefig(png, dpi=80)
    plt.close(fig)
    row["spectrogram"] = str(png)
    return row


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rows = [measure(*spec.split("=", 1), out) for spec in sys.argv[2:]]
    name = out / "rows-signal.json"
    old = json.loads(name.read_text()) if name.exists() else []
    keep = [r for r in old if r["label"] not in {x["label"] for x in rows}]
    name.write_text(json.dumps(keep + rows, indent=1))
    for r in rows:
        s = r.get("stereo", {})
        print(
            f"{r['label']:28s} {r['seconds']:6.2f}s peak {r['peak']:.4f} full {r['samples_at_full_scale']:5d} run {r['longest_flat_run']:3d} "
            f"lufs {r['lufs']} rms {r['rms_db']} p5 {r['frame_level_db_p5']} p50 {r['frame_level_db_p50']} corr {s.get('corr')} "
            f"s/m {s.get('side_vs_mid_db')} voice {s.get('side_vs_mid_db_voice_300_3400')} 1-2k {s.get('side_vs_mid_db_1_2k')} "
            f"2-4k {s.get('side_vs_mid_db_2_4k')} opp {s.get('frames_opposite_phase_share')} hiss {r.get('hiss_over_12k_db')}"
        )


if __name__ == "__main__":
    main()
