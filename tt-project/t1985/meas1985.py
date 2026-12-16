"""Task 1985: rows of the candidate post-filters, measured as task 1981's reader does (STFT 2048, hop 512, Hann, speech
frames picked on the mid signal), with the bands of the order: below 150 Hz, 150 Hz-5 kHz, above 5 kHz.
python meas1985.py <arms dir> <out.jsonl> <label>:<full-h3 label>...
Per clip and arm one JSON row: side against mid (dB) whole and in the three bands, voice-band energy of the output against the
mean of the input's two channels (dB; whole band, worst third-octave band, 5th-percentile frame), loudness of the stereo file
(BS.1770: both channels' power summed, gated) and of the mono mix, peak, samples at full scale and the new ones."""
import json, sys
from pathlib import Path
import numpy as np
from scipy import signal
sys.path.insert(0, str(Path(__file__).parent))
from read1981 import kw, db

FS = 32000
B3 = [(0, 150), (150, 5000), (5000, 16001)]
THIRD = [(f / 2 ** (1 / 6), f * 2 ** (1 / 6)) for f in (200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000)]


def lufs_stereo(x):
    y = np.stack([kw(c, FS) for c in x]); n, hop = int(0.4 * FS), int(0.1 * FS)
    z = np.array([np.sum(np.mean(y[:, i:i + n] ** 2, axis=1)) for i in range(0, y.shape[1] - n + 1, hop)])
    L = -0.691 + 10 * np.log10(z + 1e-12); g = z[L > -70]
    rel = -0.691 + 10 * np.log10(g.mean()) - 10; g = z[L > max(-70, rel)]
    return round(float(-0.691 + 10 * np.log10(g.mean() + 1e-12)), 2)


def lufs_mono(m):
    y = kw(m, FS); n, hop = int(0.4 * FS), int(0.1 * FS)
    z = np.array([np.mean(y[i:i + n] ** 2) for i in range(0, y.size - n + 1, hop)])
    L = -0.691 + 10 * np.log10(z + 1e-12); g = z[L > -70]
    rel = -0.691 + 10 * np.log10(g.mean()) - 10; g = z[L > max(-70, rel)]
    return round(float(-0.691 + 10 * np.log10(g.mean() + 1e-12)), 2)


def stft(x):
    f, _, Z = signal.stft(x, fs=FS, window="hann", nperseg=2048, noverlap=1536, boundary=None, padded=False)
    return f, Z


def row(label, arm, x, x0):
    """x: the arm's output, x0: the raw clip it was made from (2 x n)."""
    f, Z = stft(x); _, Z0 = stft(x0)
    M = np.abs((Z[0] + Z[1]) / 2) ** 2; S = np.abs((Z[0] - Z[1]) / 2) ** 2
    M0 = np.abs((Z0[0] + Z0[1]) / 2) ** 2
    e = M0[(f >= 100) & (f <= 8000)].sum(axis=0); sp = e > np.percentile(e, 95) * 10 ** (-25 / 10)  # the reader's speech frames, on the raw clip's mid
    pick = lambda lo, hi: (f >= lo) & (f < hi)
    Ms, Ss = M[:, sp].mean(axis=1), S[:, sp].mean(axis=1)
    sm = lambda lo, hi: None if Ss[pick(lo, hi)].sum() <= 1e-18 else db(Ss[pick(lo, hi)].sum() / Ms[pick(lo, hi)].sum())
    P = (np.abs(Z[0]) ** 2 + np.abs(Z[1]) ** 2) / 2; P0 = (np.abs(Z0[0]) ** 2 + np.abs(Z0[1]) ** 2) / 2  # mean power of the two channels
    vb = pick(150, 5000)
    fr = 10 * np.log10(P[vb][:, sp].sum(axis=0) / P0[vb][:, sp].sum(axis=0))
    third = {int(round((lo * hi) ** 0.5)): round(db(P[pick(lo, hi)][:, sp].sum() / P0[pick(lo, hi)][:, sp].sum()), 2) for lo, hi in THIRD}
    worst = min(third, key=third.get)
    full = np.abs(x) >= 0.999; full0 = np.abs(x0) >= 0.999
    return {"label": label, "arm": arm,
            "side_mid_db": sm(0, 16001), "side_mid_below150": sm(*B3[0]), "side_mid_150_5k": sm(*B3[1]), "side_mid_above5k": sm(*B3[2]),
            "voice_energy_db": round(db(P[vb][:, sp].sum() / P0[vb][:, sp].sum()), 2), "voice_energy_frame_p5_db": round(float(np.percentile(fr, 5)), 2),
            "voice_energy_frame_min_db": round(float(fr.min()), 2), "voice_energy_worst_third_db": third[worst], "voice_energy_worst_third_hz": worst,
            "lufs_stereo": lufs_stereo(x), "lufs_stereo_change": round(lufs_stereo(x) - lufs_stereo(x0), 2), "lufs_mono_mix": lufs_mono(x.mean(axis=0)),
            "peak_dbfs": round(float(20 * np.log10(np.abs(x).max() + 1e-12)), 2), "peak_lin": round(float(np.abs(x).max()), 4),
            "at_full_scale": int(full.any(axis=0).sum()), "over_1p0": int((np.abs(x) > 1.0).any(axis=0).sum()),
            "new_at_full_scale": int((full & ~full0).any(axis=0).sum()), "over_0p9": int((np.abs(x) >= 0.9).any(axis=0).sum()),
            "max_abs_change_outside_band": None, "lr_corr": round(float(np.corrcoef(x[0], x[1])[0, 1]), 4)}


def main():
    d = Path(sys.argv[1]); out = open(sys.argv[2], "w")
    ld = lambda n: np.load(d / n, allow_pickle=False).astype(np.float64)
    for a in sys.argv[3:]:
        label, ref = a.split(":")
        x0 = ld(f"{label}--raw.npy")
        rows = [row(label, "raw", x0, x0)]
        for arm in ("sidecut", "mono", "sidescale"):
            if (d / f"{label}--{arm}.npy").exists():
                rows.append(row(label, arm, ld(f"{label}--{arm}.npy"), x0))
        if ref != "none":
            r = ld(f"{ref}--raw.npy"); rr = row(ref, "raw", r, r); rr["ref_of"] = label; rows.append(rr)
        for r in rows:
            out.write(json.dumps(r) + "\n"); print("ROW " + json.dumps(r), flush=True)
    out.close()


if __name__ == "__main__":
    main()
