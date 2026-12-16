"""Task 1980 check B: per-stage rows of our device audio decoder against the authors' fp32 decode
of the same latents, and the wav pairs for listening.

  stages1980.py <model tag> <our out dir> <ref dir> <pairs dir> <pair name>

Ours (drive1980.py): lat-N.npy, proj-N.npy (dec_in_proj on the device), wav-served-N.npy (the
decode the clip used), wav-replay-N.npy (second decode, kept trace), wav-untraced-s*.npy (speed
default off: no trace), audio-*.npy (the pipeline's result). Authors' (ref1980.py): ref-proj.npy,
ref-wav.npy. Prints one `T1980 row {json}` line per row and writes rows.json beside the pairs.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export1980 import RATE, load, lufs, one, rows, write_wav  # noqa: E402

NFFT, HOP, NMEL = 1024, 256, 80
BANDS = ((0, 1000), (1000, 4000), (4000, 8000), (8000, 16000))


def mel_fb():
    hz2mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel2hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = mel2hz(np.linspace(hz2mel(0), hz2mel(RATE / 2), NMEL + 2))
    f = np.fft.rfftfreq(NFFT, 1 / RATE)
    fb = np.zeros((NMEL, f.size))
    for i in range(NMEL):
        lo, c, hi = edges[i:i + 3]
        fb[i] = np.clip(np.minimum((f - lo) / (c - lo), (hi - f) / (hi - c)), 0, None)
    return fb, edges[1:-1]


def power(a):
    _, _, z = signal.stft(a, RATE, nperseg=NFFT, noverlap=NFFT - HOP, axis=-1)
    return np.abs(z) ** 2  # (channels, bins, frames)


def spectral(ref, x):
    """Mel error (dB) and log-spectral distance over the frames where the reference is not silent."""
    pr, px = power(ref), power(x)
    fb, centres = mel_fb()
    mr, mx = np.einsum("mf,cft->cmt", fb, pr), np.einsum("mf,cft->cmt", fb, px)
    live = pr.sum(1) > pr.sum(1).max() * 1e-6  # frames within 60 dB of the loudest
    floor = mr.max() * 1e-9
    d = 10 * np.log10(mx + floor) - 10 * np.log10(mr + floor)  # ours minus authors'
    d = np.moveaxis(d, 1, 2)[live]  # (frames, mel)
    out = {"mel_err_db": round(float(np.abs(d).mean()), 3), "mel_bias_db": round(float(d.mean()), 3)}
    for lo, hi in BANDS:
        k = (centres >= lo) & (centres < hi)
        out[f"mel_err_{lo // 1000}-{hi // 1000}k_db"] = round(float(np.abs(d[:, k]).mean()), 3)
        out[f"mel_bias_{lo // 1000}-{hi // 1000}k_db"] = round(float(d[:, k].mean()), 3)
    sfloor = pr.max() * 1e-9
    ls = 10 * np.log10(px + sfloor) - 10 * np.log10(pr + sfloor)
    out["lsd_db"] = round(float(np.sqrt((np.moveaxis(ls, 1, 2)[live] ** 2).mean(-1)).mean()), 3)
    return out


def worst_window(ref, x, sec=0.5):
    n = int(sec * RATE)
    m = (ref.shape[1] // n) * n
    e = ((ref[:, :m] - x[:, :m]) ** 2).reshape(ref.shape[0], -1, n).sum((0, 2))
    p = (ref[:, :m] ** 2).reshape(ref.shape[0], -1, n).sum((0, 2))
    r = 10 * np.log10(e / np.maximum(p, 1e-12) + 1e-12)
    i = int(r.argmax())
    return {"worst_500ms_resid_db": round(float(r[i]), 1), "worst_500ms_at_s": round(i * sec, 1)}


def wave_row(ref, x):
    r = rows(ref, x)
    r["max_abs_diff"] = round(float(np.abs(ref - x).max()), 5)
    r.update(spectral(ref, x))
    r.update(worst_window(ref, x))
    r.update({f"ours_{k}": v for k, v in one(x).items()})
    return r


def main():
    tag, ours, ref, pairs, name = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5]
    pairs.mkdir(parents=True, exist_ok=True)
    n = max(int(p.stem.split("-")[1]) for p in ours.glob("lat-*.npy"))
    out = []

    def emit(stage, **kw):
        out.append({"model": tag, "stage": stage, **kw})
        print("T1980 row " + json.dumps(out[-1]), flush=True)

    a, b = np.load(ours / f"proj-{n}.npy").astype(np.float64), np.load(ref / "ref-proj.npy").astype(np.float64)
    emit("dec_in_proj", shape=list(a.shape), rel_err=float(np.linalg.norm(a - b) / np.linalg.norm(b)),
         resid_db=round(float(20 * np.log10(np.linalg.norm(a - b) / np.linalg.norm(b) + 1e-30)), 1),
         corr=round(float(np.corrcoef(a.ravel(), b.ravel())[0, 1]), 7), max_abs_diff=float(np.abs(a - b).max()),
         ref_rms=float(np.sqrt((b ** 2).mean())))

    rw = load(ref / "ref-wav.npy")
    emit("authors waveform", **one(rw))
    served = load(ours / f"wav-served-{n}.npy")
    for label, p in (("served", ours / f"wav-served-{n}.npy"), ("trace replay", ours / f"wav-replay-{n}.npy"),
                     *((("no trace (speed default off)", q) for q in sorted(ours.glob("wav-untraced-*.npy"))))):
        if p.exists():
            emit(f"waveform, {label} | authors", **wave_row(rw, load(p)))
    for p in sorted(ours.glob("audio-*.npy")):
        x = load(p)
        m = min(x.shape[1], served.shape[1])
        emit("pipeline result | decoder output", file=p.name, samples=[int(x.shape[1]), int(served.shape[1])],
             max_abs_diff=float(np.abs(x[:, :m] - served[:, :m]).max()))

    po, pa = pairs / f"{name}-ours.wav", pairs / f"{name}-authors.wav"
    write_wav(po, served)
    write_wav(pa, rw)
    emit("pair", ours=str(po), authors=str(pa), rate=RATE, gain_db=0.0, lufs_ours=lufs(po), lufs_authors=lufs(pa),
         seconds=round(served.shape[1] / RATE, 3))
    (pairs / f"{name}-rows.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
