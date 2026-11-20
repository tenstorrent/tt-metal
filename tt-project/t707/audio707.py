#!/usr/bin/env python3
# t707: audio check of #702's A/B (ring-SDPA matmuls at LoFi against HiFi2) on 10Eros H3, seeds 0-4, CPU only.
# Reads <tag>.audio.npy (1, 2, N float32 at 32 kHz) of the arms hifi2 and lofi from data/t702/out_<arm> (seeds 0-2)
# and data/t707/out_<arm> (seeds 3-4). Writes data/t707/cmp/audio.json and audio.txt, and wavs of 4 pairs to hear.
# Measures:
#   1. distance between two clips: mean |log-mel a - log-mel b| in dB (80 mels, n_fft 2048, hop 512, floor -80 dBFS),
#      frame by frame ("mel") and on the long-term average spectrum ("ltas"). lofi against hifi2 of the same seed is
#      set beside hifi2 against hifi2 of another seed (same mode and case): the seed-to-seed distance.
#   2. per-clip figures that need no reference (level, peak, clipping, centroid, share of energy above 8 kHz,
#      flatness, silent share, L/R correlation): lofi-hifi2 gap beside hifi2's seed-to-seed sd.
import itertools, json, os, sys
from pathlib import Path

import numpy as np
from scipy.signal import stft

SR, NFFT, HOP, NMEL, FLOOR = 32000, 2048, 512, 80, -80.0
ROOTS = (Path("/home/smarton/fasth3/data/t702"), Path("/home/smarton/fasth3/data/t707"))
OUT = Path(os.environ.get("T707_CMP", "/home/smarton/fasth3/data/t707/cmp"))
MODES, CASES, SEEDS, ARMS = ("t2v", "fl2v"), ("ex1", "ex2"), (0, 1, 2, 3, 4), ("hifi2", "lofi")


def mel_bank():
    import librosa

    return librosa.filters.mel(sr=SR, n_fft=NFFT, n_mels=NMEL).astype(np.float64)


def find(arm, tag):
    for r in ROOTS:
        p = r / f"out_{arm}" / f"{tag}.audio.npy"
        if p.exists():
            return p
    return None


def db(x):
    return np.maximum(10.0 * np.log10(np.maximum(x, 1e-12)), FLOOR)


def analyse(wave, bank):
    w = np.asarray(wave, dtype=np.float64).reshape(2, -1)
    mono = w.mean(0)
    f, _, z = stft(mono, fs=SR, window="hann", nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    p = np.abs(z) ** 2  # (freq, frames)
    mel = bank @ p
    tot = p.sum(0) + 1e-20
    frame_db = 10.0 * np.log10(np.maximum((mono[: len(mono) // HOP * HOP].reshape(-1, HOP) ** 2).mean(1), 1e-12))
    lr = float(np.corrcoef(w[0], w[1])[0, 1]) if w[0].std() > 0 and w[1].std() > 0 else float("nan")
    stats = {
        "rms_dbfs": float(10.0 * np.log10(max((w**2).mean(), 1e-12))),
        "peak": float(np.abs(w).max()),
        "clip_pct": float(100.0 * (np.abs(w) >= 0.999).mean()),
        "centroid_hz": float(((f[:, None] * p).sum(0) / tot).mean()),
        "above_8k_pct": float(100.0 * p[f >= 8000].sum() / p.sum()),
        "flatness": float((np.exp(np.log(p + 1e-12).mean(0)) / (p.mean(0) + 1e-12)).mean()),
        "silent_pct": float(100.0 * (frame_db < -60.0).mean()),
        "lr_corr": lr,
        "nonfinite": int((~np.isfinite(np.asarray(wave))).sum()),
    }
    return {"mel": db(mel), "ltas": db(mel.mean(1)), "stats": stats}


def dist(a, b):
    return {"mel": float(np.abs(a["mel"] - b["mel"]).mean()), "ltas": float(np.abs(a["ltas"] - b["ltas"]).mean())}


def pooled_sd(groups):  # sd within groups, pooled
    ss = sum(((np.asarray(g) - np.mean(g)) ** 2).sum() for g in groups)
    dof = sum(len(g) - 1 for g in groups)
    return float(np.sqrt(ss / dof)) if dof > 0 else float("nan")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bank = mel_bank()
    clips, missing = {}, []
    for arm, mode, case, s in itertools.product(ARMS, MODES, CASES, SEEDS):
        tag = f"{mode}_{case}_s{s}"
        p = find(arm, tag)
        if p is None:
            missing.append(f"{arm}/{tag}")
            continue
        clips[arm, tag] = analyse(np.load(p), bank)
    res = {"missing": missing, "pairs": {}, "seed_pairs": {}, "stats": {}, "summary": {}}
    lines = ["t707 audio: lofi against hifi2, 10Eros H3 as served (32 kHz stereo, 10.1 s clips), seeds 0-4"]
    if missing:
        lines.append(f"MISSING {len(missing)} clips: {' '.join(missing)}")
    lines += ["", "1. log-mel distance in dB (mean absolute difference; 'mel' frame by frame, 'ltas' on the average spectrum)",
              f"{'mode case':10} {'lofi vs hifi2, same seed (mean, max)':>38} {'hifi2 vs hifi2, other seed (mean, min)':>40} {'ratio':>6}"]
    listen = []
    for mode, case in itertools.product(MODES, CASES):
        same, cross = {}, {}
        for s in SEEDS:
            tag = f"{mode}_{case}_s{s}"
            if ("hifi2", tag) in clips and ("lofi", tag) in clips:
                same[tag] = dist(clips["hifi2", tag], clips["lofi", tag])
        for a, b in itertools.combinations(SEEDS, 2):
            ta, tb = f"{mode}_{case}_s{a}", f"{mode}_{case}_s{b}"
            if ("hifi2", ta) in clips and ("hifi2", tb) in clips:
                cross[f"{ta}|s{b}"] = dist(clips["hifi2", ta], clips["hifi2", tb])
        res["pairs"].update(same)
        res["seed_pairs"].update(cross)
        if not same or not cross:
            continue
        row = {}
        for k in ("mel", "ltas"):
            sv, cv = [d[k] for d in same.values()], [d[k] for d in cross.values()]
            row[k] = {"same_mean": float(np.mean(sv)), "same_max": float(np.max(sv)), "cross_mean": float(np.mean(cv)),
                      "cross_min": float(np.min(cv)), "ratio": float(np.mean(sv) / np.mean(cv))}
            lines.append(f"{mode + ' ' + case:10} {k:5} {row[k]['same_mean']:15.2f} {row[k]['same_max']:15.2f} "
                         f"{row[k]['cross_mean']:23.2f} {row[k]['cross_min']:15.2f} {row[k]['ratio']:6.2f}")
        res["summary"][f"{mode}_{case}"] = row
        worst = max(same, key=lambda t: same[t]["mel"])
        listen.append((worst, same[worst]["mel"]))
    lines += ["", "per clip, lofi vs hifi2 of the same seed: " + "  ".join(f"{t} {d['mel']:.2f}/{d['ltas']:.2f}" for t, d in res["pairs"].items())]
    lines += ["", "2. per-clip figures without a reference: mean per arm over 5 seeds x 2 cases, gap, hifi2 seed-to-seed sd",
              f"{'mode':5} {'figure':13} {'hifi2':>10} {'lofi':>10} {'gap':>10} {'seed sd':>10} {'gap se':>8}  verdict"]
    keys = ("rms_dbfs", "peak", "clip_pct", "centroid_hz", "above_8k_pct", "flatness", "silent_pct", "lr_corr")
    for mode in MODES:
        for k in keys:
            groups, gaps, h, l = [], [], [], []
            for case in CASES:
                g = []
                for s in SEEDS:
                    tag = f"{mode}_{case}_s{s}"
                    if ("hifi2", tag) in clips and ("lofi", tag) in clips:
                        a, b = clips["hifi2", tag]["stats"][k], clips["lofi", tag]["stats"][k]
                        g.append(a); h.append(a); l.append(b); gaps.append(b - a)
                if len(g) > 1:
                    groups.append(g)
            if not gaps:
                continue
            sd = pooled_sd(groups)
            gap, se = float(np.mean(gaps)), float(np.std(gaps, ddof=1) / np.sqrt(len(gaps))) if len(gaps) > 1 else float("nan")
            verdict = "within spread" if abs(gap) <= sd else ("differs" if abs(gap) > 2 * se else "outside spread, not significant")
            res["stats"][f"{mode}_{k}"] = {"hifi2": float(np.mean(h)), "lofi": float(np.mean(l)), "gap": gap, "seed_sd": sd, "gap_se": se, "n": len(gaps), "verdict": verdict}
            lines.append(f"{mode:5} {k:13} {np.mean(h):10.4f} {np.mean(l):10.4f} {gap:+10.4f} {sd:10.4f} {se:8.4f}  {verdict}")
    bad = sum(c["stats"]["nonfinite"] for c in clips.values())
    res["nonfinite_samples"] = int(bad)
    lines += ["", f"non-finite samples over all clips: {bad}"]
    # 4 pairs to hear: per mode and case, the seed whose lofi clip is farthest from its hifi2 clip
    import soundfile as sf

    (OUT / "listen").mkdir(exist_ok=True)
    res["listen"] = []
    lines += ["", "3. pairs to hear (the seed with the largest lofi-hifi2 log-mel distance of each mode and case):"]
    for tag, d in listen:
        row = {"tag": tag, "mel_db": d}
        for arm in ARMS:
            w = np.load(find(arm, tag)).reshape(2, -1).T
            out = OUT / "listen" / f"{tag}_{arm}.wav"
            sf.write(out, np.clip(w, -1.0, 1.0), SR, subtype="PCM_16")
            row[arm] = str(out)
        res["listen"].append(row)
        lines.append(f"  {tag} ({d:.2f} dB): {row['hifi2']}  |  {row['lofi']}")
    (OUT / "audio.json").write_text(json.dumps(res, indent=1))
    (OUT / "audio.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
