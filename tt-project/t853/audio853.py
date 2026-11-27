"""t853: is the Sol / low-res audio a uniform level drop or lost sound events? CPU only, reads clips, writes one JSON.

Per clip: ffmpeg ebur128 momentary (400 ms) and short-term (3 s) loudness over time, the 50 ms RMS envelope and its
level percentiles, octave-band energies (Welch), and gain-independent shape numbers (range, events, flatness).
Per dense-arm pair of one seed: the gap at each level percentile, in each band and over time. A uniform gain moves
every percentile and every band by the same dB and leaves the shape numbers alone. Per cell the same comparison
between the two dense seeds, as the spread to read the gaps against.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t853/audio853.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import signal

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t828"))
import cells828  # noqa: E402  (the sheet's own cell -> clip resolver; reads only)

OUT = Path("/home/smarton/fasth3/data/t853")
T832 = Path("/home/smarton/fasth3/data/exabox/t832-eros243-1127T161224/out/eros_f243_sol")
SHEET_AUDIO = Path("/home/smarton/fasth3/data/t828/audio.json")
RATE = 32000
FRAME = RATE // 20  # 50 ms
CENTRES = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000]
PCTS = (10, 50, 90, 99)


def db(p):
    return 10.0 * np.log10(np.maximum(p, 1e-20))


def wave(stem):
    for suffix in (".npy", ".audio.npy"):
        if Path(stem + suffix).exists():
            x = np.load(stem + suffix).astype(np.float64)
            return x.reshape(-1, x.shape[-1])[:2]
    raise FileNotFoundError(stem)


def ebur(mp4):
    """Momentary and short-term loudness over time and the integrated summary of the clip's own audio track."""
    err = subprocess.run(
        ["ffmpeg", "-nostats", "-hide_banner", "-threads", "1", "-i", mp4, "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True, check=True,
    ).stderr
    t, m, s = [], [], []
    for hit in re.finditer(r"\bt:\s*([\d.]+)\s+TARGET:\S+ LUFS\s+M:\s*(\S+)\s+S:\s*(\S+)", err):
        t.append(float(hit[1])); m.append(float(hit[2])); s.append(float(hit[3]))
    tail = err[err.rindex("Summary:"):]
    num = lambda pat: float(re.search(pat, tail)[1])
    return dict(t=t, m=m, s=s, lufs=num(r"I:\s+(-?[\d.]+) LUFS"), lra=num(r"LRA:\s+(-?[\d.]+) LU"), peak=num(r"Peak:\s+(-?[\d.]+) dBFS"))


def measure(stem):
    return measure_wave(wave(stem), stem + ".mp4", stem)


def measure_wave(x, media, stem):
    """The numbers of one track: x its (channels, samples) waveform, media the file ffmpeg reads the same track from."""
    e = ebur(media)
    n = x.shape[1] // FRAME
    env = db((x[:, : n * FRAME] ** 2).reshape(x.shape[0], n, FRAME).mean(axis=(0, 2)))
    f, psd = signal.welch(x, RATE, nperseg=4096, axis=-1)
    psd = psd.mean(axis=0)
    df = f[1] - f[0]
    edges = [(c / 2**0.5, c * 2**0.5) for c in CENTRES] + [(8000 * 2**0.5, RATE / 2)]
    bands = [float(db(psd[(f >= lo) & (f < hi)].sum() * df)) for lo, hi in edges]
    mid = psd[(f >= 100) & (f < 8000)]
    pct = {str(p): float(np.percentile(env, p)) for p in PCTS}
    loud = env > pct["50"] + 6.0
    return dict(
        stem=stem, seconds=x.shape[1] / RATE, lufs=e["lufs"], lra=e["lra"], peak=e["peak"],
        sample_peak=float(db(np.abs(x).max() ** 2)), rms=float(db((x**2).mean())),
        clipped=float((np.abs(x) >= 0.999).mean()), pct=pct, bands=bands,
        # gain-independent shape of the clip itself
        range_db=pct["99"] - pct["10"],  # loudest moments above the quiet bed
        crest_db=float(db(np.abs(x).max() ** 2) - db((x**2).mean())),
        event_share=float(loud.mean()),  # share of 50 ms frames more than 6 dB above the clip's median level
        events=int((np.diff(loud.astype(int)) == 1).sum() + int(loud[0])),
        flatness=float(np.exp(np.log(np.maximum(mid, 1e-30)).mean()) / mid.mean()),  # 1 = noise-like, 0 = tonal
        centroid_hz=float((f * psd).sum() / psd.sum()),
        t=e["t"], m=e["m"], s=e["s"], env=[round(float(v), 2) for v in env],
    )


def compare(a, b):
    """b minus a (a: dense or default). A uniform gain gives the same dB in every entry of pct and bands."""
    pct = {p: b["pct"][p] - a["pct"][p] for p in a["pct"]}
    strong = max(max(a["bands"]), max(b["bands"])) - 30.0  # bands that carry the sound in either clip
    use = [i for i in range(len(a["bands"])) if max(a["bands"][i], b["bands"][i]) >= strong]
    bands = [b["bands"][i] - a["bands"][i] for i in range(len(a["bands"]))]
    n = min(len(a["m"]), len(b["m"]))
    dm = np.array(b["m"][:n]) - np.array(a["m"][:n])
    dm = dm[np.array(a["t"][:n]) >= 0.4]  # the momentary window is full from 0.4 s
    k = min(len(a["env"]), len(b["env"]))
    return dict(
        lufs=b["lufs"] - a["lufs"], rms=b["rms"] - a["rms"], peak=b["peak"] - a["peak"], pct=pct,
        pct_spread=max(pct.values()) - min(pct.values()), top_minus_bed=pct["99"] - pct["10"],
        bands=bands, bands_used=use, band_std=float(np.std([bands[i] for i in use])),
        band_range=float(max(bands[i] for i in use) - min(bands[i] for i in use)),
        time_mean=float(dm.mean()), time_std=float(dm.std()), time_p5=float(np.percentile(dm, 5)), time_p95=float(np.percentile(dm, 95)),
        env_corr=float(np.corrcoef(a["env"][:k], b["env"][:k])[0, 1]),
        range_db=b["range_db"] - a["range_db"], crest_db=b["crest_db"] - a["crest_db"],
        event_share=b["event_share"] - a["event_share"], events=b["events"] - a["events"],
        flatness=b["flatness"] - a["flatness"], centroid_hz=b["centroid_hz"] - a["centroid_hz"],
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sheet = json.loads(SHEET_AUDIO.read_text())
    clips, pairs, spread, checks = {}, [], [], []
    by_cell = {}
    for cell in cells828.cells():
        if not cell["source"]:
            continue
        clips[cell["id"] + "_dense"] = measure(cell["dense"])
        by_cell.setdefault(cell["id"][:-3], {})[cell["seed"]] = cell["id"] + "_dense"
        for arm in cell["arms"]:
            key = f"{cell['id']}_{arm['arm']}"
            clips[key] = measure(arm["stem"])
            pairs.append(dict(id=key, group="sol", model=cell["model"], frames=cell["frames"], task=cell["task"], seed=cell["seed"],
                              arm=arm["arm"], base=cell["id"] + "_dense", clip=key, source=cell["source"]))
        for key in [cell["id"] + "_dense"] + [f"{cell['id']}_{a['arm']}" for a in cell["arms"]]:
            if key in sheet:  # the same tracks the sheet measured?
                checks.append((key, clips[key]["lufs"], sheet[key]["lufs"]))
    for forwards, arms in ((4, ["k2s23"]), (8, ["k2s23", "k4s23"])):
        base = f"lowres_f{forwards}_k0"
        clips[base] = measure(str(T832 / f"t2v_fox_f{forwards}_k0_s0"))
        for arm in arms:
            key = f"lowres_f{forwards}_{arm}"
            clips[key] = measure(str(T832 / f"t2v_fox_f{forwards}_{arm}_s0"))
            pairs.append(dict(id=key, group="lowres", model="eros", frames=243, task="t2v", seed=0, arm=f"{arm} ({forwards} forwards)",
                              base=base, clip=key, source="t832"))
    for pair in pairs:
        pair["d"] = compare(clips[pair["base"]], clips[pair["clip"]])
    for cell, seeds in sorted(by_cell.items()):
        if len(seeds) == 2:
            spread.append(dict(cell=cell, a=seeds[0], b=seeds[1], d=compare(clips[seeds[0]], clips[seeds[1]])))
    bad = [c for c in checks if abs(c[1] - c[2]) > 0.15]
    (OUT / "audio853.json").write_text(json.dumps(dict(clips=clips, pairs=pairs, spread=spread, sheet_mismatch=bad, centres=CENTRES + [13600]), indent=0))
    print(f"{len(clips)} clips, {len(pairs)} pairs, {len(spread)} dense seed pairs; sheet LUFS mismatches: {bad}")


if __name__ == "__main__":
    main()
