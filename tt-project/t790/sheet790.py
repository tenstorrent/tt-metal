"""t790 sheet: /home/smarton/fasth3/private/fasth3-preview-sheet/index.html (CPU only; run through harness/bin/fasth3-cpu).
Dense beside the Sol arm on the same seeds, VBench per arm, and each clip's audio judged by its own quality
(LUFS, LRA and true peak from ffmpeg's ebur128 on the mp4's audio track; clipped %: decoded samples at |x| >= 0.999;
floor: 10th percentile of the 50 ms frame levels; silent %: frames under -60 dBFS). Speech and sync are not measured:
the prompt (a fox in a snowy meadow) asks for no speech. Usage: sheet790.py [verdict.html]"""
import html
import json
import os
import re
import shutil
import statistics as st
import subprocess
import sys
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t790")
OUT = Path("/home/smarton/fasth3/private/fasth3-preview-sheet")
ARMS = {"fasth3_f158": "FastH3 dense, 6 s", "fasth3sol_f158": "FastH3 + Sol, 6 s", "eros4_f158": "10Eros-Max dense, 6 s",
        "fasth3_f243": "FastH3 dense, 10 s", "eros4_f243": "10Eros-Max dense, 10 s"}  # fasth3sol_f243: speed only (#794)
DIMS = ("subject_consistency", "background_consistency", "motion_smoothness", "imaging_quality")
AUD = (("lufs", "LUFS"), ("lra", "LRA LU"), ("tp", "true peak dBTP"), ("clip", "clipped %"), ("floor", "floor dBFS"), ("silent", "silent %"))


def audio(mp4):
    err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(mp4), "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"],
                         capture_output=True, text=True).stderr
    tail = err[err.rfind("Summary:"):]
    num = lambda key: float(m.group(1)) if (m := re.search(key + r":\s+(-?[\d.]+|-?inf)", tail)) else float("nan")  # noqa: E731
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vn", "-f", "f32le", "-ac", "2", "-ar", "32000", "-"],
                         capture_output=True).stdout
    w = np.frombuffer(pcm, np.float32).reshape(-1, 2).astype(np.float64)
    n = 1600 * (len(w) // 1600)
    lev = 10 * np.log10(np.maximum((w[:n].mean(1).reshape(-1, 1600) ** 2).mean(1), 1e-12))
    return {"lufs": num("I"), "lra": num("LRA"), "tp": num("Peak"), "clip": 100.0 * (np.abs(w) >= 0.999).mean(),
            "floor": float(np.percentile(lev, 10)), "silent": 100.0 * (lev < -60).mean()}


def vbench(unit, s):
    for p in (R / "vb" / f"{unit}_s{s}.log", R / "vb" / f"{unit}_s{s}.exa.out"):
        if p.exists() and (m := re.search(r"^VB (\{.*\})$", p.read_text(), re.M)):
            return json.loads(m.group(1))
    return {}


def table(head, rows):
    return ("<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>"
            + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>")


(OUT / "mp4").mkdir(parents=True, exist_ok=True)
vb_rows, au_rows, au_txt = [], [], []
for unit, name in ARMS.items():
    vb = [vbench(unit, s) for s in range(5)]
    vb_rows.append([name] + [f"{st.mean(v[d] for v in vb):.4f} <small>({', '.join(f'{v[d]:.3f}' for v in vb)})</small>" for d in DIMS])
    au = [audio(R / "out" / unit / f"seed{s}.mp4") for s in range(5)]
    for s, a in enumerate(au):
        au_txt.append(f"{unit} seed{s} " + " ".join(f"{k}={a[k]:.2f}" for k, _ in AUD))
    au_rows.append([name] + [f"{st.median(a[k] for a in au):.1f} <small>({min(a[k] for a in au):.1f} to {max(a[k] for a in au):.1f})</small>"
                             for k, _ in AUD])
    if unit.endswith("f158") and not unit.startswith("eros"):
        for s in range(5):
            dst = OUT / "mp4" / f"{unit}_s{s}.mp4"
            if not dst.exists():
                try:
                    os.link(R / "out" / unit / f"seed{s}.mp4", dst)
                except OSError:
                    shutil.copy2(R / "out" / unit / f"seed{s}.mp4", dst)
(OUT / "audio.txt").write_text("\n".join(au_txt) + "\n")
print("\n".join(au_txt))
vid = lambda u, s: f'<video src="mp4/{u}_s{s}.mp4" controls loop muted preload="metadata" width="660"></video>'  # noqa: E731
verdict = Path(sys.argv[1]).read_text() if len(sys.argv) > 1 else ""
imgs = [("look_solmid_f158.jpg", "FastH3 at 6 s, middle frame per seed: dense | Sol | 4x their difference"),
        ("look_solcrop_f158.jpg", "the same frame's centre at full size: dense | Sol | 4x difference (tile seams would show here)"),
        ("look_solstrips_f158.jpg", "per seed: 8 frames of FastH3 dense (upper row) over FastH3 + Sol (lower row), 6 s"),
        ("look_strips_f158.jpg", "per seed: 8 frames of FastH3 dense (upper) over 10Eros-Max dense (lower), 6 s"),
        ("look_strips_f243.jpg", "the same at 10 s"),
        ("look_mid_f158.jpg", "middle frame at full size: FastH3 dense | 10Eros-Max dense, 6 s"),
        ("look_mid_f243.jpg", "the same at 10 s")]
(OUT / "index.html").write_text(
    "<!doctype html><meta charset=utf-8><title>FastH3 Preview v1 on TT</title>"
    "<style>body{font:14px sans-serif;margin:16px}table{border-collapse:collapse;margin:8px 0}td,th{border:1px solid #999;padding:3px 8px}"
    "img{max-width:100%}small{color:#555}</style>"
    "<h2>FastH3 Preview v1 (FastVideo 4-step bundle) on TT: dense beside Sol</h2>"
    "<p>1344x768, 4 forwards, seeds 0-4, fox prompt, blx04. Sol = training-free Sol attention, all four forwards sparse, tau 1.0. "
    "FastH3 + Sol at 10 s is speed only (Sol's 10 s repeatability fix was not in this tree) and is not shown.</p>"
    + verdict
    + "<h3>VBench, mean of 5 seeds (per seed)</h3>" + table(["arm"] + [d.replace("_", " ") for d in DIMS], vb_rows)
    + "<h3>Audio by its own quality, median of 5 seeds (lowest to highest); not listened to</h3>" + table(["arm"] + [h for _, h in AUD], au_rows)
    + "<h3>FastH3 dense (left) beside FastH3 + Sol (right), 6 s, same seed</h3>"
    + "".join(f"<p>seed {s}<br>{vid('fasth3_f158', s)} {vid('fasth3sol_f158', s)}</p>" for s in range(5))
    + "".join(f"<h3>{html.escape(t)}</h3><a href='{f}'><img src='{f}'></a>" for f, t in imgs)
    + "<h3>Stage rows (medians and per seed), blx04</h3><pre>" + html.escape((R / "summary.txt").read_text()) + "</pre>")
print("wrote", OUT / "index.html")
