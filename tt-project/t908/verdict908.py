"""t908: per cell (length, job, seed) the served-export audio of dense and each Sol arm, the side-by-side pictures
and a page. CPU only: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t908/verdict908.py

Audio: every clip's raw track through sulphur's served H3 export (t863's export863.py, at HyperFlow's level:
h3.py audio_level_db -> audio_limit.LIFT_TARGET_DB), dense and arm measured alike. 'level with dense after export'
is t863's rule: loudness within 1 LU of dense, loudness range and crest factor not under dense by more than the
dense seed-to-seed spread.
Pictures: <PUB>/png/<cell>.png has 5 frames (first, 25%, 50%, 75%, last) in columns dense | hf3 | em and, per arm,
a row with the 672x384 window of largest difference at 2x, dense beside the arm. PSNR and PCC are a first pass only.
Writes <WORK>/verdict908.json and <PUB>/index.html."""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t863"))
import export863 as ex  # noqa: E402

WORK = Path("/home/smarton/fasth3/data/t908")
PUB = Path("/home/smarton/fasth3/private/sol-hyperflow")
ARMS = {"hf3": "Sol hf, 3 dense steps (tau 1.0, no sinks)", "em": "Sol 10Eros-Max setting (tau 1.13, 3 dense steps, sinks)"}
W, H, CW, CH = 1344, 768, 672, 384
# out/<folder>: frames, jobs, seeds. The last is user msg #1388's 4 more seeds of the 10 s image job, dense and hf3.
GROUPS = (("f158", 158, ("t2v", "fl2v"), (0, 1)), ("f243", 243, ("t2v", "fl2v"), (0, 1)), ("f243img", 243, ("fl2v",), (2, 3, 4, 5)))
ex.OUT, ex.SHEET = WORK, PUB


def frames(path):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    out = []
    while len(b := p.stdout.read(W * H * 3)) == W * H * 3:
        out.append(np.frombuffer(b, np.uint8).reshape(H, W, 3))
    p.wait()
    return np.stack(out)


def best_window(d):
    s = np.pad(d.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys, xs = np.arange(0, H - CH + 1, 16), np.arange(0, W - CW + 1, 16)
    win = s[ys[:, None] + CH, xs[None, :] + CW] - s[ys[:, None], xs[None, :] + CW] - s[ys[:, None] + CH, xs[None, :]] + s[ys[:, None], xs[None, :]]
    j, i = np.unravel_index(int(win.argmax()), win.shape)
    return int(xs[i]), int(ys[j])


def picture(cell, clips):
    """The cell's sheet and, per arm, PSNR and PCC against dense."""
    dense = frames(clips["dense"])
    picks = [round(q * (len(dense) - 1)) for q in (0, 0.25, 0.5, 0.75, 1)]
    arms = {a: frames(p) for a, p in clips.items() if a != "dense"}
    rows = [np.concatenate([dense[i]] + [v[i] for v in arms.values()], axis=1) for i in picks]
    nums = {}
    for a, v in arms.items():
        n = min(len(v), len(dense))
        f32 = lambda f: f.astype(np.float32)
        mse = np.array([((f32(dense[i]) - f32(v[i])) ** 2).mean() for i in range(n)])
        pcc = float(np.corrcoef(f32(dense[:n:8]).ravel(), f32(v[:n:8]).ravel())[0, 1])
        nums[a] = dict(psnr=float(10 * np.log10(255.0**2 / mse.mean())), pcc=pcc, frames=len(v))
        worst = max(picks, key=lambda i: float(np.abs(f32(dense[i]) - f32(v[i])).mean()))
        x0, y0 = best_window(np.abs(f32(dense[worst]) - f32(v[worst])).mean(axis=2))
        crop = lambda f: np.asarray(Image.fromarray(f[y0 : y0 + CH, x0 : x0 + CW]).resize((CW * 2, CH * 2), Image.NEAREST))
        pair = np.concatenate([crop(dense[worst]), crop(v[worst])], axis=1)
        Image.fromarray(pair).save(PUB / "look" / f"{cell}_{a}.png")
        rows.append(np.pad(pair, ((0, 0), (0, rows[0].shape[1] - pair.shape[1]), (0, 0))))
        nums[a].update(crop=dict(frame=int(worst), x=x0, y=y0))
    sheet = Image.fromarray(np.concatenate(rows, axis=0))
    ImageDraw.Draw(sheet).text((8, 8), "dense | " + " | ".join(arms) + "; last rows: 2x crop, dense | arm", fill=(255, 255, 0))
    sheet.save(PUB / "png" / f"{cell}.png")
    sheet.resize((sheet.width // 4, sheet.height // 4)).save(PUB / "thumb" / f"{cell}.jpg", quality=85)
    return nums


def main():
    for d in ("png", "thumb", "look", "mp4", "spec"):
        (PUB / d).mkdir(parents=True, exist_ok=True)
    (WORK / "export").mkdir(parents=True, exist_ok=True)
    mod, source = ex.served_module()
    ex.TARGET_DB = mod.LIFT_TARGET_DB
    cells, aud = {}, {}
    old = json.loads((WORK / "verdict908.json").read_text())["cells"] if (WORK / "verdict908.json").exists() else {}
    for key, frames_n, tasks, seeds in GROUPS:
        for task in tasks:
            for seed in seeds:
                root = WORK / "out" / key
                clips = {a: root / a / f"{task}_s{seed}.mp4" for a in ("dense", *ARMS)}
                clips = {a: p for a, p in clips.items() if p.exists() and p.with_suffix(".npy").exists()}
                if "dense" not in clips or len(clips) < 2:
                    continue
                cell = f"{key}_{task}_s{seed}"
                for a, p in clips.items():
                    aud[f"{cell}_{a}"] = ex.export(f"{cell}_{a}", str(p)[:-4], mod)
                    subprocess.run(ex.FF + ["-i", str(PUB / "mp4" / f"{cell}_{a}.mp4"), "-lavfi", "showspectrumpic=s=1000x300:legend=0",
                                            str(PUB / "spec" / f"{cell}_{a}.png")], check=True)
                kept = cell in old and (PUB / "png" / f"{cell}.png").exists()  # a rerun decodes only the new cells
                cells[cell] = dict(frames=frames_n, task=task, seed=seed, arms=old[cell]["arms"] if kept else picture(cell, clips))
    keys = ("lufs", "lra", "crest_db")
    pairs = [(f"{c[:-1]}0_dense", f"{c[:-1]}1_dense") for c in cells if c.endswith("s0")]
    gaps = [{k: abs(aud[a][k] - aud[b][k]) for k in keys} for a, b in pairs if a in aud and b in aud]
    spread = {k: float(np.mean([g[k] for g in gaps])) if gaps else 0.0 for k in keys}
    for cell, c in cells.items():
        base = aud[f"{cell}_dense"]
        for a, n in c["arms"].items():
            m = aud[f"{cell}_{a}"]
            n.update(lufs_d=m["lufs"] - base["lufs"], lra_d=m["lra"] - base["lra"], crest_d=m["crest_db"] - base["crest_db"],
                     events_d=m["events"] - base["events"], audio=ex.verdict(m["lufs"] - base["lufs"], base, m, spread))
    more = [c["arms"]["hf3"]["lufs_d"] for cell, c in cells.items() if cell.startswith("f243img")]
    rule = dict(gaps_lu=more, median_lu=float(np.median(more)), median_abs_lu=float(np.median(np.abs(more)))) if more else None
    (WORK / "verdict908.json").write_text(json.dumps(dict(source=source, level_db=ex.TARGET_DB, spread=spread, more_seeds_10s_image=rule, cells=cells, audio=aud), indent=1))
    head = "<tr><th>cell</th><th>arm</th><th>served audio against dense</th><th>LU</th><th>range</th><th>crest</th><th>events</th><th>PSNR dB</th><th>PCC</th></tr>"
    body = []
    for cell, c in cells.items():
        vids = "".join(f"<figure><video controls preload=none width=440 src='mp4/{cell}_{a}.mp4'></video><figcaption>{a}</figcaption></figure>" for a in ("dense", *c["arms"]))
        rows = "".join(
            f"<tr><td>{cell}</td><td>{html.escape(ARMS[a])}</td><td>{n['audio']}</td><td>{n['lufs_d']:+.1f}</td><td>{n['lra_d']:+.1f}</td>"
            f"<td>{n['crest_d']:+.1f}</td><td>{n['events_d']:+d}</td><td>{n['psnr']:.1f}</td><td>{n['pcc']:.4f}</td></tr>" for a, n in c["arms"].items())
        specs = "".join(f"<figure><img width=440 src='spec/{cell}_{a}.png'><figcaption>{a}: spectrogram of the served track</figcaption></figure>" for a in ("dense", *c["arms"]))
        body.append(f"<h2>{cell}: {c['frames']} frames, {c['task']}, seed {c['seed']}</h2><table>{head}{rows}</table>"
                    f"<div class=v>{vids}</div><div class=v>{specs}</div><a href='png/{cell}.png'><img src='thumb/{cell}.jpg'></a>")
    notes = (HERE / "page-notes.html").read_text() if (HERE / "page-notes.html").exists() else ""
    (PUB / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Sol-Attn on HyperFlow: dense beside the 3-dense-step arms</title>"
        "<style>body{font:14px sans-serif;margin:20px}table{border-collapse:collapse}td,th{border:1px solid #999;padding:3px 7px}"
        ".v{display:flex;gap:8px}figure{margin:6px 0}img{max-width:100%}</style>"
        "<h1>Sol-Attn on HyperFlow: dense beside the 3-dense-step arms</h1>"
        f"<p>Audio is each clip's track after sulphur's served export (lift to {ex.TARGET_DB:.0f} dB, limiter, AAC 192k); the videos carry it. "
        "PSNR and PCC against dense are a first pass, not the verdict. Sheets: dense | hf3 | em at 5 frames, then per arm the window of "
        "largest difference at 2x, dense beside the arm.</p>" + notes + "".join(body))
    for cell, c in cells.items():
        for a, n in c["arms"].items():
            print(f"{cell:16s} {a:4s} audio {n['lufs_d']:+5.1f} LU lra {n['lra_d']:+5.1f} crest {n['crest_d']:+5.1f} events {n['events_d']:+d} | {n['audio']} | psnr {n['psnr']:.1f} pcc {n['pcc']:.4f}")
    print("spread", {k: round(v, 2) for k, v in spread.items()}, "level", ex.TARGET_DB, "cells", len(cells), "10 s image, seeds 2-5:", rule)


if __name__ == "__main__":
    main()
