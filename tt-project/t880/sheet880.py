"""t880: 10Eros-Max v1.0 Turbo, dense beside the Sol preset (3 dense steps) and the card's setting (2), 6 s and 10 s.

CPU only; reads the clips blx04 jobs 907 (6 s) and 923 (10 s) wrote and writes /home/smarton/fasth3/private/sol-audio-preset/.
- audio: each clip's raw track through sulphur's served export, measured as task 863 did (tt-project/t863/export863.py,
  -15 dB, its verdict rule), dense and the arms alike;
- look: per-frame PSNR against dense, full-size frames (the worst frame and the middle one), and task 821's grid check
  (the luma step across every 8/16/32 px boundary against the step elsewhere) for each arm and its difference to dense,
  beside the same numbers for two dense seeds.

Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t880/sheet880.py [measure|page]
"""
from __future__ import annotations

import html
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "t863"), str(HERE.parent / "t821"), str(HERE)]
import export863  # noqa: E402
from sheet821 import grid, luma, rgb  # noqa: E402

DATA = Path("/home/smarton/fasth3/data/t880")
PUB = Path("/home/smarton/fasth3/private/sol-audio-preset")
ARMS = ["dense", "card13", "preset"]
NAME = {"dense": "dense", "card13": "Sol, the card's setting (2 dense steps)", "preset": "Sol preset (3 dense steps)"}
SECONDS = {158: "6 s", 243: "10 s"}
JOB = {158: 907, 243: 923}
SEEDS = (0, 1)


def stem(n, arm, seed):
    return DATA / "out" / f"f{n}" / arm / f"fox_s{seed}"


def audio(n):
    export863.OUT, export863.SHEET = DATA / "audio" / f"f{n}", PUB / f"f{n}"
    export863.CLIPS, export863.ARMS = DATA / "out" / f"f{n}", ARMS
    export863.main()
    return json.loads((export863.OUT / "audio863.json").read_text())


def look(n, seed):
    v = {arm: luma(str(stem(n, arm, seed)) + ".mp4") for arm in ARMS}
    k = min(len(x) for x in v.values())
    dense = v["dense"][:k:6].astype(np.float32)
    out = dict(frames=k, grid_dense=grid(dense))
    (PUB / "png").mkdir(parents=True, exist_ok=True)
    for arm in ARMS[1:]:
        mse = ((v["dense"][:k].astype(np.float32) - v[arm][:k]) ** 2).mean(axis=(1, 2))
        psnr = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-9))
        out[arm] = dict(psnr_mean=float(psnr.mean()), psnr_min=float(psnr.min()), worst=int(psnr.argmin()),
                        grid=grid(v[arm][:k:6].astype(np.float32)), grid_diff=grid(v[arm][:k:6].astype(np.float32) - dense))
    for tag, idx in (("worst", out["preset"]["worst"]), ("mid", k // 2)):
        out[tag] = idx
        ims = [rgb(str(stem(n, arm, seed)) + ".mp4", idx) for arm in ARMS]
        for arm, im in zip(ARMS, ims):
            Image.fromarray(im).save(PUB / "png" / f"f{n}_s{seed}_{arm}_{tag}.png")
        (DATA / "look").mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.concatenate([ims[0], ims[2]], axis=0)).save(DATA / "look" / f"f{n}_s{seed}_{tag}.jpg", quality=92)  # dense over preset
    return out


def do_measure():
    out = {}
    for n in SECONDS:
        a = audio(n)
        two = [luma(str(stem(n, "dense", s)) + ".mp4")[::6].astype(np.float32) for s in SEEDS]
        k = min(len(x) for x in two)
        out[str(n)] = dict(audio={k2: a[k2] for k2 in ("source", "raw", "exp", "rows", "spread")},
                           look={str(s): look(n, s) for s in SEEDS}, control=grid(two[0][:k] - two[1][:k]))
    table = subprocess.run([sys.executable, "-I", str(HERE / "fasth3_ab.py"), "table", str(DATA / "out" / "f158" / "results.jsonl")],
                           capture_output=True, text=True).stdout
    out["tables"] = {str(n): subprocess.run([sys.executable, "-I", str(HERE / "fasth3_ab.py"), "table", str(DATA / "out" / f"f{n}" / "results.jsonl")],
                                            capture_output=True, text=True).stdout for n in SECONDS} if table else {}
    (DATA / "sheet.json").write_text(json.dumps(out, indent=0))


def do_page():
    d = json.loads((DATA / "sheet.json").read_text())
    e = html.escape
    row = lambda cells, tag="td": "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"
    g = lambda x: " / ".join(f"{x[k]:.2f}" for k in ("x8", "x16", "x32", "y8", "y16", "y32"))
    body = []
    for n, secs in SECONDS.items():
        c = d[str(n)]
        a = c["audio"]
        body.append(f"<h2>{secs} ({n} frames), blx04 job {JOB[n]}</h2>")
        if d.get("tables", {}).get(str(n)):
            body.append(f"<h3>Times (steady clips; set-up, forwards and decode apart)</h3><pre>{e(d['tables'][str(n)])}</pre>")
        body.append(f"<h3>Audio after sulphur's served export (-15 dB, {e(a['source']['head'])})</h3><table>")
        body.append(row(["clip", "raw LUFS", "lift dB", "served LUFS", "loudness range LU", "crest dB", "true peak dBFS", "clipped %",
                         "against dense: served LU / range / crest", "verdict"], "th"))
        rows = {r["id"]: r for r in a["rows"]}
        for key, x in a["exp"].items():
            r = rows.get(key)
            body.append(row([key, f"{a['raw'][key]['lufs']:.1f}", f"{x['lift_db']:.1f}" + ("*" if x["lift_at_bound"] else ""), f"{x['lufs']:.1f}",
                             f"{x['lra']:.1f}", f"{x['crest_db']:.1f}", f"{x['peak']:.1f}", f"{x['clipped'] * 100:.3f}",
                             f"{r['exp_d']:+.1f} / {r['lra_d']:+.1f} / {r['crest_d']:+.1f}" if r else "", e(r["verdict"]) if r else ""]))
        body.append(f"</table><p>Dense seed spread: {a['spread']['lufs']:.2f} LU served loudness, {a['spread']['lra']:.1f} LU range, "
                    f"{a['spread']['crest_db']:.1f} dB crest. * the lift is at its bound.</p>")
        body.append("<h3>Look</h3><table>")
        body.append(row(["seed", "arm", "PSNR against dense, mean / worst frame (dB)", "grid, arm: x8 / x16 / x32 / y8 / y16 / y32",
                         "grid, arm minus dense"], "th"))
        for s in SEEDS:
            k = c["look"][str(s)]
            body.append(row([s, "dense", "", g(k["grid_dense"]), ""]))
            for arm in ARMS[1:]:
                body.append(row([s, e(NAME[arm]), f"{k[arm]['psnr_mean']:.1f} / {k[arm]['psnr_min']:.1f} (frame {k[arm]['worst']})",
                                 g(k[arm]["grid"]), g(k[arm]["grid_diff"])]))
        body.append(row(["0 and 1", "dense seed 0 minus dense seed 1", "", "", g(c["control"])]) + "</table>")
        body.append("<p>Grid: the mean luma step across every 8, 16 and 32 px boundary over the mean step elsewhere; 1.00 is no grid.</p>")
        for s in SEEDS:
            k = c["look"][str(s)]
            body.append(f"<h3>{secs}, seed {s}: the clips with the served audio</h3><div class=r>")
            body += [f"<figure><video controls preload=none poster='png/f{n}_s{s}_{arm}_mid.png' src='f{n}/mp4/{arm}_fox_s{s}.mp4'></video>"
                     f"<figcaption>{e(NAME[arm])}</figcaption></figure>" for arm in ARMS]
            body.append("</div>")
            for tag, what in (("worst", f"frame {k['worst']}, the preset's worst against dense"), ("mid", f"frame {k['mid']}, the middle one")):
                body.append(f"<p>{what} (click for full size)</p><div class=r>")
                body += [f"<figure><a href='png/f{n}_s{s}_{arm}_{tag}.png'><img loading=lazy src='png/f{n}_s{s}_{arm}_{tag}.png'></a>"
                         f"<figcaption>{e(NAME[arm])}</figcaption></figure>" for arm in ARMS]
                body.append("</div>")
    page = f"""<!doctype html><meta charset=utf-8><title>10Eros-Max: dense beside the Sol preset</title>
<style>body{{font:14px sans-serif;margin:20px;max-width:1700px}}table{{border-collapse:collapse}}td,th{{border:1px solid #bbb;padding:3px 8px;text-align:right}}
.r{{display:flex;gap:8px}}figure{{margin:0;flex:1}}video,img{{width:100%}}pre{{overflow-x:auto;background:#f4f4f4;padding:8px}}</style>
<h1>10Eros-Max v1.0 Turbo (v1t, 8 forwards, 1344x768, text job): dense beside Sol-Attn</h1>
<p>Task 880. Same prompt (fox), seeds and frames in every arm. The preset is tau 1.13, 3 dense steps, sinks on
(<code>H3_SOL_ATTN=1 H3_SOL_PRESET=10eros-max</code>); the card's setting keeps 2 steps dense. Each clip plays the audio
sulphur would serve: the raw track through its export (lift to -15 dB, limit, AAC 192k).</p>
<p><b>Verdict (2026-11-27 PST).</b> 6 s holds: the preset's served audio is level with dense on both seeds, and the look
shows no seams, tile artifacts or blur. Sol-Attn with the preset is therefore on by default for this model's clips up to
6 s (158 frames); <code>H3_SOL_ATTN=0</code> turns it off. 10 s does not hold: the served audio stays about 2 LU under
dense with fewer sound events, and seed 1 also loses crest. Clips over 6 s run dense by default;
<code>H3_SOL_ATTN=1</code> runs the preset at every length. The card's setting is quieter at both lengths.</p>
{''.join(str(b) for b in body)}"""
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB / "index.html").write_text(page)
    print(PUB / "index.html")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("measure", "all"):
        do_measure()
    if what in ("page", "all"):
        do_page()
