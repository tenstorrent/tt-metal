#!/usr/bin/env python3
"""t1006: the side-by-side sheet of the A/B (Sol on the full-resolution forward after the low-res forwards).
Adapted from t875/sheet875.py.

usage: fasth3-cpu python_env/bin/python -I sheet1006.py frames <clip folder>   the images (same seeds and frames)
       python3 sheet1006.py html                                               index.html from what exists

Sheet: /home/smarton/fasth3/private/t1006-sol-fullres/ (index.html, img/, bg/ from bgstab.py, mp4/ written by
audio1006.py with the soundtrack after sulphur's export). Per seed, one row per arm, top to bottom def, sol, full:
  s<seed>_overview.jpg  five frames across the clip, whole frame at 448x256
  s<seed>_half.jpg      two frames, whole frame at 672x384
  s<seed>_crop.png      the same two frames, centre 672x384 at full size (no scaling)
The tables come from /home/smarton/fasth3/data/t1006/{table,reconcile,sum,vbsum,bgsum,audio}.txt and the verdict from
verdict.json beside this script ({"verdict": "...", "look": "..."})."""
import datetime
import html
import json
import os
import subprocess
import sys
import zoneinfo
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t1006")
SHEET = Path("/home/smarton/fasth3/private/t1006-sol-fullres")
HERE = Path(__file__).resolve().parent
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1"]
WIDE, CLOSE = (40, 80, 120, 160, 200), (80, 160)
ARMS = {
    "def": "today's default: 3 forwards at 896x512, then 1 dense forward at 1344x768",
    "sol": "the option (H3_SOL_COUNT_LOWRES=1): 3 forwards at 896x512, then 1 Sol-Attn (sparse) forward at 1344x768",
    "full": "low-res off (MINIMAX_H3_LOWRES_STEPS=0): 4 forwards at 1344x768, the 4th Sol-Attn by the preset",
}
SEEDS = range(5)
RULE = (
    "verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side "
    "look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, "
    "speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass "
    "miss is reported, never a drop. background: a cell that swims does not land."
)


def image(clips, frames, per_frame, cols, out):
    pick = "+".join(f"eq(n\\,{n})" for n in frames)
    graph = ";".join(f"[{i}:v]select={pick},{per_frame},tile={cols}x1[r{i}]" for i in range(len(clips)))
    graph += ";" + "".join(f"[r{i}]" for i in range(len(clips))) + f"vstack=inputs={len(clips)}"
    cmd = FF + [a for c in clips for a in ("-i", str(c))] + ["-filter_complex", graph, "-frames:v", "1"]
    subprocess.run(cmd + (["-q:v", "2"] if out.suffix == ".jpg" else []) + [str(out)], check=True)


def frames(src):
    (SHEET / "img").mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        clips = [Path(src) / f"{a}_s{seed}.mp4" for a in ARMS]
        if not all(c.exists() for c in clips):
            print(f"seed {seed}: clips missing, no images")
            continue
        stem = SHEET / "img" / f"s{seed}"
        image(clips, WIDE, "scale=448:256", len(WIDE), Path(f"{stem}_overview.jpg"))
        image(clips, CLOSE, "scale=672:384", len(CLOSE), Path(f"{stem}_half.jpg"))
        image(clips, CLOSE, "crop=672:384", len(CLOSE), Path(f"{stem}_crop.png"))
        print(f"seed {seed}: images written")


def pre(path):
    return f"<pre>{html.escape(path.read_text().rstrip())}</pre>" if path.exists() else "<p><i>not in yet</i></p>"


def page():
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %b %d")
    v = json.loads((HERE / "verdict.json").read_text()) if (HERE / "verdict.json").exists() else None
    out = [
        "<!doctype html><meta charset=utf-8><title>Sol on the full-resolution forward after the low-res forwards</title>",
        "<style>body{font:14px sans-serif;margin:20px;max-width:1400px}img{max-width:100%;display:block;margin:4px 0}"
        "pre{background:#f4f4f4;padding:8px;overflow-x:auto;font-size:12px}h2{border-top:2px solid #888;padding-top:12px}"
        ".v{font-weight:bold;font-size:16px}video{width:440px}</style>",
        f"<h1>Sol-Attn on the full-resolution forward after the low-res forwards (task 1006), built {now}</h1>",
        "<p>10Eros-Max v1.0 Turbo as sulphur serves it, 1344x768, 10 s text to video, 4 forwards, two camera-motion prompts "
        "(a slow pan on even seeds, a sideways tracking shot on odd seeds), seeds 0-4, blx04. In every image the rows show "
        "the same frames of the same seed, top to bottom:</p><ol>" + "".join(f"<li>{html.escape(t)}</li>" for t in ARMS.values()) + "</ol>",
        f"<p>{html.escape(RULE)}</p>",
        f'<p class=v>{html.escape(v["verdict"])}</p><p>{html.escape(v.get("look", "")).replace(chr(10), "<br>")}</p>' if v else "<p class=v>verdict: not in yet</p>",
    ]
    for name, head in (("sum", "Clip seconds and the reconcile line of each arm (steady clips)"), ("table", "Timing split (steady clips; seconds)"),
                       ("reconcile", "Reconcile: the changed part against the whole clip"), ("vbsum", "VBench"),
                       ("bgsum", "Background stability"), ("audio", "Audio")):
        out.append(f"<h3>{head}</h3>" + pre(R / f"{name}.txt"))
    for seed in SEEDS:
        if not (SHEET / "img" / f"s{seed}_crop.png").exists():
            continue
        out.append(f"<h2>seed {seed}</h2>")
        out.append(f"<p>Frames {', '.join(map(str, WIDE))}, whole frame:</p><img src='img/s{seed}_overview.jpg'>")
        out.append(f"<p>Frames {CLOSE[0]} and {CLOSE[1]}, centre of the frame at full size:</p><img src='img/s{seed}_crop.png'>")
        out.append(f"<p>Frames {CLOSE[0]} and {CLOSE[1]}, whole frame at half size:</p><img src='img/s{seed}_half.jpg'>")
        vids = [a for a in ARMS if (SHEET / "mp4" / f"{a}_s{seed}.mp4").exists()]
        if vids:
            out.append("<p>Clips with the soundtrack after sulphur's export: " + " ".join(
                f"<figure style='display:inline-block;margin:4px'><video controls preload=none src='mp4/{a}_s{seed}.mp4'></video>"
                f"<figcaption>{a}</figcaption></figure>" for a in vids) + "</p>")
        for pair in ("sol-vs-def", "sol-vs-full"):
            pics = sorted((SHEET / "bg" / pair).glob(f"*s{seed}*")) if (SHEET / "bg" / pair).is_dir() else []
            out += [f"<p>Background measure, {pair}:</p><img src='bg/{pair}/{p.name}'>" for p in pics if p.suffix in (".jpg", ".png")]
    tmp = SHEET / f".index.html.{os.getpid()}"
    SHEET.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(SHEET / "index.html")
    print(f"{SHEET / 'index.html'} written {now}")


if sys.argv[1] == "frames":
    frames(sys.argv[2])
else:
    page()
