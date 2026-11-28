#!/usr/bin/env python3
"""t875: the side-by-side sheet of the low-res first steps cells, 5 seeds each.

usage: fasth3-cpu python_env/bin/python -I sheet875.py frames <cell>   the cell's images (same frames, default on top)
       python3 sheet875.py html                                       index.html from what exists

Sheet: /home/smarton/fasth3/private/lowres-5seed-sheet/ (index.html, img/, mp4/ written by audio875.py with the
soundtrack after sulphur's export). Per cell and seed, one row per arm with the default on top:
  <cell>_s<seed>_overview.jpg  five frames across the clip, whole frame at 448x256
  <cell>_s<seed>_half.jpg      two frames, whole frame at 672x384
  <cell>_s<seed>_crop.png      the same two frames, centre 672x384 at full size (no scaling)
The tables come from /home/smarton/fasth3/data/t875/{table,reconcile,vbsum,audio}-<cell>.txt and the verdicts
from verdicts.json beside this script ({"<cell>": {"verdict": "...", "look": "..."}}).
"""
import datetime
import html
import json
import os
import subprocess
import sys
import zoneinfo
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t875")
SHEET = Path("/home/smarton/fasth3/private/lowres-5seed-sheet")
HERE = Path(__file__).resolve().parent
FF = ["ffmpeg", "-y", "-loglevel", "error", "-threads", "1"]
F243, F158 = ((40, 80, 120, 160, 200), (80, 160)), ((25, 55, 85, 115, 145), (55, 115))
# cell: (title, arms with the default first, (overview frames, close-up frames))
CELLS = {
    "eros243f4": ("10Eros-Max v1.0, 10 s (243 frames), 4 forwards", ["f4_k0", "f4_k2s23", "f4_k3s23"], F243),
    "hyperflow243": ("HyperFlow, 10 s (243 frames), 8 forwards", ["f8_k0", "f8_k2s23", "f8_k4s23"], F243),
    "base243": ("standard H3, 10 s (243 frames), 49 forwards", ["f49_k0", "f49_k24s23"], F243),
    "lightx2v158": ("LightX2V, 6 s (158 frames), 4 forwards", ["f4_k0", "f4_k2s23"], F158),
    "lightx2v243": ("LightX2V, 10 s (243 frames), 4 forwards", ["f4_k0", "f4_k2s23"], F243),
    "eros243f8": ("10Eros-Max v1.0, 10 s (243 frames), 8 forwards", ["f8_k0", "f8_k2s23", "f8_k4s23"], F243),
}
SEEDS = range(5)
RULE = (
    "verdict: PSNR/PCC/audio cosine are a first pass; video: VBench not worse than dense plus a side-by-side "
    "look (visible artifacts or tile seams fail); audio: its own quality (loudness, clipping, noise, "
    "speech/sync where there is speech) for dense and the arm alike, not similarity to dense; a first-pass "
    "miss is reported, never a drop"
)


def arm_text(arm):
    k = arm.split("_k")[1]
    return "default: every forward at 1344x768" if k == "0" else f"first {k.split('s')[0]} forwards at 896x512"


def image(clips, frames, per_frame, cols, out):
    pick = "+".join(f"eq(n\\,{n})" for n in frames)
    graph = ";".join(f"[{i}:v]select={pick},{per_frame},tile={cols}x1[r{i}]" for i in range(len(clips)))
    graph += ";" + "".join(f"[r{i}]" for i in range(len(clips))) + f"vstack=inputs={len(clips)}"
    cmd = FF + [a for c in clips for a in ("-i", str(c))] + ["-filter_complex", graph, "-frames:v", "1"]
    subprocess.run(cmd + (["-q:v", "2"] if out.suffix == ".jpg" else []) + [str(out)], check=True)


def frames(cell):
    _, arms, (wide, close) = CELLS[cell]
    (SHEET / "img").mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        clips = [R / "out" / cell / f"{a}_s{seed}.mp4" for a in arms]
        if not all(c.exists() for c in clips):
            print(f"{cell} seed {seed}: clips missing, no images")
            continue
        stem = SHEET / "img" / f"{cell}_s{seed}"
        image(clips, wide, "scale=448:256", len(wide), Path(f"{stem}_overview.jpg"))
        image(clips, close, "scale=672:384", len(close), Path(f"{stem}_half.jpg"))
        image(clips, close, "crop=672:384", len(close), Path(f"{stem}_crop.png"))
        print(f"{cell} seed {seed}: images written")


def pre(path):
    return f"<pre>{html.escape(path.read_text().rstrip())}</pre>" if path.exists() else "<p><i>not in yet</i></p>"


def page():
    now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles")).strftime("%H:%M PST %b %d")
    verdicts = json.loads((HERE / "verdicts.json").read_text()) if (HERE / "verdicts.json").exists() else {}
    out = [
        "<!doctype html><meta charset=utf-8><title>Low-res first steps, 5 seeds</title>",
        "<style>body{font:14px sans-serif;margin:20px;max-width:1400px}img{max-width:100%;display:block;margin:4px 0}"
        "pre{background:#f4f4f4;padding:8px;overflow-x:auto;font-size:12px}h2{border-top:2px solid #888;padding-top:12px}"
        ".v{font-weight:bold;font-size:16px}video{width:440px}</style>",
        f"<h1>Low-res first steps on 5 seeds (task 875), built {now}</h1>",
        "<p>Switch: MINIMAX_H3_LOWRES_STEPS with MINIMAX_H3_LOWRES_SCALE=2/3 (off by default): the first forwards run at "
        "896x512, the rest at 1344x768. All clips: 1344x768, text to video, the fox prompt, seeds 0-4, dense attention as "
        "sulphur serves, blx04, origin/ltx-rt 98bac7b10f3e. In every image the top row is the default and the rows under it "
        "are the arms in the order listed; all rows show the same frames of the same seed.</p>",
        f"<p>{html.escape(RULE)}</p>",
        "<p>" + " | ".join(f'<a href="#{c}">{html.escape(CELLS[c][0])}</a>' for c in CELLS) + "</p>",
    ]
    for cell, (title, arms, (wide, close)) in CELLS.items():
        out.append(f'<h2 id="{cell}">{html.escape(title)}</h2>')
        v = verdicts.get(cell)
        if v:
            out.append(f'<p class=v>{html.escape(v["verdict"])}</p><p>{html.escape(v.get("look", "")).replace(chr(10), "<br>")}</p>')
        else:
            out.append("<p class=v>verdict: not in yet</p>")
        out.append("<p>Rows, top to bottom: " + "; ".join(f"{i + 1}. {arm_text(a)}" for i, a in enumerate(arms)) + "</p>")
        for name, head in (("table", "Timing (steady clips; seconds)"), ("reconcile", "Reconcile: forwards + set-up against the whole clip"),
                           ("vbsum", "VBench"), ("audio", "Audio")):
            out.append(f"<h3>{head}</h3>" + pre(R / f"{name}-{cell}.txt"))
        for seed in SEEDS:
            if not (SHEET / "img" / f"{cell}_s{seed}_crop.png").exists():
                continue
            out.append(f"<h3>{html.escape(title)}: seed {seed}</h3>")
            out.append(f"<p>Frames {', '.join(map(str, wide))}, whole frame:</p><img src='img/{cell}_s{seed}_overview.jpg'>")
            out.append(f"<p>Frames {close[0]} and {close[1]}, centre of the frame at full size:</p><img src='img/{cell}_s{seed}_crop.png'>")
            out.append(f"<p>Frames {close[0]} and {close[1]}, whole frame at half size:</p><img src='img/{cell}_s{seed}_half.jpg'>")
            vids = [a for a in arms if (SHEET / "mp4" / f"{cell}_{a}_s{seed}.mp4").exists()]
            if vids:
                out.append("<p>Clips with the soundtrack after sulphur's export: " + " ".join(
                    f"<figure style='display:inline-block;margin:4px'><video controls preload=none src='mp4/{cell}_{a}_s{seed}.mp4'></video>"
                    f"<figcaption>{html.escape(arm_text(a))}</figcaption></figure>" for a in vids) + "</p>")
    tmp = SHEET / f".index.html.{os.getpid()}"
    SHEET.mkdir(parents=True, exist_ok=True)
    tmp.write_text("\n".join(out) + "\n")
    tmp.replace(SHEET / "index.html")
    print(f"{SHEET / 'index.html'} written {now}")


if sys.argv[1] == "frames":
    frames(sys.argv[2])
else:
    page()
