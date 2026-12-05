#!/usr/bin/env python3
"""page1320.py: task #1320. The page of RULE-WOBBLE.txt (/home/smarton/fasth3/private/erosmax-wobble-joins/).

  page1320.py clips OUT_DIR      per clip one mp4: the sign-text window (192 px, x3 nearest = 576 px) in colour and,
                                 under it, its difference video (|frame - frame before| x 8 on the stored Y plane).
                                 Every clip is encoded the same way (x264 veryfast crf 10, bframes=0, mbtree=0).
  page1320.py html OUT_DIR       index.html from the rows files in tt-project/t1320/

A clip is a lossless .yuv (1344x768 yuv420p) or one of this task's x264 exports (decoded to yuv420p first).
Colour: BT.601 limited range, as the clips are tagged. Run through tt-project/harness/bin/fasth3-cpu with python -I -B.
"""
import html
import json
import os
import subprocess
import sys

import numpy as np

W, H = 1344, 768
FR = W * H * 3 // 2
X0, Y0, Q, UP = 1150, 300, 192, 3
T = os.path.dirname(os.path.abspath(__file__))
E = "/home/smarton/fasth3/data/t1320/export"
V = "/home/smarton/fasth3/data/t1236/out/v1t"
SO = "/home/smarton/fasth3/data/t1280/out/v1te/v1te-ex4fl-10-f4-eu-s44-c1.yuv"
SN = "/home/smarton/fasth3/data/t1316/out/srv/srv-ex4fl-10-f4-eu-s44.yuv"
LX = "/home/smarton/fasth3/data/t1299/out/lxh/lxh-ex4s-n243-f4-a-s44.yuv"
N = "/home/smarton/fasth3/data/t1320/out/v1t"
OLD, NEW = "51a4e808fa4c (old join)", "1f60777b73a1 (new join)"
START = "start picture hedgehog ex4, seed 44, 10 s, 1344x768"
STREAM = "first+last picture hedgehog ex4 (stream shape), seed 44, 10 s, 1344x768"
# name (as in the rows files), rows file stem, clip, title, render, who gets it
CLIPS = [
    ("e6", "saved", f"{V}/v1t-ex4s-10-f6-eu-s44.yuv", "ErosMax one pass, 6 Euler forwards, lossless frames",
     f"{START}; blx04, task 1236, 08:10 PST 12-03, tree {OLD}",
     "nobody as it is: the judged cell (the order's 0.46 was read on an mp4 of these frames); no served path runs 6 Euler forwards today"),
    ("e6.sharp", "saved", f"{E}/e6.sharp.mp4", "the same frames, serving's x264 with the sharpen 0.5",
     f"{START}; frames as above, export on blx04's CPU 12-05",
     "what a one-pass ErosMax job would get at 6 forwards (not served today)"),
    ("e4.sharp", "saved", f"{E}/e4.sharp.mp4", "ErosMax one pass, 4 Euler forwards, serving's x264 with the sharpen 0.5",
     f"{START}; blx04, task 1236, 08:11 PST 12-03, tree {OLD}; export on blx04's CPU 12-05",
     "a one-pass ErosMax web job at 4 steps (a box or shape that two passes do not cover)"),
    ("e2p.raw", "saved", f"{E}/e2p.raw.mp4", "ErosMax two passes (8 small + 3 full LCM forwards), serving's x264, no sharpen",
     f"{START}; blx04, task 1236, 08:10 PST 12-03, tree {OLD}; export on blx04's CPU 12-05",
     "a web job outside a stream on f301/f302 (10 s 1344x768, text or start picture)"),
    ("n6", "sp", f"{N}/v1t-ex4s-10-f6-eu-s44.yuv", "ErosMax one pass, 6 Euler forwards, NEW join, lossless frames (same noise as e6)",
     f"{START}; blx04 job 737 (task 1320), 05:40-06:01 PST 12-05, tree {NEW}",
     "nobody as it is (lossless frames); every frame outside 17k+1 .. 17k+4 is byte-equal to e6"),
    ("hf6", "sp", f"{N}/v1t-ex4s-10-f6-eu-s44.hfloat.yuv", "the same chunk decodes, FLOAT join on the host (the floor of what a join can do)",
     f"{START}; float chunk decodes of job 737, joined on blx04's CPU 12-05",
     "nobody: no tree joins in float"),
    ("n6.sharp", "sp", f"{E}/n6.sharp.mp4", "one pass 6, NEW join, serving's x264 with the sharpen 0.5",
     f"{START}; frames of job 737, export on blx04's CPU 12-05",
     "what a one-pass ErosMax job would get at 6 forwards on a tree with the join fix (not served today)"),
    ("n4.sharp", "sp", f"{E}/n4.sharp.mp4", "one pass 4 Euler forwards, NEW join, serving's x264 with the sharpen 0.5",
     f"{START}; frames of job 737, export on blx04's CPU 12-05",
     "a one-pass ErosMax web job at 4 steps once serving runs a tree with the join fix"),
    ("n2p.raw", "sp", f"{E}/n2p.raw.mp4", "two passes (8 small + 3 full LCM forwards), NEW join, serving's x264, no sharpen",
     f"{START}; frames of job 737, export on blx04's CPU 12-05",
     "a web job outside a stream on f301/f302 (10 s 1344x768) once serving runs a tree with the join fix"),
    ("so", "stream", SO, "ErosMax stream shape, one pass, 4 Euler forwards, OLD join, lossless frames",
     f"{STREAM}; blx04 job 553 (task 1280), 18:08 PST 12-03, tree {OLD}",
     "nobody as it is (lossless frames)"),
    ("sn", "stream", SN, "the same latents, NEW join, lossless frames",
     f"{STREAM}; blx04 job 720 (task 1316), 03:30 PST 12-05, tree {NEW}",
     "nobody as it is (lossless frames)"),
    ("so.sharp", "stream", f"{E}/so.sharp.mp4", "stream shape, OLD join, serving's x264 with the sharpen 0.5",
     f"{STREAM}; frames of job 553, export on blx04's CPU 12-05",
     "a stream user on a tree before the join fix (serving's 3159993419c8 .. d38be857ad21)"),
    ("sn.sharp", "stream", f"{E}/sn.sharp.mp4", "stream shape, NEW join, serving's x264 with the sharpen 0.5",
     f"{STREAM}; frames of job 720, export on blx04's CPU 12-05",
     "a stream user once serving runs a tree with the join fix (988af3f8762d or later)"),
    ("lx", "saved", LX, "LightX2V, 4 forwards, base H3, new join, lossless frames (the reference of the excess)",
     f"{START}; blx04 job 707 (task 1299), 02:28 PST 12-05, tree {NEW}",
     "nobody as it is (lossless frames)"),
    ("lx.sharp", "saved", f"{E}/lx.sharp.mp4", "LightX2V, the same frames, the same x264 with the sharpen 0.5",
     f"{START}; frames of job 707, export on blx04's CPU 12-05",
     "comparison only: the same export as the ErosMax one-pass clips"),
]


def load(path):
    if path.endswith(".yuv"):
        return np.memmap(path, np.uint8, "r").reshape(-1, FR)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, FR)


def crop(frame):
    """The sign-text window: Y as stored (float32) and its colour picture (uint8 RGB)."""
    y = frame[:H * W].reshape(H, W)[Y0:Y0 + Q, X0:X0 + Q].astype(np.float32)
    u = frame[H * W:H * W * 5 // 4].reshape(H // 2, W // 2)[Y0 // 2:(Y0 + Q) // 2, X0 // 2:(X0 + Q) // 2]
    v = frame[H * W * 5 // 4:].reshape(H // 2, W // 2)[Y0 // 2:(Y0 + Q) // 2, X0 // 2:(X0 + Q) // 2]
    u = u.astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    v = v.astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    c = (y - 16) * (255 / 219)
    rgb = np.stack([c + 1.596 * v, c - 0.392 * u - 0.813 * v, c + 2.017 * u], -1)
    return y, np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def clip_video(path, out):
    clip = load(path)
    enc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{Q * UP}x{2 * Q * UP}",
                            "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "10", "-pix_fmt", "yuv420p",
                            "-x264-params", "bframes=0:mbtree=0", "-threads", "4", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    before = None
    for t in range(len(clip)):
        y, rgb = crop(np.asarray(clip[t]))
        d = np.zeros_like(y) if before is None else np.abs(y - before) * 8
        before = y
        d = np.clip(d, 0, 255).astype(np.uint8)[..., None].repeat(3, -1)
        both = np.concatenate([rgb, d], 0).repeat(UP, 0).repeat(UP, 1)
        enc.stdin.write(both.tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit(f"ffmpeg failed on {out}")
    print(out, len(clip), "frames", flush=True)


def clips(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for name, _, path, *_ in CLIPS:
        out = os.path.join(out_dir, f"{name}.mp4")
        if not os.path.exists(out):
            clip_video(path, out + ".part.mp4")
            os.replace(out + ".part.mp4", out)


def page(out_dir):
    rows = {(stem, scale): json.load(open(os.path.join(T, f"rows-{stem}{'-y' if scale == 'y' else ''}.json")))
            for stem in ("saved", "stream", "sp") for scale in ("gray", "y")}
    cells = []
    for name, stem, path, title, render, who in CLIPS:
        g, y = rows[(stem, "gray")][name]["text"], rows[(stem, "y")][name]["text"]
        cells.append(
            f"<div class=c><video src='clips/{html.escape(name)}.mp4' loop muted playsinline controls></video>"
            f"<b>{html.escape(name)}: {html.escape(title)}</b><br>"
            f"flicker of the still sign text F {g['F']:.3f} (first.py's grey scale) / {y['F']:.3f} (stored Y); "
            f"at the join frames (17k, 17k+1, 17k+3) above the rest: {g['A']:.3f} / {y['A']:.3f}, of it the fade frame {g['A_fade']:+.3f} / {y['A_fade']:+.3f}<br>"
            f"<i>who gets it:</i> {html.escape(who)}<br><span class=s>{html.escape(render)}<br>{html.escape(path)}</span></div>")
    text = lambda f: html.escape(open(os.path.join(T, f)).read())
    doc = f"""<!doctype html><meta charset=utf-8><title>ErosMax sign-text wobble and the chunk joins (task 1320)</title>
<style>body{{font:14px sans-serif;margin:16px;background:#111;color:#ddd}} .g{{display:grid;grid-template-columns:repeat(auto-fill,300px);gap:14px}}
.c video{{width:288px;display:block}} .s{{color:#999;font-size:11px;word-break:break-all}} pre{{font-size:11px;overflow-x:auto;background:#000;padding:8px}}
button{{font-size:15px;margin:6px 6px 12px 0}}</style>
<h2>ErosMax sign-text wobble and the VAE chunk joins (FastH3 task 1320, order o497)</h2>
<p>Each video: the sign-text window (192 px at x 1150, y 300, shown x3, nearest) in colour; under it its difference video
(|frame - frame before| x 8 on the stored Y plane). Every video here is encoded the same way from the decoded frames of its clip
(x264 veryfast crf 10, bframes=0, mbtree=0, 24 frames a second). All clips: blx04, hedgehog ex4, seed 44, 243 frames; the render date and
tree are under each one. The chunk joins are at frames 17k (a new chunk starts), 17k+1 and 17k+3 (old join) or 17k+1 .. 17k+4 (new join).
Numbers: tt-project/t1320/wobble1320.py, the measure of /home/smarton/chat-run/first.py ("static"), frames 24 on.
The rule and its verdict lines were written before the frames were read: RULE-WOBBLE.txt in this folder.</p>
<p><b>Who looked:</b> an AI (the FastH3 worker of task 1320) read the numbers, the stills in stills/ and their difference stills.
The videos on this page were written and checked for length, not played. No person has looked at this page yet. A look moves no verdict line.</p>
<button onclick="document.querySelectorAll('video').forEach(v=>{{v.currentTime=0;v.play()}})">play all from the start</button>
<button onclick="document.querySelectorAll('video').forEach(v=>v.pause())">pause all</button>
<button onclick="document.querySelectorAll('video').forEach(v=>{{v.pause();v.currentTime=Math.max(0,v.currentTime-1/24)}})">one frame back</button>
<button onclick="document.querySelectorAll('video').forEach(v=>{{v.pause();v.currentTime+=1/24}})">one frame on</button>
<div class=g>{''.join(cells)}</div>
<h3>Answer</h3><pre>{text('ANSWER.txt') if os.path.exists(os.path.join(T, 'ANSWER.txt')) else ''}</pre>
<h3>Stills (stills/)</h3>
<p>sheet-stream-lossless.png: frames 118..125 of the stream pair, old join over new join. sheet-start-lossless.png: one pass 6, two passes, LightX2V.
sheet-served.png: the exports. sheet-start-pair-lossless.png and sheet-start-pair-served.png: one pass 6 from the same noise, old join over new join over
the host float join (lossless, then serving's x264 with the sharpen). stream-new-f024/f121/f242.png and start-e6-f024/f121/f242.png: whole frames with the two windows drawn.</p>
<img src='stills/sheet-stream-lossless.png' style='max-width:100%'><img src='stills/sheet-start-lossless.png' style='max-width:100%'>
<img src='stills/sheet-served.png' style='max-width:100%'>
<img src='stills/sheet-start-pair-lossless.png' style='max-width:100%'><img src='stills/sheet-start-pair-served.png' style='max-width:100%'>
<h3>Start-picture pair of blx04 job 737: old join, new join, float join, per arm and export, with the verdict lines and the excess over LightX2V in parts (verdict-sp.txt)</h3><pre>{text('verdict-sp.txt')}</pre>
<h3>Rows: start-picture clips of job 737 and their host joins, first.py's grey scale (rows-sp.txt)</h3><pre>{text('rows-sp.txt')}</pre>
<h3>Rows: the same, stored Y plane (rows-sp-y.txt)</h3><pre>{text('rows-sp-y.txt')}</pre>
<h3>Start-picture pair: which frames the fix changes (cmp-sp.txt) and the host joins against the device clips (join-sp.txt)</h3><pre>{text('cmp-sp.txt')}</pre><pre>{text('join-sp.txt')}</pre>
<h3>First pass, new join against old join, start-picture arms (psnr-sp.txt)</h3><pre>{text('psnr-sp.txt')}</pre>
<h3>Rows: saved start-picture clips, first.py's grey scale (rows-saved.txt)</h3><pre>{text('rows-saved.txt')}</pre>
<h3>Rows: saved start-picture clips, stored Y plane (rows-saved-y.txt)</h3><pre>{text('rows-saved-y.txt')}</pre>
<h3>Rows: stream pair old join against new join, first.py's grey scale (rows-stream.txt)</h3><pre>{text('rows-stream.txt')}</pre>
<h3>Rows: stream pair, stored Y plane (rows-stream-y.txt)</h3><pre>{text('rows-stream-y.txt')}</pre>
<h3>Rows: LightX2V 73 frames, old, new and float join (rows-l73.txt, rows-l73-y.txt)</h3><pre>{text('rows-l73.txt')}</pre><pre>{text('rows-l73-y.txt')}</pre>
<h3>Which frames the fix changes (cmp-stream.txt)</h3><pre>{text('cmp-stream.txt')}</pre>
<h3>Files read (sha256)</h3><pre>{text('clips.sha256')}{text('clips-stream.sha256')}{text('clips-sp.sha256')}</pre>
"""
    with open(os.path.join(out_dir, "index.html.part"), "w") as f:
        f.write(doc)
    os.replace(os.path.join(out_dir, "index.html.part"), os.path.join(out_dir, "index.html"))
    print(os.path.join(out_dir, "index.html"))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "clips":
        clips(os.path.join(sys.argv[2], "clips"))
    elif len(sys.argv) == 3 and sys.argv[1] == "html":
        page(sys.argv[2])
    else:
        sys.exit(__doc__)
