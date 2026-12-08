#!/usr/bin/env python3
"""rows1469.py (task 1469): the side rows of the shift 12 reference beside the shift 6 reference and the device twin.

  rows1469.py OUT.txt OUT.json NAME=CLIP.mp4 [NAME=CLIP.mp4 ...]

Per clip (the raw x264 export post1469.sh makes of each, one encode for every clip): the first frames against the
start picture (perframe.py: fine detail and luma offset at frames 0, 8, 24 and 120, whole frame and fur window;
bands.py: hair scale, edge scale and coarse), and the flicker of the fur, sign-text and leaves windows after frame 24
(frame difference minus its own mean, read as measure1459.py reads it, so the rows compare with task 1459's).
A fur-window detail number rewards grain: the rows name BOX and MARGIN.
Run with python -I through harness/bin/fasth3-cpu; it writes only the two files it is given.
"""
import json
import os
import re
import subprocess
import sys

import numpy as np

PIC = os.environ.get("T1469_PIC") or "/home/smarton/fasth3/data/t1205/frames/ex4-first.png"
TOOLS = {"perframe": "/home/smarton/chat-run/perframe.py", "bands": "/home/smarton/chat-run/bands.py"}
WIN = {"fur": (100, 330, 320, 240), "sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192)}
LFR = (0, 8, 24, 120)
MARGIN = 16
W, H = 1344, 768


def grey(mp4):
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0"]
    raw = subprocess.run(cmd + ["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def flicker(g, win):
    x0, y0, w, h = win
    c = g[24:, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
    d = c[1:] - c[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return float(np.abs(d).mean())


def tool(name, clip, box=None):
    env = dict(os.environ, MARGIN=str(MARGIN))
    env.pop("BOX", None)
    if box:
        env["BOX"] = ",".join(map(str, box))
    p = subprocess.run([sys.executable, "-I", TOOLS[name], PIC, str(clip)], capture_output=True, text=True, env=env)
    if p.returncode:
        print(f"{name} rc {p.returncode}: {p.stderr[-300:]}", file=sys.stderr)
    return p.stdout


def num(s):
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_perframe(out):
    cur = {}
    for ln in out.splitlines():
        g = re.match(r"(\S+\.mp4) frames (\d+) still (\S+)% flicker (\S+)", ln)
        if g:
            cur.update(frames=int(g.group(2)), still=num(g.group(3)), flicker=num(g.group(4)))
            continue
        g = re.match(r"\s*(frame|detail|luma)\s*:\s*(.*)", ln)
        if g:
            cur[g.group(1)] = [num(v) for v in g.group(2).split()]
    idx = {int(f): i for i, f in enumerate(cur.pop("frame", []))}
    for k in ("detail", "luma"):
        row = cur.get(k, [])
        cur[k] = {str(f): row[idx[f]] for f in LFR if f in idx and idx[f] < len(row)}
    return cur


def parse_bands(out):
    cur = {}
    for ln in out.splitlines():
        g = re.match(r"(finest|mid|coarse)\s+(.*)", ln.strip())
        if g:
            cur[g.group(1)] = {a: num(b) for a, b in re.findall(r"f(\d+)\s+(\S+)", g.group(2))}
    return cur


def cells(d, fmt):
    return "  ".join(fmt % d.get(str(f), float("nan")) for f in LFR)


def main():
    out_txt, out_json = sys.argv[1], sys.argv[2]
    clips = [a.split("=", 1) for a in sys.argv[3:]]
    if not clips or any(len(c) != 2 for c in clips):
        sys.exit(__doc__)
    rec = {"start_picture": PIC, "margin": MARGIN, "windows": WIN, "frames": LFR, "clips": {}}
    for name, mp4 in clips:
        r = {"clip": mp4}
        r["whole"] = parse_perframe(tool("perframe", mp4))
        r["fur"] = parse_perframe(tool("perframe", mp4, WIN["fur"]))
        r["bands"] = parse_bands(tool("bands", mp4))
        g = grey(mp4)
        r["read_frames"] = int(g.shape[0])
        r["window_flicker"] = {k: flicker(g, w) for k, w in WIN.items()}
        del g
        rec["clips"][name] = r
        print(f"{name}: done ({r['read_frames']} frames)", flush=True)
    box = ",".join(map(str, WIN["fur"]))
    fr = "  ".join("f%-4d" % f for f in LFR)
    L = [
        "SIDE ROWS (task 1469): each clip's raw x264 export (veryfast crf 17 mbtree=0) against the start picture",
        f"start picture {PIC}; MARGIN={MARGIN}; fur window BOX={box} (its detail rewards grain); frames {', '.join(map(str, LFR))}",
        "",
        f"fine detail, share of the start picture's (1.00 = as sharp)      {fr}",
    ]
    for name, r in rec["clips"].items():
        L.append(f"  {name:<10} whole frame  {cells(r['whole'].get('detail', {}), '%5.2f')}")
        L.append(f"  {name:<10} fur window   {cells(r['fur'].get('detail', {}), '%5.2f')}")
    L += ["", f"luma offset on still pixels, grey levels (0 = the picture's)      {fr}"]
    for name, r in rec["clips"].items():
        L.append(f"  {name:<10} whole frame  {cells(r['whole'].get('luma', {}), '%+5.1f')}")
        L.append(f"  {name:<10} fur window   {cells(r['fur'].get('luma', {}), '%+5.1f')}")
    L += ["", f"detail by band, share of the start picture's (whole frame)      {fr}"]
    for name, r in rec["clips"].items():
        for band, label in (("finest", "hair scale"), ("mid", "edge scale"), ("coarse", "coarse    ")):
            L.append(f"  {name:<10} {label}   {cells(r['bands'].get(band, {}), '%5.2f')}")
    L += ["", "flicker after frame 24, grey levels a frame (frame difference minus its mean; windows x,y,w,h: "
          + "; ".join(f"{k} {','.join(map(str, w))}" for k, w in WIN.items()) + ")"]
    for name, r in rec["clips"].items():
        wf = r["window_flicker"]
        L.append(f"  {name:<10} sign text {wf['sign']:.2f}   leaves {wf['leaves']:.2f}   fur {wf['fur']:.2f}"
                 f"   still pixels of the whole frame {r['whole'].get('flicker', float('nan')):.2f}"
                 f" ({r['whole'].get('still', float('nan')):.0f} % of the frame still)")
    with open(out_json + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(out_json + ".tmp", out_json)
    with open(out_txt + ".tmp", "w") as f:
        f.write("\n".join(L) + "\n")
    os.replace(out_txt + ".tmp", out_txt)


if __name__ == "__main__":
    main()
