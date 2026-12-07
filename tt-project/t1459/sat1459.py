#!/usr/bin/env python3
"""sat1459.py: task #1459, the saturation rows of message id 3815 (ErosMax adds saturation over the first frames).
Per ErosMax clip under clips/: the mean HSV saturation, (max - min) / max over R, G, B, over the frame minus a 16 px
border, at frames 0, 2, 4, 8, 24, 48, as ratio to the clip's own frame 0 and to the start picture. Writes
rows-sat-ErosMax.txt and .json beside the other rows. The start picture is the PNG, the frames come through the
export (x264, yuv420): that conversion sits in every arm's "to the picture" ratio alike. CPU only (fasth3-cpu)."""
import json
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

X = Path("/home/smarton/fasth3/private/head-dip/t1459")
PICS = "/home/smarton/fasth3/data/t1431/frames/%s-first.png"
NAME = re.compile(r"^(v1t[bcdsp]?)-(ex[24])s-10-f8-(2p|lc|2m|2k|2f|2d|2s|2t|2j|2u|2v)-s(\d+)$")
ARM = {"2p": "S", "lc": "P", "2m": "A", "2k": "B1", "2f": "B2", "2d": "B3", "2s": "B4", "2t": "B5", "2j": "B6", "2u": "B7", "2v": "B8"}
SCENE = {"ex4": "hedgehog", "ex2": "pan"}
FR = (0, 2, 4, 8, 24, 48)
W, H, B = 1344, 768, 16


def sat(rgb):
    a = rgb[..., B:-B, B:-B, :].astype(np.float32)
    mx, mn = a.max(-1), a.min(-1)
    return float(((mx - mn) / np.maximum(mx, 1.0)).mean())


def frames(mp4):
    sel = "+".join(f"eq(n\\,{n})" for n in FR)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(mp4), "-map", "0:v:0", "-vf", f"select='{sel}'"]
    raw = subprocess.run(cmd + ["-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"], capture_output=True, check=True)
    return np.frombuffer(raw.stdout, np.uint8).reshape(-1, H, W, 3)


def main():
    pic = {k: sat(np.asarray(Image.open(PICS % k).convert("RGB"))) for k in SCENE}
    rows = []
    for mp4 in sorted((X / "clips").glob("*.mp4")):
        m = NAME.match(mp4.stem)
        if not m:
            continue
        label, scene, arm, seed = m.groups()
        s = [sat(f) for f in frames(mp4)]
        if len(s) != len(FR):
            print(f"sat1459: {mp4.name} gave {len(s)} of {len(FR)} frames: left out")
            continue
        rows.append({"clip": mp4.stem, "label": label, "scene": SCENE[scene], "arm": ARM[arm], "seed": int(seed), "sat": s,
                     "to_f0": [v / s[0] for v in s], "to_picture": [v / pic[scene] for v in s], "picture_sat": pic[scene]})
    out = ["Mean HSV saturation over the frame minus a 16 px border (message id 3815); frames " + ", ".join(map(str, FR)),
           "arm (job label)   ratio to the clip's frame 0: f2 f4 f8 f24 f48 | ratio to the start picture: f0 f2 f4 f8 f24 f48"]
    for scene in SCENE.values():
        for seed in sorted({r["seed"] for r in rows if r["scene"] == scene}, reverse=True):
            out.append(f"\n{scene}, seed {seed}")
            for r in sorted((r for r in rows if r["scene"] == scene and r["seed"] == seed), key=lambda r: (r["arm"], r["label"])):
                a = " ".join(f"{v:.3f}" for v in r["to_f0"][1:])
                b = " ".join(f"{v:.3f}" for v in r["to_picture"])
                out.append(f"  {r['arm']:<3}({r['label']:<4})  {a} | {b}")
    (X / "rows-sat-ErosMax.txt").write_text("\n".join(out) + "\n")
    (X / "rows-sat-ErosMax.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(f"sat1459: {len(rows)} clips -> {X / 'rows-sat-ErosMax.txt'}")


if __name__ == "__main__":
    main()
