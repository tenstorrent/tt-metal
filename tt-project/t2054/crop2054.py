#!/usr/bin/env python3
"""Task 2054: 2x crops of same-noise pairs (pairs2054.py's file): two windows of the left clip (subject: the most detail at frame 8;
bg: still background: with CROP_BG_ROWS=<bgstab.jsonl> the centre of the background-stability tool's own box of that pair (t990/bgstab.py, row key crop), else the least change from frame 8 to 24 among the textured windows), shown at 2x (nearest, the clip's own pixels), left | right, with the start picture's window first at frames 8
and 24.

python3 crop2054.py PAIRS.tsv OUT_DIR "LEFT LABEL" "RIGHT LABEL" [frame ...]   (default frames 8 24 120)
Writes OUT_DIR/<tag>-crop2x-f<frame>-<subject|bg>.png and prints one line a file. Run through fasth3-cpu."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H, STRIDE = 336, 192, 48


def frame(clip, n, tmp):
    p = Path(tmp) / "f.png"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf", "select=eq(n\\,%d)" % n, "-frames:v", "1", str(p)],
        check=True,
    )
    return Image.open(p).convert("RGB").copy()


def windows(im, im2):
    """Two windows (x, y) that do not overlap: 'subject' = the most Laplacian energy; 'bg' = still background, the
    least mean |im2 - im| (frames 8 and 24 of the left clip) among the windows with at least the median energy."""
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    lap = np.pad(lap, 1)
    mov = np.abs(np.asarray(im2.convert("L"), dtype=np.float32) - g)
    c = np.pad(lap.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    m = np.pad(mov.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    box = lambda t, x, y: float(t[y + H, x + W] - t[y, x + W] - t[y + H, x] + t[y, x])
    cand = [
        (box(c, x, y), box(m, x, y), x, y)
        for y in range(0, g.shape[0] - H + 1, STRIDE)
        for x in range(0, g.shape[1] - W + 1, STRIDE)
    ]
    sx, sy = max(cand)[2:]
    med = float(np.median([e for e, *_ in cand]))
    still = [(mv, x, y) for e, mv, x, y in cand if e >= med and (abs(x - sx) >= W or abs(y - sy) >= H)]
    bx, by = min(still)[1:]
    return [("subject", sx, sy), ("bg", bx, by)]


def panel(im, box, text, font):
    p = im.crop(box).resize((2 * W, 2 * H), Image.NEAREST)
    d = ImageDraw.Draw(p)
    d.rectangle((0, 0, 14 + int(d.textlength(text, font=font)), 26), fill=(0, 0, 0))
    d.text((6, 3), text, fill=(255, 255, 255), font=font)
    return np.asarray(p)


def bg_boxes(path):
    """label -> (x, y) of the W x H window at the centre of bgstab.py's static-background box."""
    out = {}
    if path and Path(path).exists():
        for l in open(path):
            r = json.loads(l)
            if r.get("crop"):
                x, y, cw, ch = r["crop"]
                out[r["label"]] = (max(0, x + (cw - W) // 2), max(0, y + (ch - H) // 2))
    return out


def main():
    pairs, out, ll, rl = sys.argv[1:5]
    known = bg_boxes(os.environ.get("CROP_BG_ROWS"))
    frames = [int(f) for f in sys.argv[5:]] or [8, 24, 120]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype(FONT, 18) if Path(FONT).exists() else ImageFont.load_default()
    with tempfile.TemporaryDirectory(dir=str(out)) as tmp:
        for line in open(pairs):
            f = line.rstrip("\n").split("\t")
            if len(f) < 3 or f[0].startswith("#"):
                continue
            left, right, tag = f[:3]
            pic = Image.open(f[5]).convert("RGB") if len(f) > 5 and f[5] != "-" else None
            first = frame(left, 8, tmp)
            wins = windows(first, frame(left, 24, tmp))  # the same two windows at every frame
            if tag in known:
                wins[1] = ("bg", min(known[tag][0], first.size[0] - W), min(known[tag][1], first.size[1] - H))
            for n in frames:
                a, b = frame(left, n, tmp), frame(right, n, tmp)
                if pic is not None and pic.size != a.size:
                    pic = pic.resize(a.size, Image.LANCZOS)
                for k, x, y in wins:
                    box = (x, y, x + W, y + H)
                    ps = [panel(pic, box, "start picture", font)] if pic is not None and n <= 24 else []
                    ps += [panel(a, box, "%s  frame %d" % (ll, n), font), panel(b, box, "%s  frame %d" % (rl, n), font)]
                    nm = "%s-crop2x-f%d-%s.png" % (tag, n, k)
                    Image.fromarray(np.concatenate(ps, axis=1)).save(out / nm)
                    print("crop", nm, "window", x, y, W, H)


if __name__ == "__main__":
    main()
