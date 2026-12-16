#!/usr/bin/env python3
"""Task 1994: 2x crops of same-noise pairs (pairs1994.py's file): the two most detailed windows of the left clip's
frame, shown at 2x (nearest, the clip's own pixels), left | right, with the start picture's window first at frames 8
and 24.

python3 crop1994.py PAIRS.tsv OUT_DIR "LEFT LABEL" "RIGHT LABEL" [frame ...]   (default frames 8 24 120)
Writes OUT_DIR/<tag>-crop2x-f<frame>-<a|b>.png and prints one line a file. Run through fasth3-cpu."""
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
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf", "select=eq(n\\,%d)" % n, "-frames:v", "1",
                    str(p)], check=True)
    return Image.open(p).convert("RGB").copy()


def windows(im):
    """The two windows (x, y) with the most Laplacian energy that do not overlap."""
    g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = np.abs(4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:])
    lap = np.pad(lap, 1)
    c = np.pad(lap.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    cand = []
    for y in range(0, g.shape[0] - H + 1, STRIDE):
        for x in range(0, g.shape[1] - W + 1, STRIDE):
            cand.append((c[y + H, x + W] - c[y, x + W] - c[y + H, x] + c[y, x], x, y))
    cand.sort(reverse=True)
    best = [cand[0][1:]]
    for _, x, y in cand[1:]:
        if abs(x - best[0][0]) >= W or abs(y - best[0][1]) >= H:
            best.append((x, y))
            break
    return best


def panel(im, box, text, font):
    p = im.crop(box).resize((2 * W, 2 * H), Image.NEAREST)
    d = ImageDraw.Draw(p)
    d.rectangle((0, 0, 14 + int(d.textlength(text, font=font)), 26), fill=(0, 0, 0))
    d.text((6, 3), text, fill=(255, 255, 255), font=font)
    return np.asarray(p)


def main():
    pairs, out, ll, rl = sys.argv[1:5]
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
            for n in frames:
                a, b = frame(left, n, tmp), frame(right, n, tmp)
                if pic is not None and pic.size != a.size:
                    pic = pic.resize(a.size, Image.LANCZOS)
                for k, (x, y) in zip("ab", windows(a)):
                    box = (x, y, x + W, y + H)
                    ps = [panel(pic, box, "start picture", font)] if pic is not None and n <= 24 else []
                    ps += [panel(a, box, "%s  frame %d" % (ll, n), font), panel(b, box, "%s  frame %d" % (rl, n), font)]
                    nm = "%s-crop2x-f%d-%s.png" % (tag, n, k)
                    Image.fromarray(np.concatenate(ps, axis=1)).save(out / nm)
                    print("crop", nm, "window", x, y, W, H)


if __name__ == "__main__":
    main()
