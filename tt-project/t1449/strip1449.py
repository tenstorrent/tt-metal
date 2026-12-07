"""Frames side by side with 3x crops: python -I strip1449.py OUT.jpg PICTURE X,Y,W,H CLIP...
Row per clip: the picture and frames 0 2 4 8 24 whole at 1/5 size, then the crop X,Y,W,H at 3x for the picture and the
same frames. .mp4 through PyAV, .yuv (TV-range yuv420p, shape in the .json beside) converted with BT.601."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

FR = [0, 2, 4, 8, 24]


def frames_mp4(path, want):
    import av

    out = {}
    with av.open(path) as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                out[i] = f.to_ndarray(format="rgb24")
            if i >= max(want):
                break
    return out


def frames_yuv(path, want):
    shape = json.load(open(path[:-4] + ".json"))["raw"]["shape"]
    m = np.memmap(path, dtype=np.uint8, mode="r", shape=tuple(shape))
    h, w = shape[1] * 2 // 3, shape[2]
    out = {}
    for i in want:
        y = m[i, :h].astype(np.float32)
        u = m[i, h : h + h // 4].reshape(h // 2, w // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
        v = m[i, h + h // 4 :].reshape(h // 2, w // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
        yy = (y - 16) * 255 / 219
        r = yy + 1.402 * v * 255 / 224
        b = yy + 1.772 * u * 255 / 224
        g = (yy - 0.299 * r - 0.114 * b) / 0.587
        out[i] = np.clip(np.stack([r, g, b], -1) + 0.5, 0, 255).astype(np.uint8)
    return out


def main():
    out, picture, box = sys.argv[1], sys.argv[2], [int(v) for v in sys.argv[3].split(",")]
    clips = sys.argv[4:]
    x, y, w, h = box
    rows = []
    for clip in clips:
        fr = (frames_yuv if clip.endswith(".yuv") else frames_mp4)(clip, FR)
        H, W = fr[0].shape[:2]
        pic = np.asarray(Image.open(picture).convert("RGB").resize((W, H), Image.LANCZOS))
        small = [Image.fromarray(a).resize((W // 5, H // 5), Image.LANCZOS) for a in [pic] + [fr[i] for i in FR]]
        crops = [
            Image.fromarray(a[y : y + h, x : x + w]).resize((w * 3, h * 3), Image.NEAREST)
            for a in [pic] + [fr[i] for i in FR]
        ]
        width = max(sum(s.width for s in small), sum(c.width for c in crops))
        row = Image.new("RGB", (width, small[0].height + crops[0].height + 18), "black")
        d = ImageDraw.Draw(row)
        d.text(
            (4, 2),
            os.path.basename(clip)
            + "  frames "
            + " ".join(map(str, FR))
            + " | below: crop of the picture, then the same frames, 3x",
            fill="white",
        )
        px = 0
        for s in small:
            row.paste(s, (px, 18))
            px += s.width
        px = 0
        for c in crops:
            row.paste(c, (px, 18 + small[0].height))
            px += c.width
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "black")
    py = 0
    for r in rows:
        sheet.paste(r, (0, py))
        py += r.height
    sheet.save(out, quality=92)
    print(out, sheet.size)


main()
