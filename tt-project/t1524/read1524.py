"""read1524.py ARM_DIR FIRST_PICTURE: one arm of task 1524 read on CPU.
 (a) target latent frame 0 (rows.pt) against the first picture's clean encoded rows (anchors.pt)
 (b) the device decode's raw frames 0, 8, 24, 120 and last (frames.yuv): Y against the TV-range copy of the picture,
     0.859 * P + 16 (BT.601 luma of the cover-cropped picture, as fit1524.py), mean over the frame less a 16 px border,
     in stored levels and divided by 0.859 (full-range levels)
 (c) the same for the decode with latent frame 0 swapped for the clean rows (swap0.yuv), if present
Only frame 0 is the picture itself; the later frames move, so their numbers are the clip's drift, not a decode offset."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

GAIN, OFF, BORDER = 219 / 255, 16.0, 16


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def luma(a):
    a = np.asarray(a, dtype=np.float32)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def latents(d):
    import torch

    if not (d / "rows.pt").exists() or not (d / "anchors.pt").exists():
        print("(a) no rows.pt or anchors.pt")
        return
    r, a = torch.load(d / "rows.pt", map_location="cpu"), torch.load(d / "anchors.pt", map_location="cpu")
    rows, cond = r["rows"].float(), int(r["num_condition_video_rows"])
    per = (int(r["latent_height"]) // 2) * (int(r["latent_width"]) // 2)
    first = next((b["rows"].float() for b in a["blocks"] if b["name"] == "first"), None)
    if first is None or tuple(first.shape) != (per, rows.shape[1]):
        print(f"(a) layouts do not line up: first {None if first is None else tuple(first.shape)}, {per} rows a latent frame, width {rows.shape[1]}")
        return

    def line(what, x):
        diff = x - first
        cos = float((x * first).sum() / (x.norm() * first.norm() + 1e-12))
        print(f"(a) {what}: mean difference {float(diff.mean()):+.5f}, rms difference {float(diff.pow(2).mean().sqrt()):.5f}, cosine {cos:.5f}")

    print(f"(a) clean rows of the first picture ({a.get('state')}): mean {float(first.mean()):+.5f}, std {float(first.std()):.5f}, {per} rows x {rows.shape[1]}")
    line("target latent frame 0 less the clean rows", rows[cond:cond + per])
    if rows.shape[0] >= cond + 2 * per:
        line("target latent frame 1 less the clean rows (for scale)", rows[cond + per:cond + 2 * per])
    at = 0
    for b in a["blocks"]:
        if b["name"] == "first" and sum(x["rows"].shape[0] for x in a["blocks"]) == cond:
            line("the first picture's condition rows as handed to the decode, less the clean rows", rows[at:at + per])
        at += b["rows"].shape[0]


def frames(tag, path, shape, want, pictures):
    count, tall, width = shape
    height = tall * 2 // 3
    clip = np.memmap(path, dtype=np.uint8, mode="r", shape=tuple(shape))
    inner = (slice(BORDER, height - BORDER), slice(BORDER, width - BORDER))
    for name, ref in pictures(width, height):
        for i in [i for i in want if i < count]:
            y = clip[i, :height].astype(np.float32)
            diff = float((y - ref)[inner].mean())
            print(f"{tag} frame {i:3d} against {name}: Y mean {float(y[inner].mean()):7.2f}, picture {float(ref[inner].mean()):7.2f}, "
                  f"difference {diff:+6.2f} stored levels = {diff / GAIN:+6.2f} full-range levels")


def main():
    d, picture = Path(sys.argv[1]), Image.open(sys.argv[2]).convert("RGB")
    arm = json.loads((d / "arm.json").read_text()) if (d / "arm.json").exists() else {}
    print(f"arm {arm.get('arm', d.name)}: {arm.get('model')}, layout {arm.get('layout')}, {arm.get('forwards')} forwards, "
          f"frames callback {(arm.get('decode') or {}).get('frames_callback')}, notes {arm.get('notes')}")
    latents(d)

    def pictures(width, height):
        out = [("the cover-cropped picture", GAIN * luma(cover(picture, width, height)) + OFF)]
        prepared = d / "anchor-first.png"
        if prepared.exists():
            p = Image.open(prepared).convert("RGB")
            if p.size == (width, height):
                out.append(("the picture as the pipeline prepared it", GAIN * luma(p) + OFF))
        return out

    shape = (arm.get("frames") or {}).get("shape")
    if shape and (d / "frames.yuv").exists():
        frames("(b) device decode", d / "frames.yuv", shape, sorted({0, 8, 24, 120, shape[0] - 1}), pictures)
    else:
        print("(b) no frames.yuv")
    swap = arm.get("swap") or {}
    if swap.get("done") and (d / "swap0.yuv").exists():
        frames("(c) latent-0 swap decode", d / "swap0.yuv", swap["shape"], [0, 8, 24], pictures)
    else:
        print(f"(c) no swap decode: {swap.get('why', 'not recorded')}")


if __name__ == "__main__":
    main()
