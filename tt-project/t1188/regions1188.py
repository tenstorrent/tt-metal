#!/usr/bin/env python3
"""Task 1188, reported and never deciding: where the twin (T) and the reference (R) differ.

Per-frame PSNR of the lossless Y planes, the same inside the rule's windows and inside and outside a box around the whole
hedgehog, the final video latent's PCC per latent frame, and a strip of the hedgehog over the 22 frames (R above T).
Reads only; writes REGIONS.txt and crops/hedgehog-all-frames.png in the output folder.
  python -I regions1188.py
"""
import math
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

D = Path("/home/smarton/fasth3/data/t1188")
OUT = Path("/home/smarton/fasth3/private/sulphur3/cpu-full")
REF = D / "ref/ex4-s44-f22"
NAME = "s3.d-ex4r-r-f49-t-s44"
W, H, FPS = 448, 256, 24
FF = "/usr/bin/ffmpeg"
TO_YUV = "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p"  # as post1188.py
WINDOWS = {"W1 store sign": (84, 16, 160, 72), "W2 hedgehog face": (56, 104, 104, 104), "W3 rabbit and price sign": (296, 36, 152, 120)}
HOG = (24, 88, 200, 168)  # the whole hedgehog with both arms (x, y, w, h), placed on the start picture


def psnr(a, b):
    mse = float(((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean())
    return 10 * math.log10(255.0 ** 2 / mse) if mse else float("inf")


def pcc(a, b):
    return float(np.corrcoef(a.ravel().astype(np.float64), b.ravel().astype(np.float64))[0, 1])


def box(a, win):
    x, y, w, h = win
    return a[..., y:y + h, x:x + w]


def main():
    n = len(list((REF / "frames").glob("*.png")))
    raw = subprocess.run([FF, "-v", "error", "-framerate", str(FPS), "-i", str(REF / "frames/%04d.png"), "-vf", TO_YUV, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         check=True, capture_output=True).stdout
    r = np.frombuffer(raw, np.uint8).reshape(n, H * 3 // 2, W)[:, :H]
    t = np.fromfile(D / "out/s3.d" / f"{NAME}.yuv", np.uint8).reshape(-1, H * 3 // 2, W)[:, :H]
    assert len(t) == n == 22, (len(t), n)
    mask = np.ones((H, W), bool)
    x, y, w, h = HOG
    mask[y:y + h, x:x + w] = False
    lines = ["Task 1188, reported and never deciding: where the device twin (T) and the ComfyUI reference (R) differ",
             "lossless Y planes, 448x256; PSNR in dB, T against R", "",
             f"frame  whole  " + "  ".join(f"{k:>24}" for k in WINDOWS) + f"  hedgehog box {HOG}  the frame without that box"]
    for f in range(n):
        row = [f"{psnr(t[f], r[f]):5.1f}"] + [f"{psnr(box(t[f], win), box(r[f], win)):24.1f}" for win in WINDOWS.values()]
        row += [f"{psnr(box(t[f], HOG), box(r[f], HOG)):30.1f}", f"{psnr(t[f][mask], r[f][mask]):26.1f}"]
        lines.append(f"f{f:<5} " + "  ".join(row))
    lines += ["", f"all 22 frames: whole {psnr(t, r):.1f} dB (PCC {pcc(t, r):.4f}); inside the hedgehog box {psnr(box(t, HOG), box(r, HOG)):.1f} dB "
              f"(PCC {pcc(box(t, HOG), box(r, HOG)):.4f}); the frame without it {psnr(t[:, mask], r[:, mask]):.1f} dB (PCC {pcc(t[:, mask], r[:, mask]):.4f}); "
              f"the box is {100 * w * h / (W * H):.0f}% of the frame"]
    lt = np.load(D / "out/s3.d" / f"{NAME}.lat.npy", allow_pickle=False).astype(np.float64)[-784:]  # the rows before them are the condition rows
    lr = np.load(REF / "latent-video.npy", allow_pickle=False).astype(np.float64)  # (1, 24, 7, 16, 28)
    lr = lr.reshape(24, 7, 8, 2, 14, 2).transpose(1, 2, 4, 0, 3, 5).reshape(784, 96)  # packed as (frame, row, column) x (channel, 2, 2)
    assert lt.shape == lr.shape == (784, 96), (lt.shape, lr.shape)
    assert abs(pcc(lt, lr) - 0.99664) < 2e-4, pcc(lt, lr)  # the packing matches post1188.py's (TABLE.txt, M1)
    lt, lr = lt.reshape(7, 8, 14, 96), lr.reshape(7, 8, 14, 96)
    lines += ["", "final video latent (7 latent frames of 8 x 14 positions, 96 channels), PCC of T against R per latent frame: "
              + ", ".join(f"{pcc(lt[i], lr[i]):.5f}" for i in range(7))]
    hog = (slice(None), slice(y // 32, (y + h + 31) // 32), slice(x // 32, (x + w + 31) // 32))
    lmask = np.ones((8, 14), bool)
    lmask[hog[1], hog[2]] = False
    lines.append(f"  latent frames 1-6: positions under the hedgehog box PCC {pcc(lt[1:][hog], lr[1:][hog]):.5f}, the other positions PCC {pcc(lt[1:][:, lmask], lr[1:][:, lmask]):.5f}")
    (OUT / "REGIONS.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # strip: the hedgehog box of every third frame, R above T, 2x nearest
    frames_r = [np.asarray(Image.open(REF / f"frames/{f:04d}.png").convert("RGB")) for f in range(n)]
    raw_t = subprocess.run([FF, "-v", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-i", str(D / "out/s3.d" / f"{NAME}.yuv"),
                            "-vf", "scale=in_color_matrix=bt601:in_range=tv:flags=accurate_rnd+full_chroma_int", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                           check=True, capture_output=True).stdout
    frames_t = np.frombuffer(raw_t, np.uint8).reshape(n, H, W, 3)
    pick = list(range(0, n, 3)) + ([n - 1] if (n - 1) % 3 else [])
    s = 2
    sheet = Image.new("RGB", (len(pick) * (w * s + 4), 2 * (h * s + 16)), (16, 16, 16))
    draw = ImageDraw.Draw(sheet)
    for i, f in enumerate(pick):
        for j, (tag, src) in enumerate((("R", frames_r), ("T", frames_t))):
            im = Image.fromarray(np.ascontiguousarray(box(np.moveaxis(src[f], -1, 0), HOG).transpose(1, 2, 0))).resize((w * s, h * s), Image.NEAREST)
            sheet.paste(im, (i * (w * s + 4), j * (h * s + 16) + 14))
            draw.text((i * (w * s + 4) + 2, j * (h * s + 16) + 1), f"{tag} frame {f}", fill=(230, 230, 230))
    sheet.save(OUT / "crops/hedgehog-all-frames.png")
    print("strip:", OUT / "crops/hedgehog-all-frames.png", "frames", pick)


main()
