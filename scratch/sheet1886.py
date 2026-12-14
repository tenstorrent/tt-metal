"""Contact sheets for task 1886's look at frames: before / after / |diff| x4 at frames 0, 8, 24, 120, the worst-PSNR
frame and the last one, with the start and last pictures beside them. CPU only (numpy, PIL), on yyz2-d30u08.
usage: sheet1886.py <before cell dir> <after cell dir> <out dir> <first picture> <last picture> <seed>..."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768
FR = W * H * 3 // 2


def frames(p):
    m = np.memmap(p, np.uint8, "r")
    return m[: len(m) // FR * FR].reshape(-1, FR)


def rgb(f):
    y = f[: W * H].reshape(H, W).astype(np.float32)
    u = f[W * H : W * H * 5 // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    v = f[W * H * 5 // 4 :].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1).astype(np.float32) - 128
    y = (y - 16) * 1.164
    out = np.stack([y + 1.793 * v, y - 0.213 * u - 0.533 * v, y + 2.112 * u], -1)  # BT.709 limited range
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def main():
    before, after, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    pics = [Image.open(p).convert("RGB").resize((W // 4, H // 4)) for p in sys.argv[4:6]]
    out.mkdir(parents=True, exist_ok=True)
    for seed in sys.argv[6:]:
        b, a = frames(before / f"s{seed}/frames.yuv"), frames(after / f"s{seed}/frames.yuv")
        n = min(len(b), len(a))
        mse = [float(np.mean((b[i, : W * H].astype(np.float32) - a[i, : W * H]) ** 2)) for i in range(n)]
        worst = int(np.argmax(mse))
        idx = [0, 8, 24, 120, worst, n - 1]
        sheet = Image.new("RGB", (W // 4 * (len(idx) + 1), H // 4 * 3), "black")
        sheet.paste(pics[0], (0, 0))
        sheet.paste(pics[1], (0, H // 4))
        d = ImageDraw.Draw(sheet)
        for c, i in enumerate(idx, 1):
            rb, ra = rgb(b[i]), rgb(a[i])
            df = np.abs(np.asarray(rb, np.int16) - np.asarray(ra, np.int16)).clip(0, 63) * 4
            for r, im in enumerate((rb, ra, Image.fromarray(df.astype(np.uint8)))):
                sheet.paste(im.resize((W // 4, H // 4)), (c * W // 4, r * H // 4))
            d.text((c * W // 4 + 4, 4), f"f{i}", fill="yellow")
        d.text(
            (4, H // 4 * 2 + 4), f"s{seed}: rows before / after / |diff| x4; left: start, last picture", fill="yellow"
        )
        sheet.save(out / f"sheet-s{seed}.png")
        pair = Image.new("RGB", (W, H // 2 * 2), "black")
        for r, i in enumerate((worst, n - 1)):
            pair.paste(rgb(b[i]).resize((W // 2, H // 2)), (0, r * H // 2))
            pair.paste(rgb(a[i]).resize((W // 2, H // 2)), (W // 2, r * H // 2))
        pair.save(out / f"pair-s{seed}.jpg", quality=88)
        print(f"s{seed} frames {n} worst f{worst} psnr-y {10 * np.log10(255**2 / max(mse[worst], 1e-9)):.2f}")


main()
