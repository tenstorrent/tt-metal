"""Authors' fp32 VAE on CPU against our device decode of the same latents (task 2075), from the luma file that the
CPU host reduced regions.npz to (y_out_<name>: (F, hb, wb) uint8, the same to_y as cmp2075.py; box_<name>).
Per region: luma PSNR of device against authors at the frames 17k and elsewhere, and the second-difference rows of
both on the region itself.  Use: cmpy2075.py <regions-y.npz> <device.yuv>"""
import sys

import numpy as np

w, h = 1344, 768
fs = w * h * 3 // 2
R = {"rail": (1190, 1326, 219, 261), "reel": (620, 681, 428, 462)}
z = np.load(sys.argv[1])
mm = np.memmap(sys.argv[2], dtype=np.uint8, mode="r")


def rows(y):
    d = np.abs(y[:-2] - 2 * y[1:-1] + y[2:]).mean(axis=(1, 2))
    t = np.arange(1, 1 + d.size)
    s, o = d[t % 17 == 0], d[t % 17 != 0]
    return (
        f"d2 at 17k {s.mean():.3f} / elsewhere {o.mean():.3f} (ratio {s.mean() / o.mean():.2f}); at 17k: "
        + " ".join(f"{v:.2f}" for v in s)
    )


for name, (rx0, rx1, ry0, ry1) in R.items():
    x0, x1, y0, y1 = (int(v) for v in z[f"box_{name}"])
    au = z[f"y_out_{name}"].astype(np.float64)
    F = au.shape[0]
    dv = np.stack([np.asarray(mm[t * fs : t * fs + w * h]).reshape(h, w)[y0:y1, x0:x1] for t in range(F)]).astype(
        np.float64
    )
    psnr = 10 * np.log10(255.0**2 / np.maximum(((au - dv) ** 2).mean(axis=(1, 2)), 1e-9))
    seam = np.array([t % 17 == 0 and t > 0 for t in range(F)])
    I = (slice(None), slice(ry0 - y0, ry1 - y0), slice(rx0 - x0, rx1 - x0))
    print(
        f"{name}: {F} frames, box {x0}-{x1} x {y0}-{y1}; luma PSNR device to authors: frames 17k "
        + " ".join(f"{v:.2f}" for v in psnr[seam])
        + f" dB; other frames median {np.median(psnr[~seam]):.2f}, min {psnr[~seam].min():.2f} dB; "
        f"mean abs diff at 17k {np.abs(au - dv)[seam].mean():.3f}, elsewhere {np.abs(au - dv)[~seam].mean():.3f}"
    )
    print(f"   authors fp32 cpu: {rows(au[I])}")
    print(f"   device as run:    {rows(dv[I])}")
