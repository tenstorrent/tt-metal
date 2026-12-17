"""Task 2075: the authors' fp32 VAE decode of saved latents (awin2075.py's regions.npz) beside the device decode of the
same latents (raw yuv420p frames), per region: PSNR per frame (seam frames against the others), the 3-frame second
difference at seam frames and elsewhere for both decodes, and at each seam the old chunk's tail[0] (shown at 17k) and
the new chunk's own first frame head[0] (never shown) against the mean of the two neighbouring frames.
Use: cmp2075.py <regions.npz> <device.yuv> [--size 1344x768]"""
import argparse
import json
import numpy as np

M = 24
ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("yuv")
ap.add_argument("--size", default="1344x768")
a = ap.parse_args()
w, h = map(int, a.size.split("x"))
fs = w * h * 3 // 2
mm = np.memmap(a.yuv, dtype=np.uint8, mode="r")
z = np.load(a.npz)


def to_y(rgb):  # (3, ...) float, before the clamp -> 8-bit BT.601 limited-range luma, as the device export
    r, g, b = np.clip(rgb, 0, 1)
    return np.round(16 + 219 * (0.299 * r + 0.587 * g + 0.114 * b))


def d2(y):  # (F, h, w) -> mean abs second difference at t = 1..F-2
    return np.abs(y[:-2] - 2 * y[1:-1] + y[2:]).mean(axis=(1, 2))


def rows(tag, y):
    d = d2(y)
    t = np.arange(1, 1 + d.size)
    s, o = d[t % 17 == 0], d[t % 17 != 0]
    return {
        "decode": tag,
        "d2_at_17k": [round(float(v), 3) for v in s],
        "d2_17k": round(float(s.mean()), 3),
        "d2_other": round(float(o.mean()), 3),
        "seam_ratio": round(float(s.mean() / o.mean()), 2),
    }


for name in ("rail", "reel"):
    x0, x1, y0, y1 = (int(v) for v in z[f"box_{name}"])
    au = to_y(z[f"out_{name}"])  # (F, hb, wb)
    F = au.shape[0]
    dv = np.stack([np.asarray(mm[t * fs : t * fs + w * h]).reshape(h, w)[y0:y1, x0:x1] for t in range(F)]).astype(
        np.float64
    )
    mse = ((au - dv) ** 2).mean(axis=(1, 2))
    psnr = 10 * np.log10(255.0**2 / np.maximum(mse, 1e-9))
    seam = np.array([t % 17 == 0 and t > 0 for t in range(F)])
    I = (slice(None), slice(M, -M), slice(M, -M))  # the region itself, without the margin
    out = {
        "region": name,
        "frames": F,
        "psnr_db_seam_frames": [round(float(v), 2) for v in psnr[seam]],
        "psnr_db_other_median_min": [round(float(np.median(psnr[~seam])), 2), round(float(psnr[~seam].min()), 2)],
        "mean_abs_diff_seam_other": [
            round(float(np.abs(au - dv)[seam].mean()), 3),
            round(float(np.abs(au - dv)[~seam].mean()), 3),
        ],
        "authors": rows("authors fp32 cpu", au[I]),
        "device": rows("device", dv[I]),
    }
    head, tail = to_y(z[f"head_{name}"].transpose(1, 0, 2, 3, 4)), to_y(
        z[f"tail_{name}"].transpose(1, 0, 2, 3, 4)
    )  # (chunks, n, hb, wb)
    seams = []
    for k in range(1, head.shape[0]):
        t = 17 * k
        if t + 1 >= F:
            break
        nb = 0.5 * (au[t - 1] + au[t + 1])[I[1:]]
        t0, h0 = tail[k - 1, 0][I[1:]], head[k, 0][I[1:]]
        seams.append(
            {
                "frame": t,
                "tail0_vs_neighbours": round(float(np.abs(t0 - nb).mean()), 3),
                "head0_vs_neighbours": round(float(np.abs(h0 - nb).mean()), 3),
                "tail0_vs_head0": round(float(np.abs(t0 - h0).mean()), 3),
                "prev_vs_next": round(float(np.abs(au[t - 1] - au[t + 1])[I[1:]].mean()), 3),
                "device_17k_vs_neighbours": round(
                    float(np.abs(dv[t] - 0.5 * (dv[t - 1] + dv[t + 1]))[I[1:]].mean()), 3
                ),
                "device_17k_vs_authors_tail0": round(float(np.abs(dv[t][I[1:]] - t0).mean()), 3),
            }
        )
    out["seams_authors"] = seams
    print(json.dumps(out))
