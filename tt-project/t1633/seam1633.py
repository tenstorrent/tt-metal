"""t1633 arm O: where the overlap-32 decode differs from the overlap-64 decode of the same latent.

Usage: python -I seam1633.py <base.yuv> <arm.yuv> [<out.json>]   (lossless yuv420p planar, 1344x768)
Prints the luma PSNR, the largest and mean absolute luma difference, and the mean absolute difference per column and
per row over all frames: a tile seam shows as a narrow peak of columns (or rows) over the median. The peaks are listed
with their position, so they can be set beside the tile borders (6 tile columns at overlap 32, 5 at 64 on 1344 px).
"""
import json
import sys

import numpy as np

W, H = 1344, 768
FRAME = W * H * 3 // 2


def main(a, b, out=None):
    A, B = np.memmap(a, np.uint8, "r"), np.memmap(b, np.uint8, "r")
    n = min(len(A), len(B)) // FRAME
    col, row, sq, mx, per_frame = np.zeros(W), np.zeros(H), 0.0, 0, []
    for i in range(n):
        ya = A[i * FRAME : i * FRAME + W * H].reshape(H, W).astype(np.int16)
        yb = B[i * FRAME : i * FRAME + W * H].reshape(H, W).astype(np.int16)
        d = np.abs(ya - yb)
        col += d.mean(0)
        row += d.mean(1)
        sq += float((d.astype(np.float64) ** 2).mean())
        mx = max(mx, int(d.max()))
        per_frame.append(float(d.mean()))
    col, row, mse = col / n, row / n, sq / n
    psnr = float("inf") if mse == 0 else 10 * np.log10(255.0**2 / mse)

    def peaks(v, name):
        med = float(np.median(v))
        top = np.argsort(v)[::-1]
        picked = []
        for j in top:
            if all(abs(int(j) - p) > 16 for p in picked):
                picked.append(int(j))
            if len(picked) == 8:
                break
        return {
            "median": round(med, 4),
            "max": round(float(v.max()), 4),
            "max_over_median": round(float(v.max()) / med, 2) if med else None,
            "peaks": [(p, round(float(v[p]), 4)) for p in picked],
            "profile32": [round(float(x), 3) for x in v[: len(v) // 32 * 32].reshape(-1, 32).mean(1)],
        }

    res = {
        "frames": n,
        "luma_psnr_db": round(float(psnr), 2),
        "mean_abs": round(float(np.mean(per_frame)), 4),
        "max_abs": mx,
        "mean_abs_frame_max": round(max(per_frame), 4),
        "columns": peaks(col, "col"),
        "rows": peaks(row, "row"),
    }
    print(
        f"SEAM frames {n} luma PSNR {res['luma_psnr_db']} dB mean |d| {res['mean_abs']} largest |d| {mx} (grey levels)"
    )
    for k in ("columns", "rows"):
        p = res[k]
        print(
            f"SEAM {k}: median {p['median']} max {p['max']} (x{p['max_over_median']} of median); peaks (pos, mean |d|): {p['peaks']}"
        )
        print(f"SEAM {k} mean |d| per 32 px band: {p['profile32']}")
    if out:
        json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
