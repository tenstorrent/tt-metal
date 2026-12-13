#!/usr/bin/env python3
"""Where in the picture an arm's luma differs from stock's: mean Y on a 3x3 grid at the rule's frames (0, 8, 24, 120).

where1736.py <arm letter-name, e.g. S-sol-all-6> [<kind: text|first-last>]  reads the look folder's clips (the mp4s as
rendered) and writes rows/WHERE-<arm letter>-vs-A[-<kind>].txt there. Arm minus stock: below 0 = the arm is darker.
"""
import pathlib
import subprocess
import sys

import numpy as np

L = pathlib.Path("/home/smarton/fasth3/private/flash-sol")
W, H, FRAMES = 1344, 768, (0, 8, 24, 120)
ROWS, COLS = ("top", "middle", "bottom"), ("left", "centre", "right")


def gray(clip, n):
    cmd = ["ffmpeg", "-v", "error", "-i", str(clip), "-vf", f"select=eq(n\\,{n}),format=gray", "-frames:v", "1", "-f", "rawvideo", "-"]
    b = subprocess.run(cmd, check=True, capture_output=True).stdout
    return np.frombuffer(b, np.uint8).reshape(H, W).astype(np.float64)


def cells(y):
    return np.array([[y[r * H // 3 : (r + 1) * H // 3, c * W // 3 : (c + 1) * W // 3].mean() for c in range(3)] for r in range(3)])


def main():
    arm = sys.argv[1]
    kind = sys.argv[2] if len(sys.argv) > 2 else "text"
    out = [
        f"Mean luma, arm {arm} minus stock (A), {kind} clips as rendered, 3x3 grid of the 1344x768 frame (grey levels;",
        "below 0 = the arm is darker there). 'whole' is the whole picture, PCC the correlation of the two grey frames (near 1 =",
        "the same picture, near 0 = another picture); the darkest cell is named last.",
        "",
        f"{'seed':4} {'frame':5} {'whole':>7} {'PCC':>6} | " + " ".join(f"{r[:3] + '-' + c[:3]:>8}" for r in ROWS for c in COLS) + " | darkest cell",
    ]
    for clip_a in sorted((L / "clips").glob(f"A-stock-{kind}-s*.mp4")):
        s = clip_a.stem.rsplit("-s", 1)[1]
        clip_b = L / "clips" / f"{arm}-{kind}-s{s}.mp4"
        if not clip_b.exists():
            continue
        for n in FRAMES:
            ya, yb = gray(clip_a, n), gray(clip_b, n)
            d = cells(yb) - cells(ya)
            r, c = np.unravel_index(d.argmin(), d.shape)
            out.append(
                f"{s:4} {n:<5} {yb.mean() - ya.mean():>+7.1f} {np.corrcoef(ya.ravel(), yb.ravel())[0, 1]:>6.3f} | " + " ".join(f"{v:>+8.1f}" for v in d.ravel())
                + f" | {ROWS[r]} {COLS[c]} {d[r, c]:+.1f} (stock {cells(ya)[r, c]:.0f}, arm {cells(yb)[r, c]:.0f})"
            )
    dst = L / "rows" / f"WHERE-{arm.split('-')[0]}-vs-A{'' if kind == 'text' else '-' + kind}.txt"
    dst.write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
