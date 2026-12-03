"""Task 1275: pick the two static windows of RULE.txt rule 3 on the our-shift clip (blx04 job 477, task 1227 arm fp-d),
before arm S exists. Reads the lossless yuv420p frames one at a time (memmap), writes windows.json beside this script.

Pick: 96x96 windows on a 48-pixel grid. Texture of a window = its luma's spatial standard deviation, mean over frames
0, 40, 79, 120, 157. Among the windows whose texture is at or above the median (a flat window says nothing about
flicker), the two with the lowest mean absolute luma change between neighbouring frames, centres at least 300 pixels
apart. Usage: python -I windows1275.py <clip.yuv> <out.json>
"""
import hashlib
import json
import sys

import numpy as np

W, H, N, CELL, WIN, APART = 1344, 768, 158, 48, 96, 300
FIVE = (0, 40, 79, 120, 157)


def main():
    src, out = sys.argv[1:3]
    clip = np.memmap(src, dtype=np.uint8, mode="r", shape=(N, H * 3 // 2, W))
    gy, gx = H // CELL, W // CELL
    change = np.zeros((gy, gx), np.float64)  # sum over frame pairs of each cell's mean absolute luma change
    prev = None
    for i in range(N):
        y = np.asarray(clip[i, :H], dtype=np.float32)
        if prev is not None:
            change += np.abs(y - prev).reshape(gy, CELL, gx, CELL).mean(axis=(1, 3))
        prev = y
    change /= N - 1
    rows = []
    for r in range(gy - 1):
        for c in range(gx - 1):
            y0, x0 = r * CELL, c * CELL
            tex = float(np.mean([np.asarray(clip[f, y0:y0 + WIN, x0:x0 + WIN], dtype=np.float32).std() for f in FIVE]))
            rows.append({"x": x0, "y": y0, "w": WIN, "h": WIN, "change": float(change[r:r + 2, c:c + 2].mean()), "texture": tex})
    median = float(np.median([w["texture"] for w in rows]))
    textured = sorted((w for w in rows if w["texture"] >= median), key=lambda w: w["change"])
    first = textured[0]
    second = next(w for w in textured[1:] if np.hypot(w["x"] - first["x"], w["y"] - first["y"]) >= APART)
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    rec = {"clip": src, "clip_sha256": h.hexdigest(), "frames": "lossless yuv420p luma", "windows_tried": len(rows),
           "texture_median": round(median, 2), "clip_change_whole_frame": round(float(change.mean()), 4),
           "windows": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in w.items()} for w in (first, second)]}
    with open(out, "w") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec))


main()
