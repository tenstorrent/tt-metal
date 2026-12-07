"""view1429.py OUT.jpg F0 F1 WINDOW LABEL=CLIP...: per clip one row: the mean |frame-to-frame luma step| over frames F0..F1 of the whole
frame (x12, half size) and the WINDOW (x,y,w,h) at frames F0, mid, mid+1 pixel-tripled. To see where a flicker number comes from."""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

W, H = 1344, 768


def frames(clip, f0, f1):
    raw = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            clip,
            "-vf",
            f"select=between(n\\,{f0}\\,{f1})",
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def main(out, f0, f1, win, items):
    f0, f1 = int(f0), int(f1)
    x, y, w, h = [int(v) for v in win.split(",")]
    rows = []
    for it in items:
        lab, clip = it.split("=", 1)
        fr = frames(clip, f0, f1)
        lum = fr.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        step = np.abs(np.diff(lum, axis=0)).mean(0)
        m = (
            Image.fromarray(np.clip(step * 12, 0, 255).astype(np.uint8))
            .resize((W // 2, H // 2), Image.BILINEAR)
            .convert("RGB")
        )
        mid = len(fr) // 2
        crops = [
            Image.fromarray(fr[k][y : y + h, x : x + w]).resize((w * 3, h * 3), Image.NEAREST)
            for k in (0, mid, mid + 1)
        ]
        hh = max(m.height, h * 3)
        row = Image.new("RGB", (m.width + 3 * (w * 3 + 4), hh + 16), "black")
        row.paste(m, (0, 16))
        for i, c in enumerate(crops):
            row.paste(c, (m.width + 4 + i * (w * 3 + 4), 16))
        ImageDraw.Draw(row).text(
            (4, 2),
            f"{lab}: mean |step| x12 frames {f0}-{f1} (window mean {step[y:y + h, x:x + w].mean():.2f}, frame mean {step.mean():.2f}); window {win} at frames {f0}, {f0 + mid}, {f0 + mid + 1} x3",
            fill="white",
        )
        rows.append(row)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "black")
    yy = 0
    for r in rows:
        sheet.paste(r, (0, yy))
        yy += r.height
    sheet.save(out, quality=92)
    print(out, sheet.size)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
