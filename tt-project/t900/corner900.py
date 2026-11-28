#!/usr/bin/env python3
"""t900: the last frame's bottom-right corner of every arm, at 2x, per cell and seed.

With H3_SOL_POOLED=0 the last logical_n % 64 tokens (11 at the 10 s shape) are keys for no query (review note on
759e19bea8f): this is where it would show. png/<cell>_s<seed>_corner.jpg: one column an arm, dense on the left.

  corner900.py    (run through fasth3-cpu; skips images that are newer than their clips)
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cells900 as C  # noqa: E402
import frames900 as F  # noqa: E402

CW, CH = 448, 256


def last(mp4):
    out = subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-threads", "2", "-sseof", "-0.5", "-i", mp4, "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
        capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.uint8).reshape(-1, F.H, F.W, 3)[-1]


if __name__ == "__main__":
    for c in C.cells():
        for s in C.seeds():
            have = [a for a in C.ARMS if C.ready(c["stems"][a](s))]
            out = F.PNG / f"{c['id']}_s{s}_corner.jpg"
            if len(have) < 2 or (out.exists() and all(out.stat().st_mtime > Path(c["stems"][a](s) + ".mp4").stat().st_mtime for a in have)):
                continue
            sheet = Image.new("RGB", (2 * CW * len(have), 2 * CH))
            for i, a in enumerate(have):
                sheet.paste(Image.fromarray(last(c["stems"][a](s) + ".mp4")[-CH:, -CW:]).resize((2 * CW, 2 * CH), Image.NEAREST), (i * 2 * CW, 0))
                F.text(sheet, (i * 2 * CW + 8, 6), f"{a}, last frame, bottom-right {CW}x{CH} at 2x", F.FONT)
            sheet.save(out, quality=92)
            print("[corner900]", out.name, " ".join(have))
