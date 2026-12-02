#!/usr/bin/env python3
"""cropc1125.py OUT_DIR X,Y:REGION[,...] CLIP [CLIP...]: the part (c) crops of RULE.txt, for a blind read (task #1125).
Per clip and region: the 96x96 region at X,Y of frames 118-125, 6x nearest, 4 across and 2 down, and below them the 7
differences |frame n+1 - frame n| of the luma, x8 (an aid, no verdict). The sheets are named REGION_<letter>.png with the
letters dealt at random; OUT_DIR/key.json says which clip a letter is and is opened only after the readings are written.
Run with python -I from another directory than the clips."""
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

S, Z, FIRST, N = 96, 6, 118, 8


def frames(clip, x, y):
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-i", clip, "-vf",
                          f"select='between(n,{FIRST},{FIRST + N - 1})',crop={S}:{S}:{x}:{y}", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
    a = np.frombuffer(raw, np.uint8).reshape(-1, S, S, 3)
    assert len(a) == N, (clip, len(a))
    return a


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    regions = [(int(r.split(":")[0].split("x")[0]), int(r.split(":")[0].split("x")[1]), r.split(":")[1]) for r in sys.argv[2].split(",")]
    clips = sys.argv[3:]
    key = {}
    for x, y, region in regions:
        letters = [chr(65 + i) for i in range(len(clips))]
        random.SystemRandom().shuffle(letters)
        for clip, letter in zip(clips, letters):
            a = frames(clip, x, y)
            sheet = Image.new("RGB", (4 * S * Z, 2 * S * Z + S * 3 + 20), "black")
            d = ImageDraw.Draw(sheet)
            for i in range(N):
                sheet.paste(Image.fromarray(a[i]).resize((S * Z, S * Z), Image.NEAREST), ((i % 4) * S * Z, (i // 4) * S * Z))
                d.text(((i % 4) * S * Z + 4, (i // 4) * S * Z + 2), f"{region} {letter} frame {FIRST + i}", fill=(255, 255, 0))
            luma = a.astype(np.float32) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
            for i in range(N - 1):
                t = np.clip(np.abs(luma[i + 1] - luma[i]) * 8, 0, 255).astype(np.uint8)
                sheet.paste(Image.fromarray(t).resize((S * 3, S * 3), Image.NEAREST), (i * (S * 3 + 8), 2 * S * Z + 20))
            d.text((4, 2 * S * Z + 4), "below: |frame n+1 - frame n| of the luma, x8 (an aid)", fill=(255, 255, 0))
            sheet.save(out / f"{region}_{letter}.png")
            key[f"{region}_{letter}"] = {"clip": Path(clip).name, "region": f"{x},{y},{S}", "frames": f"{FIRST}-{FIRST + N - 1}"}
    (out / "key.json").write_text(json.dumps(key, indent=1, sort_keys=True))
    print(f"{len(key)} sheets under {out}; key.json holds the names")


main()
