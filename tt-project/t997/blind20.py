"""t997: blind side-by-side sheets of the 20-seed extension (cells20.py): which arm is softer or has a flawed object?

For every pair (cell, seed) whose two clips are there, two pictures in <sheet>/blind/ (sheet: cells20's folder), the
arms as A and B in an order drawn per pair; the key (which of A and B is dense) goes to <data>/m025/post/blind-key.json,
apart from the pictures, so a look can be done without knowing the arm.
  <cell>_s<seed>_frames.jpg  the whole frame at half size at 50%, 75% and 97% of the clip (rows), A beside B
  <cell>_s<seed>_detail.jpg  two 672x384 windows at full size, each at 80% and 97% of the clip, A beside B: the window
                             where the default has the least fine detail against dense over the last 40% of the clip,
                             and the one where it has the most (soft025.py's measure), so neither arm is shown only
                             at its worst
A rerun keeps the pictures it has. Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t997/blind20.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells20 as X  # noqa: E402
import closer025  # noqa: E402
import soft025  # noqa: E402

W, H, CW, CH = closer025.W, closer025.H, closer025.CW, closer025.CH
FONT = ImageFont.load_default(size=22)


def windows(dense, arm):
    """(x0, y0) of the 672x384 windows around the grid window with the lowest and the highest default/dense detail ratio (late part)."""
    d, a = soft025.grad(dense), soft025.grad(arm)
    n = min(len(d), len(a))
    d, a = d[int(n * 0.6):n].mean(axis=0), a[int(n * 0.6):n].mean(axis=0)
    keep = d >= 0.25 * d.mean()
    r = a / np.maximum(d, 1e-6)
    out = []
    for j in (int(np.argmin(np.where(keep, r, np.inf))), int(np.argmax(np.where(keep, r, -np.inf)))):
        cx, cy = (j % soft025.GX + 0.5) * W / soft025.GX, (j // soft025.GX + 0.5) * H / soft025.GY
        out.append((int(min(max(cx - CW / 2, 0), W - CW)), int(min(max(cy - CH / 2, 0), H - CH))))
    return out


def label(sheet, x, y, text):
    ImageDraw.Draw(sheet).text((x + 6, y + 4), text, font=FONT, fill=(255, 255, 0), stroke_width=3, stroke_fill=(0, 0, 0))


def main():
    out, keyfile = X.C.SHEET / "blind", X.C.POST / "blind-key.json"
    out.mkdir(parents=True, exist_ok=True)
    keyfile.parent.mkdir(parents=True, exist_ok=True)
    key = json.loads(keyfile.read_text()) if keyfile.exists() else {}
    made = 0
    for c in X.C.cells():
        for s in c["seeds"]:
            name = f"{c['id']}_s{s}"
            clips = {a: Path(c["stems"][a](s) + ".mp4") for a in X.C.ARMS}
            if not all(p.exists() for p in clips.values()) or (name in key and (out / f"{name}_detail.jpg").exists()):
                continue
            order = list(X.C.ARMS)
            random.Random(f"t997 blind {name}").shuffle(order)
            n = c["frames"]
            whole, late = [int(n * f) for f in (0.5, 0.75, 0.97)], [int(n * f) for f in (0.8, 0.97)]
            got = {a: closer025.frames(clips[a], sorted(set(whole + late))) for a in order}
            at = {f: i for i, f in enumerate(sorted(set(whole + late)))}
            sheet = Image.new("RGB", (CW * 2, CH * len(whole)))
            for col, a in enumerate(order):
                for row, f in enumerate(whole):
                    sheet.paste(Image.fromarray(got[a][at[f]]).resize((CW, CH), Image.LANCZOS), (col * CW, row * CH))
                    label(sheet, col * CW, row * CH, f"{'AB'[col]}, frame {f}")
            sheet.save(out / f"{name}_frames.jpg", quality=92)
            wins = windows(clips["dense"], clips["default"])
            sheet = Image.new("RGB", (CW * 2, CH * len(wins) * len(late)))
            for col, a in enumerate(order):
                for w, (x0, y0) in enumerate(wins):
                    for k, f in enumerate(late):
                        y = (w * len(late) + k) * CH
                        sheet.paste(Image.fromarray(got[a][at[f]][y0:y0 + CH, x0:x0 + CW]), (col * CW, y))
                        label(sheet, col * CW, y, f"{'AB'[col]}, window {w + 1}, frame {f}")
            sheet.save(out / f"{name}_detail.jpg", quality=92)
            key[name] = {"A": order[0], "B": order[1], "windows": wins}
            keyfile.write_text(json.dumps(key, indent=1))
            made += 1
    print(f"blind20: {made} pair(s) made, {len(key)} in {keyfile}; pictures in {out}")


if __name__ == "__main__":
    main()
