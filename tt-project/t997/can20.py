"""t997: second blind look of the 20-seed extension, the drink can's region only (NOTES.md, "Instrument miss").

blind20.py's detail windows are picked by the fine-detail measure and missed the can on mystic-i2v-10s-8 seed 4243.
Here: the four seeds of the can request (ex2) of the two image cells, one full-size 672x576 window, the same for both
arms, at 62%, 75%, 87% and 97% of the clip, A beside B in an order drawn per pair; 2 pictures a pair (2 frames each)
in <sheet>/can/, the key in <data>/m025/post/can-key.json, apart from the pictures.
can20.py overview  writes <data>/m025/post/can-overview[-t].jpg first: both arms at quarter size with the window
drawn, to check the can is inside it (WIN moves a pair's window, the same for both arms).
can20.py [overview] t  does the text cell's four pairs instead (mystic-t2v-10s-8; no shared first image, so WIN holds
a window per pair); the key file is added to, not rewritten.
Run: tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t997/can20.py [overview] [t]
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells20 as X  # noqa: E402
import closer025  # noqa: E402
from blind20 import label  # noqa: E402

TEXT = sys.argv[-1] == "t"
CELLS = ("mystic-t2v-10s-8",) if TEXT else ("mystic-i2v-10s-8", "mystic-i2v-6s-8")
SEEDS = tuple(s for s in X.C.SEEDS if X.EX.get(s) == "ex2")
FRACS, CW, CH = (0.62, 0.75, 0.87, 0.97), 672, 576
# pair name -> (x0, y0) where the default window misses the can: on these two the can's top is at the default window's
# upper edge in both arms (can-overview-t.jpg)
WIN = {"mystic-t2v-10s-8_s4243": (672, 96), "mystic-t2v-10s-8_s4261": (672, 96)}


def pairs():
    for c in X.C.cells():
        if c["id"] in CELLS:
            for s in SEEDS:
                name = f"{c['id']}_s{s}"
                yield name, c, {a: Path(c["stems"][a](s) + ".mp4") for a in X.C.ARMS}, WIN.get(name, (672, 192))


def overview():
    rows = [(name, c, clips[a], win) for name, c, clips, win in pairs() for a in X.C.ARMS]
    sheet = Image.new("RGB", (336 * len(FRACS), 192 * len(rows)))
    for r, (name, c, clip, (x0, y0)) in enumerate(rows):
        picks = [int(c["frames"] * f) for f in FRACS]
        for k, frame in enumerate(closer025.frames(clip, picks)):
            sheet.paste(Image.fromarray(frame).resize((336, 192), Image.LANCZOS), (k * 336, r * 192))
            ImageDraw.Draw(sheet).rectangle((k * 336 + x0 // 4, r * 192 + y0 // 4, k * 336 + (x0 + CW) // 4 - 1, r * 192 + (y0 + CH) // 4 - 1), outline=(255, 255, 0))
        ImageDraw.Draw(sheet).text((4, r * 192 + 2), name, fill=(255, 255, 0), stroke_width=2, stroke_fill=(0, 0, 0))
    path = X.C.POST / f"can-overview{'-t' if TEXT else ''}.jpg"
    sheet.save(path, quality=90)
    print(path)


def main():
    out, keyfile = X.C.SHEET / "can", X.C.POST / "can-key.json"
    out.mkdir(parents=True, exist_ok=True)
    key = json.loads(keyfile.read_text()) if keyfile.exists() else {}
    for name, c, clips, (x0, y0) in pairs():
        order = list(X.C.ARMS)
        random.Random(f"t997 can {name}").shuffle(order)
        picks = [int(c["frames"] * f) for f in FRACS]
        got = {a: closer025.frames(clips[a], picks) for a in order}
        for part in (0, 1):
            sheet = Image.new("RGB", (CW * 2, CH * 2))
            for col, a in enumerate(order):
                for row in (0, 1):
                    k = part * 2 + row
                    sheet.paste(Image.fromarray(got[a][k][y0:y0 + CH, x0:x0 + CW]), (col * CW, row * CH))
                    label(sheet, col * CW, row * CH, f"{'AB'[col]}, frame {picks[k]}")
            sheet.save(out / f"{name}_can{part + 1}.jpg", quality=92)
        key[name] = {"A": order[0], "B": order[1], "window": [x0, y0], "frames": picks}
    keyfile.write_text(json.dumps(key, indent=1))
    print(f"can20: {len(key)} pair(s); pictures in {out}; key {keyfile}")


if __name__ == "__main__":
    overview() if sys.argv[1:2] == ["overview"] else main()
