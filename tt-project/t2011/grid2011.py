"""grid2011.py <seed> <frame>: the DENSE clip's frame with a 100 px grid (working picture for drawing the boxes).

Reads only arm D, so it may run before the masks of a seed are frozen.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import analyze2011 as a  # noqa: E402


def main():
    seed, frame = int(sys.argv[1]), int(sys.argv[2])
    a.guard("D", seed)
    im = Image.fromarray(a.rgb(np.asarray(a.clip("D", seed)[frame])))
    dr = ImageDraw.Draw(im)
    w, h = im.size
    for x in range(0, w, 100):
        dr.line([(x, 0), (x, h)], fill=(255, 255, 0), width=1)
        dr.text((x + 3, 2), str(x), fill=(255, 255, 0), font=a.font(16))
    for y in range(0, h, 100):
        dr.line([(0, y), (w, y)], fill=(255, 255, 0), width=1)
        dr.text((3, y + 2), str(y), fill=(255, 255, 0), font=a.font(16))
    p = a.PRIV / f"grid-D-s{seed}-f{frame}.png"
    im.save(p)
    print(p)


if __name__ == "__main__":
    main()
