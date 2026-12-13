# diff1757.py: a second look at the bright end, apart from dark1757.py's fit. From a pair still (v1.3 left | v1.2
# right, full size) and the start picture: per arm the luma difference against the picture (x8 around grey) as a
# picture, and the mean of that difference over still pixels that are bright (picture luma 200 or more) and dark
# (60 or less). Still pixel: both arms within 24 levels of the picture after a 9x9 blur.
# Usage: diff1757.py <picture.png> <pair-still.png> <out.png>
import sys

import cv2
import numpy as np


def luma(bgr):
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    return 0.299 * r + 0.587 * g + 0.114 * b


def main():
    pic_path, pair_path, out_path = sys.argv[1:4]
    pair = cv2.imread(pair_path, cv2.IMREAD_COLOR)
    h, w2 = pair.shape[:2]
    w = w2 // 2
    pic = cv2.imread(pic_path, cv2.IMREAD_COLOR)
    if pic.shape[:2] != (h, w):
        pic = cv2.resize(pic, (w, h), interpolation=cv2.INTER_AREA)
    yp = luma(pic)
    arms = {"v1.3": pair[:, :w], "v1.2": pair[:, w:]}
    ys = {k: luma(v) for k, v in arms.items()}
    blur = lambda a: cv2.blur(a, (9, 9))
    still = np.ones((h, w), bool)
    for k in ys:
        still &= np.abs(blur(ys[k]) - blur(yp)) < 24
    bright = still & (yp >= 200)
    dark = still & (yp <= 60)
    mid = still & (yp > 60) & (yp < 200)
    print(f"{pair_path.split('/')[-1]}: still {still.mean()*100:.0f}% bright px {bright.sum()} dark px {dark.sum()}")
    for k in ys:
        d = ys[k] - yp
        print(f"  {k}: minus picture, still pixels: bright {d[bright].mean():+.2f}  mid {d[mid].mean():+.2f}  dark {d[dark].mean():+.2f}  all {d[still].mean():+.2f}")
    d = ys["v1.3"] - ys["v1.2"]
    print(f"  v1.3 minus v1.2, still pixels: bright {d[bright].mean():+.2f}  mid {d[mid].mean():+.2f}  dark {d[dark].mean():+.2f}")
    tiles = []
    for k in ("v1.3", "v1.2"):
        dv = np.clip((ys[k] - yp) * 8 + 128, 0, 255).astype(np.uint8)
        dv[~still] = 128
        t = cv2.cvtColor(dv, cv2.COLOR_GRAY2BGR)
        cv2.putText(t, f"{k} minus the start picture, x8 (still pixels)", (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        tiles.append(t)
    out = cv2.resize(np.hstack(tiles), (w, h // 2), interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_path, out)


main()
