"""Task 1422: look sheets for the adapters lead (12-02 start-picture clips, seed 44, each task's own mp4).

  adlook1422.py OUTDIR START.png NAME=CLIP.mp4 [NAME=CLIP.mp4 ...]
Writes ad-crops-signleaves.jpg (2x crops of the sign and leaves windows at frames 8 / 24 / 120, the start picture
on top), ad-crops-fur.jpg (2x fur window, same frames), ad-diff.jpg (per clip: frame minus the one before, x8, in
the sign and leaves windows at frames 8 / 24 / 120, then the mean of that difference over frames 1-242, x40).
Prints, per clip and window, the mean frame difference in grey levels (the figure the sheet is set beside).
"""
import sys

import cv2
import numpy as np

WIN = {"sign": (1150, 300, 192, 192), "leaves": (0, 270, 192, 192), "fur": (100, 330, 320, 240)}
FR = (8, 24, 120)


def read(path):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def crop(img, w, z=2, interp=cv2.INTER_LANCZOS4):
    x, y, ww, hh = WIN[w]
    return cv2.resize(img[y:y + hh, x:x + ww], (ww * z, hh * z), interpolation=interp)


def tag(img, text):
    img = img.copy()
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    out, pic = sys.argv[1], cv2.imread(sys.argv[2])
    clips = [a.split("=", 1) for a in sys.argv[3:]]
    sl = [np.hstack([tag(crop(pic, w), f"start picture {w}") for w in ("sign", "leaves") for _ in FR])]
    fur = [np.hstack([tag(crop(pic, "fur"), "start picture fur") for _ in FR])]
    diff = []
    for name, path in clips:
        f = read(path)
        sl.append(np.hstack([tag(crop(f[n], w), f"{name} {w} f{n}") for w in ("sign", "leaves") for n in FR]))
        fur.append(np.hstack([tag(crop(f[n], "fur"), f"{name} fur f{n}") for n in FR]))
        d = [cv2.absdiff(f[i], f[i - 1]).astype(np.float32) for i in range(1, len(f))]   # d[i-1] = frame i minus i-1
        mean = np.mean(d, axis=0)
        cells = []
        for w in ("sign", "leaves"):
            for n in FR:
                cells.append(tag(crop(np.clip(d[n - 1] * 8, 0, 255).astype(np.uint8), w, interp=cv2.INTER_NEAREST),
                                 f"{name} {w} diff f{n} x8"))
            cells.append(tag(crop(np.clip(mean * 40, 0, 255).astype(np.uint8), w, interp=cv2.INTER_NEAREST),
                             f"{name} {w} mean diff x40"))
        diff.append(np.hstack(cells))
        g = mean.mean(axis=2)
        row = []
        for w, (x, y, ww, hh) in WIN.items():
            per = [float(k.mean(axis=2)[y:y + hh, x:x + ww].mean()) for k in (d[n - 1] for n in FR)]
            row.append("%s mean %.2f (f8 %.2f f24 %.2f f120 %.2f)" % (w, g[y:y + hh, x:x + ww].mean(), *per))
        print("%s frames %d: frame difference in grey levels: %s" % (name, len(f), "; ".join(row)), flush=True)
    for fn, rows in (("ad-crops-signleaves.jpg", sl), ("ad-crops-fur.jpg", fur), ("ad-diff.jpg", diff)):
        cv2.imwrite(f"{out}/{fn}", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])


if __name__ == "__main__":
    main()
