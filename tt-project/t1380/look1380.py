"""look1380.py <out.jpg> <frames, comma list> <cell width> <label>=<clip.mp4> [<label>=<clip.mp4> ...]   (task #1380)

A look sheet: one column per clip (left to right as given), one row per frame, each cell labelled with the clip's
label and the frame number. A frame past the clip's end is the last frame (labelled with its real number).
Run with python -I through fasth3-cpu.
"""
import sys

import cv2
import numpy as np


def grab(mp4, frames):
    cap, got, n, last = cv2.VideoCapture(mp4), {}, 0, None
    while True:
        ok, img = cap.read()
        if not ok:
            break
        last = (n, img)
        if n in frames:
            got[n] = (n, img)
        n += 1
    cap.release()
    return [got.get(f, last) for f in frames]


def main():
    out, frames, cw = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3])
    cols = []
    for a in sys.argv[4:]:
        label, mp4 = a.split("=", 1)
        cells = []
        for n, img in grab(mp4, frames):
            h = round(img.shape[0] * cw / img.shape[1])
            im = cv2.resize(img, (cw, h), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (cw, 22), (0, 0, 0), -1)
            cv2.putText(im, f"{label} f{n}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(im)
        cols.append(np.vstack(cells))
    cv2.imwrite(out, np.hstack(cols), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(out, np.hstack(cols).shape[:2])


main()
