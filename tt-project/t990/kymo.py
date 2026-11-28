"""t990: x-t slices (kymographs) of one image row band over a clip, for an eye check of background swim.
  kymo.py OUT.jpg Y X0 X1 label=clip.mp4 [label=clip.mp4 ...]     (full-resolution pixel coordinates)
Each clip gives one panel: the row band Y..Y+3 between X0 and X1, one line a frame, time downwards (3 px a frame).
A static background under a still camera draws straight vertical lines; under a smooth camera move straight slanted
lines; a background that swims draws wavy lines. Also writes OUT.first.jpg: each clip's first frame with the band marked.
A quick script (seconds, one thread)."""
import sys

import cv2
import numpy as np

cv2.setNumThreads(1)


def main():
    out, y, x0, x1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    panels, firsts = [], []
    for arg in sys.argv[5:]:
        label, path = arg.split("=", 1)
        cap, rows, first = cv2.VideoCapture(path), [], None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if first is None:
                first = frame.copy()
                cv2.rectangle(first, (x0, y - 2), (x1, y + 6), (0, 255, 255), 2)
                cv2.putText(first, label, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
            rows.append(frame[y : y + 4, x0:x1].mean(axis=0))
        panel = np.repeat(np.array(rows, dtype=np.uint8), 3, axis=0)
        cv2.putText(panel, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        panels.append(panel)
        firsts.append(cv2.resize(first, None, fx=0.5, fy=0.5))
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 6, cv2.BORDER_CONSTANT) for p in panels]
    cv2.imwrite(out, np.hstack(panels), [cv2.IMWRITE_JPEG_QUALITY, 88])
    cv2.imwrite(out.replace(".jpg", ".first.jpg"), np.hstack(firsts), [cv2.IMWRITE_JPEG_QUALITY, 80])


main()
