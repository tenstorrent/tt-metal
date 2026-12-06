"""strip1400.py <out.jpg> <clip.mp4> <first frame> <count> [step] [width]   (task 1400): a look aid.
Consecutive frames of one clip in a grid of 3 columns, each labelled with its frame number and its mean luma."""
import sys

import cv2
import numpy as np

out, clip, f0, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
step = int(sys.argv[5]) if len(sys.argv) > 5 else 1
w = int(sys.argv[6]) if len(sys.argv) > 6 else 448
cap = cv2.VideoCapture(clip)
tiles, k = [], 0
want = set(range(f0, f0 + n * step, step))
while True:
    ok, img = cap.read()
    if not ok:
        break
    if k in want:
        h = int(round(img.shape[0] * w / img.shape[1]))
        t = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        y = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()
        cv2.putText(t, f"f{k} Y{y:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(t, f"f{k} Y{y:.1f}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        tiles.append(t)
    k += 1
cap.release()
while len(tiles) % 3:
    tiles.append(np.zeros_like(tiles[0]))
rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
print(out, len(tiles))
