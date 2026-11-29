"""t1022: full-width strips of chosen frames of one clip, stacked, to look at one band of the picture over time.
  python -I strips1022.py <clip.mp4> <out.jpg> <label> <top fraction> <bottom fraction> <frame,frame,...> [<x0 fraction> <x1 fraction>]"""
import sys
import cv2, numpy as np

clip, out, label, y0, y1, fr = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), [int(x) for x in sys.argv[6].split(",")]
x0, x1 = (float(sys.argv[7]), float(sys.argv[8])) if len(sys.argv) > 8 else (0.0, 1.0)
cap, rows, i = cv2.VideoCapture(clip), [], 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i in fr:
        h, w = f.shape[:2]
        s = f[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)].copy()
        cv2.putText(s, f"{label} f{i}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
        rows.append(s)
    i += 1
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
