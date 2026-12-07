"""t1427 scratch: L s43 (motion) frames around f24, left part of the frame, beside D s43: is the see-through mannequin a
garbled detail of the arm or a glass reflection that D also has? usage: ghost.py"""
import cv2
import numpy as np

cv2.setNumThreads(2)
RES = "/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07"
OUT = "/home/smarton/fasth3/data/t1427/tmp/look"
for arm, tok in (("L", "f4-lr"), ("D", "f4-eu"), ("T", "f3r1-2e")):
    cap = cv2.VideoCapture(f"{RES}/clips/mo-mot-10-{tok}-s43-raw.mp4")
    want = (16, 20, 24, 28, 32, 40)
    cells, t = [], 0
    while True:
        ok, f = cap.read()
        if not ok or t > max(want):
            break
        if t in want:
            c = f[:, :800].copy()
            cv2.putText(c, f"{arm} s43 f{t}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(c, f"{arm} s43 f{t}", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1)
            cells.append(c)
        t += 1
    cap.release()
    img = np.vstack([np.hstack(cells[:3]), np.hstack(cells[3:])])
    img = cv2.resize(img, (1800, 1152), interpolation=cv2.INTER_AREA)
    cv2.imwrite(f"{OUT}/mo-s43-{arm}-ghost.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(arm, len(cells), flush=True)
