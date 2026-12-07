# sheet.py <scene short: mo|hh> <seed> [frames...]: contact sheet D | L | T of the raw exports (scratch, task 1427)
import sys, cv2
import numpy as np
cv2.setNumThreads(2)
R = "/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07/clips"
O = "/home/smarton/fasth3/data/t1427/tmp/look"
s, seed = sys.argv[1], sys.argv[2]
frames = [int(a) for a in sys.argv[3:]] or [8, 24, 120, 236]
pre = {"mo": "mo-mot", "hh": "hh-hht"}[s]
arms = {"D": "f4-eu", "L": "f4-lr", "T": "f3r1-2e"}
got = {}
for k, a in arms.items():
    cap = cv2.VideoCapture(f"{R}/{pre}-10-{a}-s{seed}-raw.mp4")
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i in frames:
            got[(k, i)] = f
        i += 1
    cap.release()
rows = []
for t in frames:
    cells = []
    for k in arms:
        f = cv2.resize(got[(k, t)], (640, 366), interpolation=cv2.INTER_AREA)
        cv2.putText(f, f"{k} s{seed} f{t}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cells.append(f)
    rows.append(np.hstack(cells))
cv2.imwrite(f"{O}/{s}-s{seed}-sheet.jpg", np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
for (k, t), f in got.items():
    cv2.imwrite(f"{O}/{s}-s{seed}-{k}-f{t}.png", f)
print("ok", s, seed, len(got))
