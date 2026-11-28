"""t990: contact sheet for an eye check. frames.py OUT.jpg SCALE F,F,F label=clip.mp4 ... [crop=x,y,w,h]
One row a clip, one column a frame index (full frame scaled by SCALE, or the crop at SCALE). A quick script."""
import sys

import cv2
import numpy as np

cv2.setNumThreads(1)
out, scale, idx = sys.argv[1], float(sys.argv[2]), [int(v) for v in sys.argv[3].split(",")]
crop, rows = None, []
for arg in sys.argv[4:]:
    label, path = arg.split("=", 1)
    if label == "crop":
        crop = [int(v) for v in path.split(",")]
        continue
    cap, tiles, i = cv2.VideoCapture(path), [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in idx:
            if crop:
                x, y, w, h = crop
                frame = frame[y : y + h, x : x + w]
            tile = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
            cv2.putText(tile, f"{label} f{i}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            tiles.append(tile)
        i += 1
    rows.append(np.hstack(tiles))
w = min(r.shape[1] for r in rows)
cv2.imwrite(out, np.vstack([r[:, :w] for r in rows]), [cv2.IMWRITE_JPEG_QUALITY, 85])
