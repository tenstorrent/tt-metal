"""t1022: lock onto one background object and cut the same window around it from each frame, to see whether the
object keeps its shape while the camera moves (rigid) or changes it (swim).
  python -I lock1022.py <clip.mp4> <out.jpg> <label> <first frame> <n> <step> <tx> <ty> <tw> <th> <ox> <oy> <cw> <ch>
The template (tx, ty, tw, th at the first frame) is found again in every following frame by normalised
correlation near where it was heading; the window (ox, oy from the template's corner; cw x ch) is cut at every
<step>th frame, n cuts, stacked top to bottom. The match score is printed on each cut (1.0 = same picture)."""
import sys
import cv2, numpy as np

clip, out, label = sys.argv[1:4]
f0, n, step, tx, ty, tw, th, ox, oy, cw, ch = [int(v) for v in sys.argv[4:15]]
cap, fr = cv2.VideoCapture(clip), []
while True:
    ok, f = cap.read()
    if not ok:
        break
    fr.append(f)
tpl = cv2.cvtColor(fr[f0][ty:ty + th, tx:tx + tw], cv2.COLOR_BGR2GRAY)
pos, vel, rows = np.array([tx, ty], float), np.zeros(2), []
H, W = fr[0].shape[:2]
for i in range(f0, min(len(fr), f0 + n * step)):
    score = 1.0
    if i > f0:
        g = cv2.cvtColor(fr[i], cv2.COLOR_BGR2GRAY)
        px, py = pos + vel
        sx0, sy0 = int(max(0, px - 36)), int(max(0, py - 12))
        sx1, sy1 = int(min(W, px + tw + 36)), int(min(H, py + th + 12))
        r = cv2.matchTemplate(g[sy0:sy1, sx0:sx1], tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(r)
        new = np.array([sx0 + loc[0], sy0 + loc[1]], float)
        vel, pos = new - pos, new
    if (i - f0) % step == 0:
        x, y = int(pos[0]) + ox, int(pos[1]) + oy
        cut = np.zeros((ch, cw, 3), np.uint8)
        xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + cw, W), min(y + ch, H)
        if xb > xa and yb > ya:
            cut[ya - y:yb - y, xa - x:xb - x] = fr[i][ya:yb, xa:xb]
        cv2.putText(cut, f"{label} f{i} match {score:.2f}", (6, ch - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        rows.append(cut)
cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
