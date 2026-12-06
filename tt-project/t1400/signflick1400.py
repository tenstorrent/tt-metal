"""signflick1400.py   (task 1400): a look aid for scene 2's line (e), no line of the rule.
Per clip, on the STILL window (the shop sign, BOX=600,16,440,80 of 1344x768), every pixel of the window (no still-pixel
mask, unlike perframe.py): the mean |frame n+1 - frame n| of Y in grey levels over three parts of the clip, and how far
the sign has slid by each part's end (row shift in px that best matches frame 0's window, searched 0..160 px down).
Writes R/signflick-s2.json and prints one line a clip."""
import json, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure1400 as m
X, Y, W, H = 600, 16, 440, 80
PARTS = [(24, 120), (120, 200), (200, 242)]
out = {}
for arm in m.ARMS:
    for s in m.SEEDS:
        p = m.mp4("s2", arm, s)
        if not os.path.exists(p): continue
        cap = cv2.VideoCapture(p); ys = []
        while True:
            ok, img = cap.read()
            if not ok: break
            ys.append(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32))
        cap.release()
        d = [float(np.abs(ys[i + 1][Y:Y + H, X:X + W] - ys[i][Y:Y + H, X:X + W]).mean()) for i in range(len(ys) - 1)]
        ref = ys[0][Y:Y + H, X:X + W]; ref = ref - ref.mean()
        row = {"parts": {}, "slide_px": {}}
        for a, b in PARTS:
            row["parts"][f"{a}-{b}"] = round(float(np.mean(d[a:b])), 3)
            best = (-2, 0)
            for dy in range(0, 161, 4):
                w = ys[min(b, len(ys) - 1)][Y + dy:Y + dy + H, X:X + W]; w = w - w.mean()
                c = float((w * ref).sum() / (np.sqrt((w * w).sum() * (ref * ref).sum()) + 1e-9))
                best = max(best, (c, dy))
            row["slide_px"][str(b)] = [best[1], round(best[0], 2)]
        out[m.name("s2", arm, s)] = row
        print(m.name("s2", arm, s), json.dumps(row), flush=True)
m.save(f"{m.R}/signflick-s2.json", out)
