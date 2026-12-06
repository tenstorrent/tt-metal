"""cuts1400.py <scene>   (task 1400): a look aid, no line of the rule.
Per clip the frame-to-frame difference series of M2 (grey, 224x128 area): its median, its largest value with the
frame, and the frames whose difference is over 3x the running median of the 12 frames before (a cut reads as one
such spike). Writes R/cuts-<scene>.json and prints one line a clip."""
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import measure1400 as m

scene = sys.argv[1]
out = {}
for arm in m.ARMS:
    for s in m.SEEDS:
        p = m.mp4(scene, arm, s)
        if not os.path.exists(p):
            continue
        cap = cv2.VideoCapture(p)
        prev, dw = None, []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
            if prev is not None:
                dw.append(float(np.abs(g - prev).mean()))
            prev = g
        cap.release()
        dw = np.array(dw)
        spikes = [int(i + 1) for i in range(12, len(dw)) if dw[i] > 3 * np.median(dw[i - 12:i])]
        k = int(dw.argmax())
        out[m.name(scene, arm, s)] = {"median": round(float(np.median(dw)), 3), "max": round(float(dw.max()), 3), "max_frame": k + 1,
                                      "spikes_over_3x": spikes, "p95": round(float(np.percentile(dw, 95)), 3)}
        print(m.name(scene, arm, s), json.dumps(out[m.name(scene, arm, s)]), flush=True)
m.save(f"{m.R}/cuts-{scene}.json", out)
