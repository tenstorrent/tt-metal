"""motion1380.py <out.json> name=clip.mp4 ...   (task #1380, rule addition M2 of 19:08 PST 12-05)

Per clip: correlation of the grey frame with the clip's own frame 0 at frames 120 and 239, on the whole frame
(224x128, INTER_AREA, as R7) and on the head window (BOX=100,330,320,240 in 1344x768 units: x, y, w, h; no resize).
Also the mean absolute grey difference of consecutive frames over the clip (whole frame, 224x128): how much moves.
Run with python -I through fasth3-cpu. Adds to <out.json> (a dict by name); a clip already in it is skipped.
"""
import json
import os
import sys

import cv2
import numpy as np

MFR = (120, 239)
BOX = (100, 330, 320, 240)


def read(mp4):
    cap = cv2.VideoCapture(mp4)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x, y, bw, bh = [int(round(v * s)) for v, s in zip(BOX, (w / 1344, h / 768, w / 1344, h / 768))]
    whole, head, n, prev, diffs = {}, {}, 0, None, []
    while True:
        ok, img = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
        if prev is not None:
            diffs.append(float(np.abs(small - prev).mean()))
        prev = small
        if n in (0,) + MFR:
            whole[n], head[n] = small, g[y:y + bh, x:x + bw].astype(np.float64)
        n += 1
    cap.release()
    c = lambda d: {str(f): round(float(np.corrcoef(d[0].ravel(), d[f].ravel())[0, 1]), 4) for f in MFR if f in d}  # noqa: E731
    return {"frames": n, "size": [w, h], "corr": c(whole), "corr_head": c(head),
            "mean_abs_diff": round(float(np.mean(diffs)), 3) if diffs else None}


def main():
    out = sys.argv[1]
    d = json.load(open(out)) if os.path.exists(out) else {}
    for a in sys.argv[2:]:
        name, mp4 = a.split("=", 1)
        if name in d and "corr_head" in d[name]:
            continue
        d[name] = {"name": name, "export_file": mp4, **read(mp4)}
        r = d[name]
        print(f"motion {name}: whole " + " ".join(f"f{k} {v:.3f}" for k, v in r["corr"].items())
              + " head " + " ".join(f"f{k} {v:.3f}" for k, v in r["corr_head"].items()) + f" mad {r['mean_abs_diff']}", flush=True)
        json.dump(d, open(out + ".tmp", "w"), indent=1)
        os.replace(out + ".tmp", out)


main()
