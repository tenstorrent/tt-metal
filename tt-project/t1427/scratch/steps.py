"""t1427 scratch: where each clip's biggest mean-luma steps are, the frames around the top one, and (hh only) a map
of the frame-to-frame change averaged over the clip (x12), D | L | T per seed. usage: steps.py <mo|hh>"""
import json
import os
import sys

import cv2
import numpy as np

cv2.setNumThreads(2)
RES = "/home/smarton/fasth3/private/lowres-first2-v1t-10s-look/2026-12-07"
OUT = "/home/smarton/fasth3/data/t1427/tmp/look"
PRE = {"mo": "mo-mot", "hh": "hh-hht"}
ARMS = {"D": "f4-eu", "L": "f4-lr", "T": "f3r1-2e"}


def load(path):
    cap = cv2.VideoCapture(path)
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(f)
    cap.release()
    return out


def label(img, text):
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
    cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return img


def main(s):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for seed in (44, 42, 43):
        strips, maps = [], []
        for arm, tok in ARMS.items():
            v = load(f"{RES}/clips/{PRE[s]}-10-{tok}-s{seed}-raw.mp4")
            n = len(v)
            y = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in v]
            mean = np.array([float(g.mean()) for g in y])
            d = np.diff(mean)
            body = np.abs(d[24:n - 8])
            top = (np.argsort(body)[::-1][:3] + 24).tolist()
            row = {"scene": s, "seed": seed, "arm": arm, "frames": n,
                   "top": [{"frame": int(i) + 1, "step": round(float(d[i]), 2), "before": round(float(d[i - 1]), 2),
                            "after": round(float(d[i + 1]), 2)} for i in top]}
            i = top[0]
            strips.append(np.hstack([label(cv2.resize(v[t], (480, 274), interpolation=cv2.INTER_AREA), f"{arm} s{seed} f{t} luma {mean[t]:.1f}")
                                     for t in (i - 1, i, i + 1, i + 2)]))
            if s == "hh":
                acc = np.zeros(y[0].shape, np.float32)
                for t in range(24, n - 1):
                    acc += np.abs(y[t + 1].astype(np.int16) - y[t].astype(np.int16))
                acc /= (n - 25)
                row["change_mean"] = round(float(acc.mean()), 3)
                m = cv2.applyColorMap(np.clip(acc * 12, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                maps.append(label(cv2.resize(m, (640, 366), interpolation=cv2.INTER_AREA), f"{arm} s{seed} frame-to-frame change x12, mean {acc.mean():.2f}"))
            rows.append(row)
            print(json.dumps(row), flush=True)
            del v, y
        cv2.imwrite(f"{OUT}/{s}-s{seed}-steps.jpg", np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 90])
        if maps:
            cv2.imwrite(f"{OUT}/{s}-s{seed}-change.jpg", np.hstack(maps), [cv2.IMWRITE_JPEG_QUALITY, 90])
    with open(f"{OUT}/steps-{s}.jsonl", "w") as f:
        f.write("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main(sys.argv[1])
