"""t1022 blind sheets, mirrored: the pairs of a blind1020.py pass again, every pair with its sides swapped and the
pairs in a new order, to tell a rater's side preference from a real difference (same crops and frames as
blind1020.py: three frames at 0.15, 0.6 and 0.9 of the clip, 640x448 at full size centred at 0.6 of the width).
  python -I blind1022.py <dense clips folder> <arm clips folder> <arm> <sheets folder> <key file> <key of the pass to mirror> <rng seed>"""
import json, random, sys, cv2, numpy as np
BO, O, arm, out, keyf, src = sys.argv[1:7]
first = {v["seed"]: v["A"] for v in json.load(open(src)).values()}
seeds = list(range(20)); random.Random(int(sys.argv[7])).shuffle(seeds)
key = {}
def crops(path):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); r = []
    for fr in (0.15, 0.6, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * fr)); ok, f = cap.read(); h, w = f.shape[:2]
        r.append(f[(h - 448) // 2:(h + 448) // 2, int(w * 0.6) - 320:int(w * 0.6) + 320].copy())
    return r
for k, s in enumerate(seeds, 1):
    a, b = ("dense", arm) if first[s] == arm else (arm, "dense")
    key[k] = {"seed": s, "A": a, "B": b}
    ca, cb = (crops(f"{BO if x == 'dense' else O}/{x}_s{s}.mp4") for x in (a, b))
    rows = []
    for x, y in zip(ca, cb):
        cv2.putText(x, "A", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(y, "B", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        rows.append(np.hstack([x, y]))
    cv2.imwrite(f"{out}/pair{k:02d}.png", np.vstack(rows))
json.dump(key, open(keyf, "w"))
print(len(key), "pairs, arm on side A in", sum(v["A"] == arm for v in key.values()))
