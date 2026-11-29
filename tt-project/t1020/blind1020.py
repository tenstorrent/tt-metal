"""t1020 blind sheets for the look: per pair three frames (0.15, 0.6 and 0.9 of the clip), a 640x448 crop at full
size centred at 0.6 of the width, dense and one arm side by side under the letters A and B, the pairs in a random
order and the arm on side A in 10 of 20. The key file (kept apart from the sheets) says which side is which.
  python -I blind1020.py <dense clips folder> <arm clips folder> <arm> <sheets folder> <key file> [<rng seed>]"""
import json, random, sys, cv2, numpy as np
BO, O, arm, out, keyf = sys.argv[1:6]
rng = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 77)
seeds = list(range(20)); rng.shuffle(seeds)
key = {}; flips = set(rng.sample(range(1, 21), 10))
def crops(path):
    cap = cv2.VideoCapture(path); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); r = []
    for fr in (0.15, 0.6, 0.9):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * fr)); ok, f = cap.read(); h, w = f.shape[:2]
        r.append(f[(h - 448) // 2:(h + 448) // 2, int(w * 0.6) - 320:int(w * 0.6) + 320].copy())
    return r
for k, s in enumerate(seeds, 1):
    a, b = (arm, "dense") if k in flips else ("dense", arm)
    key[k] = {"seed": s, "A": a, "B": b}
    ca, cb = (crops(f"{BO if x == 'dense' else O}/{x}_s{s}.mp4") for x in (a, b))
    rows = []
    for x, y in zip(ca, cb):
        cv2.putText(x, "A", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        cv2.putText(y, "B", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        rows.append(np.hstack([x, y]))
    cv2.imwrite(f"{out}/pair{k:02d}.png", np.vstack(rows))
json.dump(key, open(keyf, "w"))
print(len(key), "pairs")
