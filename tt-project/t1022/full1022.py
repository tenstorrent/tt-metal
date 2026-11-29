"""t1022 blind sheets of whole frames: one frame a pair at full size, side A above side B, so a rater sees every
face and the frame's edges (blind1020.py shows a 640x448 centre crop only). Sides random, or mirrored from a key.
  python -I full1022.py <dense clips folder> <arm clips folder> <arm> <sheets folder> <key file> <rng seed> <frame as a share of the clip> [<key of the pass to mirror>]"""
import json, random, sys, cv2, numpy as np
BO, O, arm, out, keyf = sys.argv[1:6]
rng, frac = random.Random(int(sys.argv[6])), float(sys.argv[7])
seeds = list(range(20)); rng.shuffle(seeds)
first = {v["seed"]: v["A"] for v in json.load(open(sys.argv[8])).values()} if len(sys.argv) > 8 else None
flips, key = set(rng.sample(range(1, 21), 10)), {}
def frame(path, lab):
    cap = cv2.VideoCapture(path); cap.set(cv2.CAP_PROP_POS_FRAMES, int(cap.get(cv2.CAP_PROP_FRAME_COUNT) * frac))
    f = cap.read()[1]
    cv2.putText(f, lab, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
    return f
for k, s in enumerate(seeds, 1):
    arm_on_a = (first[s] != arm) if first else (k in flips)
    a, b = (arm, "dense") if arm_on_a else ("dense", arm)
    key[k] = {"seed": s, "A": a, "B": b}
    cv2.imwrite(f"{out}/pair{k:02d}.png", np.vstack([frame(f"{BO if x == 'dense' else O}/{x}_s{s}.mp4", lab) for x, lab in ((a, "A"), (b, "B"))]))
json.dump(key, open(keyf, "w"))
print(len(key), "pairs, arm on side A in", sum(v["A"] == arm for v in key.values()))
