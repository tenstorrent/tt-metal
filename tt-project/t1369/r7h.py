# R7 of RULE-HOLD (correlation of the grey 224x128 frame with the clip's own frame 0 at frames 120 and 239, raw export)
# on task 1356's two-pass clips of arm H (2h) and as served (2e), seeds 44 and 42. Same code as rows1369.py motion().
import sys, json, cv2, numpy as np
MFR = (120, 239)
def motion(path):
    cap, g, n = cv2.VideoCapture(path), {}, 0
    while n <= max(MFR):
        ok, img = cap.read()
        if not ok:
            break
        if n in (0,) + MFR:
            g[n] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
        n += 1
    cap.release()
    return {f: float(np.corrcoef(g[0].ravel(), g[f].ravel())[0, 1]) for f in MFR if f in g}
D = sys.argv[1]
out = {}
for s in (44, 42):
    out[s] = {a: motion(f"{D}/v1t-ex4s-10-f8-{a}-s{s}-raw.mp4") for a in ("2h", "2e")}
for f in MFR:
    h = [out[s]["2h"][f] for s in (44, 42)]; o = [out[s]["2e"][f] for s in (44, 42)]
    print(f"R7 f{f} seeds [44, 42]: 2h {np.mean(h):.3f} ({h[0]:.2f} {h[1]:.2f}) | 2e {np.mean(o):.3f} ({o[0]:.2f} {o[1]:.2f}), mean {np.mean(h)-np.mean(o):+.3f}, largest rise on a seed {max(a-b for a,b in zip(h,o)):+.3f}")
