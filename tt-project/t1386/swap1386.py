#!/usr/bin/env python3
"""swap1386.py CLIP...: when the wall sign of the ex4 start picture starts to change, frame by frame (CPU only).
Per frame against frame 0: kept = bgkept.py's score (top 45% band, best over zoom and shift), and the sign window
(x 20..800, y 30..290 of 1344x768: the "Greenfield Home & Ganden" wall sign) with no shift: ncc and mean |diff| in
grey levels. Prints one JSON line a clip with the first frames under each line and writes CLIP's rows to stdout
every SWAP_EVERY (4) frames. Run: fasth3-cpu python_env/bin/python -I tt-project/t1386/swap1386.py CLIP..."""
import importlib.util, json, os, sys
import numpy as np

argv, sys.argv = sys.argv, ["bgkept"]
spec = importlib.util.spec_from_file_location("bgkept", "/home/smarton/chat-run/bgkept.py")
bg = importlib.util.module_from_spec(spec); spec.loader.exec_module(bg)
X0, X1, Y0, Y1 = (int(round(v)) for v in (20 / 3.0, 800 / 3.0, 30 / 3.0, 290 / 3.0))  # on bgkept's 448x256 frames


def first_under(v, line, run=3):
    """first frame from which v stays under the line for `run` frames"""
    for i in range(len(v) - run + 1):
        if all(x < line for x in v[i:i + run]):
            return i
    return None


for p in argv[1:]:
    g = bg.frames(p); n = len(g)
    ref = g[0][Y0:Y1, X0:X1]
    kept, sncc, sdiff = [], [], []
    for t in range(n):
        kept.append(round(bg.best(g[0], g[t]), 3))
        w = g[t][Y0:Y1, X0:X1]
        sncc.append(round(bg.ncc(ref, w), 3)); sdiff.append(round(float(np.abs(w - ref).mean()), 1))
    name = p.split("/")[-1]
    for t in range(0, n, int(os.environ.get("SWAP_EVERY", "4"))):
        print("%s f%03d kept %.3f sign_ncc %.3f sign_diff %.1f" % (name, t, kept[t], sncc[t], sdiff[t]))
    print(json.dumps({"clip": name, "frames": n,
                      "sign_ncc_under_0.95": first_under(sncc, 0.95), "sign_ncc_under_0.90": first_under(sncc, 0.90),
                      "sign_ncc_under_0.50": first_under(sncc, 0.50), "kept_under_0.90": first_under(kept, 0.90),
                      "kept_under_0.78": first_under(kept, 0.78), "kept_under_0.50": first_under(kept, 0.50),
                      "kept_min": min(kept), "kept_min_frame": int(np.argmin(kept)),
                      "sign_ncc_min": min(sncc), "sign_ncc_min_frame": int(np.argmin(sncc))}), flush=True)
