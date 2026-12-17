#!/bin/bash
# Compare the default-path clip rendered on the land head (phase default1) with the control of blx04 job 432.
# Prints one line per check and ends with "DEFAULT1 equal" (exit 0) or "DEFAULT1 differs" (exit 1); 2: no clip yet.
A=${1:-/home/smarton/fasth3/data/t2069/out/coarse1}
B=${2:-/home/smarton/fasth3/data/t2073/out/default1}
[ -e $B/control-s42.audio.npy ] || { echo "DEFAULT1 no clip yet in $B"; exit 2; }
/home/smarton/fasth3/tt-metal/python_env/bin/python - "$A" "$B" <<'PY'
import hashlib, json, sys
import numpy as np
a, b = sys.argv[1:3]
ok = True
for ext in ("wav", "mp4"):
    h = [hashlib.sha256(open(f"{d}/control-s42.{ext}", "rb").read()).hexdigest() for d in (a, b)]
    print(ext, h[0][:16], h[1][:16], "equal" if h[0] == h[1] else "DIFFER")
    ok &= h[0] == h[1]
x, y = (np.load(f"{d}/control-s42.audio.npy") for d in (a, b))
same = x.shape == y.shape and bool(np.array_equal(x, y))
print("audio array", x.shape, "equal" if same else "DIFFER")
ok &= same
ja, jb = (json.load(open(f"{d}/control-s42.json")) for d in (a, b))
for k in sorted(set(ja) & set(jb)):
    if "sha" in k and isinstance(ja[k], str):
        print(k, ja[k][:16], jb[k][:16], "equal" if ja[k] == jb[k] else "DIFFER")
        if "frame" in k or "noise" in k:
            ok &= ja[k] == jb[k]
print("tree", jb.get("tree") or jb.get("tree_commit"))
print("DEFAULT1 equal" if ok else "DEFAULT1 differs")
sys.exit(0 if ok else 1)
PY
