# own1932.py (task 1932, measure host): voice likeness (ECAPA, the references of task 1735) of a track on a window of
# its own: the seconds where that track speaks the line (from the word times of measure1735.py). No whisper.
# Use: python -I own1932.py <scripts dir> <set> <ecapa> <work> <out.jsonl> <wav16>:<t0>:<t1> ...
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import measure1735 as m
setdir, ecapa, work, dst = sys.argv[2:6]
spk = m.Speaker(ecapa, work)
R = m.refs(setdir, spk)
for it in sys.argv[6:]:
    p, a, b = it.rsplit(":", 2)
    a, b = float(a), float(b)
    x = m._wav(p)
    e = spk.emb(x[int(a * m.RATE):int(b * m.RATE)])
    row = {"name": Path(p).stem, "t0": a, "t1": b, "sA_own": round(m.cos(R["A"]["ref"]["emb"], e), 4),
           "sB_own": round(m.cos(R["B"]["ref"]["emb"], e), 4)}
    print("OWNROW", json.dumps(row), flush=True)
    with open(dst, "a") as f:
        f.write(json.dumps(row) + "\n")
