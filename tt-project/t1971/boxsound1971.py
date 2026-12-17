#!/usr/bin/env python3
"""Task 1971 (update of 17:02 PST 12-16): the sound rows and picture-key hashes of a lane job, computed on the lane
box itself, so that only rows travel back and not the clips, tracks and key files (about 300 MB and 15 min a job).

    nice -n 19 <the lane's venv python> boxsound1971.py <the job's out folder>

Writes <out folder>/boxsound.jsonl: one row a pair (cell, seed) whose two sound tracks are in the folder, with
pic1971.py's sound() of each arm, the cosine of the two tracks and the sha256 of each arm's picture keys. Rows of
earlier calls whose files are gone stay. sound1971.py on the project host reads the rows; chain1971-box.sh removes
a pair's exports on the box once its row is on the project host."""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pic1971 import sound, track  # noqa: E402

NAME = "boxsound.jsonl"


def ysha(path):
    """sha256 of a picture-key file's values with their dtype and shape: equal on both hosts whenever np.array_equal is."""
    x = np.load(str(path), allow_pickle=False)
    h = hashlib.sha256(("%s %s " % (x.dtype.str, tuple(x.shape))).encode())
    h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()


def cos(a, b):  # as sound1971.py
    k = min(a.size, b.size)
    return float(a[:k] @ b[:k] / (np.linalg.norm(a[:k]) * np.linalg.norm(b[:k]) + 1e-12))


def main():
    O = Path(sys.argv[1])
    out = O / NAME
    rows = {}
    if out.exists():
        for l in open(out):
            r = json.loads(l)
            rows[(r["cell"], r["seed"])] = r
    new = 0
    for f in sorted(O.glob("audio-*-off-s*.npy")):
        m = re.match(r"audio-(.+)-off-s(\d+)\.npy$", f.name)
        cell, s = m.group(1), int(m.group(2))
        g = O / ("audio-%s-on-s%d.npy" % (cell, s))
        if not g.exists():
            continue
        x = {"off": track(f), "on": track(g)}
        row = {"cell": cell, "seed": s, "off": sound(x["off"]), "on": sound(x["on"]), "cosine": round(cos(x["off"], x["on"]), 5), "ykeys": {}}
        for side in ("off", "on"):
            k = O / ("ykeys-%s-%s-s%d.npy" % (cell, side, s))
            row["ykeys"][side] = ysha(k) if k.exists() else None
        rows[(cell, s)] = row
        new += 1
    tmp = O / ("." + NAME + ".new")
    tmp.write_text("".join(json.dumps(rows[k]) + "\n" for k in sorted(rows)))
    tmp.rename(out)
    print("BOXSOUND rows %d, of this call %d" % (len(rows), new))


if __name__ == "__main__":
    main()
