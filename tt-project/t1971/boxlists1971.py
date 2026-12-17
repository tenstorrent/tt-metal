#!/usr/bin/env python3
"""Task 1971 (update of 17:02 PST 12-16): what of a lane job's exports still on the box comes back and what is removed there.

    boxlists1971.py <job> <file with the names of the exports on the box> <prefix>

Writes <prefix>.get (moved to the project host) and <prefix>.rm (removed on the box), bare file names only.
A sound job (j17, j19, j21): a pair whose row is in the project host's copy of boxsound.jsonl needs none of its
exports here, so they are removed there; only the clips of a seed at 1 LU or more come back (the playable pair of a
miss), and a key file the row has no hash of. An export with no row whose cell is done comes back as before (no row
can be made of it on the box: its other arm is already here). An export of a cell that is not done stays.
j20 (lines read from clips): clips come back, the keys and tracks of a clip that is here are removed."""
import json
import re
import sys
from pathlib import Path

D = Path("/home/smarton/fasth3/data/t1971")
PAT = re.compile(r"^(clip|ykeys|audio)-([a-z0-9]+)-(off|on)-s(\d+)\.(mp4|npy)$")


def main():
    job, names, pre = sys.argv[1], sys.argv[2], sys.argv[3]
    O = D / "out" / ("c21-" + job)
    rows = {}
    if (O / "boxsound.jsonl").exists():
        for l in open(O / "boxsound.jsonl"):
            r = json.loads(l)
            rows[(r["cell"], r["seed"])] = r
    get, rm = [], []
    for n in open(names).read().split():
        m = PAT.match(n)
        if not m:
            continue
        kind, cell, side, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
        r = rows.get((cell, seed))
        if job == "j20":
            if kind == "clip":
                get.append(n)
            elif (O / ("clip-%s-%s-s%d.mp4" % (cell, side, seed))).exists():
                rm.append(n)
        elif r is not None:
            a, b = r["off"]["lufs"], r["on"]["lufs"]
            over = a is None or b is None or abs(round(b - a, 2)) >= 1.0
            if (kind == "clip" and over) or (kind == "ykeys" and not r["ykeys"].get(side)):
                get.append(n)
            else:
                rm.append(n)
        elif (O / ("done-" + cell)).exists():
            get.append(n)
    Path(pre + ".get").write_text("".join(n + "\n" for n in get))
    Path(pre + ".rm").write_text("".join(n + "\n" for n in rm))
    print("BOXLISTS get %d, rm %d, rows %d" % (len(get), len(rm), len(rows)))


if __name__ == "__main__":
    main()
