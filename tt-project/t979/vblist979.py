"""t979: print the score lines of every clip that still lacks a score (from t972's vblist972.py).

A line is `<clip.mp4> <key> <dims> <log>` for vbbatch979.py; a clip has two (the three fast dimensions, every seed;
motion_smoothness, the seeds in cells979.MS_ORDER; no dynamic_degree), each to its own log
<root>/vb/<cell>__<arm>_s<seed>.<fast|ms>.log (root: /home/smarton/fasth3/data/t979). Only cells whose clips are all
on disk are listed, so dense and Sol of a cell are scored on the same route. Order: cell by cell as cells979.IDS has
them (the 4-step Mystic reference cells first), a cell's fast lines before its motion lines, a seed's arms side by
side, so the first cells get their whole verdict before the later ones start.
Usage: vblist979.py [--stage]
  --stage: "<cells whole> <lines left of the whole cells> <lines left of cells979.FIRST, or -1 while one is not whole>"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells979 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


todo, whole = [], [c for c in C.cells() if C.whole(c)]
for c in whole:
    for part, dims in C.PARTS:
        for s in c["seeds"] if part == "fast" else [s for s in C.MS_ORDER if s in c["seeds"]]:
            for a in C.SCORED:
                log = C.VB / f"{C.key(c, a, s)}.{part}.log"
                if not scored(log):
                    todo.append((c["id"], f"{c['stems'][a](s)}.mp4 {C.key(c, a, s)} {dims} {log}"))
if "--stage" in sys.argv:
    first = all(c in [w["id"] for w in whole] for c in C.FIRST)
    print(len(whole), len(todo), sum(t[0] in C.FIRST for t in todo) if first else -1)
elif todo:
    print("\n".join(t[1] for t in todo))
