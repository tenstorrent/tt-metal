"""t893: print the `fasth3-score --list` lines of every clip on disk that still lacks a score, most urgent first.

Three lines a clip (the three fast dimensions, motion_smoothness, dynamic_degree), each to its own log in
/home/smarton/fasth3/data/t893/vb/<cell>__f<forwards>_s<seed>.<fast|ms|dd>.log.
Order (message id 1281: the 10 s verdict first): fast and motion of the 10 s Sol cells; then fast and motion of the
10 s dense cells and of the 6 s cells; dynamic degree last, in the same cell order (one scoring process at a time on
blx04: it alone is about 30 h for the 80 clips). Within a part the 8- and 4-forward clip of a seed side by side. Task 807's logs of the 6 s text dense clips are copied in first (same clips), so only their gaps are scored.
Usage: vblist893.py [--count | --stage]
  --count: only the number of lines left
  --stage: "<10 s Sol clips missing of 20> <their fast lines left> <their fast and motion lines left> <all lines left>"
"""
import shutil
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells893 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


def group(cell):
    return 2 if cell["frames"] != 243 else 0 if cell["sol"] else 1


order = {c["id"]: i for i, c in enumerate(C.cells())}
todo = []
for key, cell, forwards, seed, stem in C.clips():
    for n, (part, dims) in enumerate(C.PARTS):
        log = C.VB / f"{key}.{part}.log"
        if cell["id"] == "f158_t2v_dense" and not log.exists():
            old = C.T807 / "vb" / f"eros{forwards}_f158_dense_s{seed}.{part}.log"
            if scored(old):
                shutil.copyfile(old, log)
        if not scored(log):
            g = group(cell)
            stage = 2 if part == "dd" else 0 if g == 0 else 1
            todo.append(((stage, g, n, order[cell["id"]], seed, -forwards), part, cell, f"{stem}.mp4 {key} {dims} {log}"))
todo.sort(key=lambda t: t[0])
if "--stage" in sys.argv:
    first = [c for c in C.cells() if group(c) == 0]
    ready = {key for key, cell, *_ in C.clips() if group(cell) == 0}
    missing = len(first) * len(C.ARMS) * len(C.SEEDS) - len(ready)
    mine = [t for t in todo if t[0][0] == 0]  # stage 0: fast and motion of the 10 s Sol cells
    print(missing, sum(t[1] == "fast" for t in mine), len(mine), len(todo))
elif "--count" in sys.argv:
    print(len(todo))
else:
    print("\n".join(t[3] for t in todo))
