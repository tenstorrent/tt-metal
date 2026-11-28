"""t972: print the `fasth3-score --list` lines of every clip on disk that still lacks a score (from t900's vblist900.py).

Two lines a clip of the arms in cells972.SCORED (the three fast dimensions, then motion_smoothness; no
dynamic_degree), each to its own log in <root>/vb/<cell>__<arm>_s<seed>.<fast|ms>.log (root:
/home/smarton/fasth3/data/t972). Order: every fast line first, then the motion lines by cells972.MS_ORDER; a seed's
arms side by side. Only the seeds in <root>/vb/seeds.txt are scored (cells972.MIN_SEEDS when there is none).
Usage: vblist972.py [--count | --stage | --part fast|ms]
  --count: only the number of lines left
  --stage: "<clips on disk, every seed> <clips of the scored seeds not on disk yet> <fast lines left> <all lines left>"
  --part: only that part's lines
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells972 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


order = {c["id"]: i for i, c in enumerate(C.cells())}
keep = {int(x) for x in (C.VB / "seeds.txt").read_text().split()} if (C.VB / "seeds.txt").exists() else set(C.MIN_SEEDS)
todo, on_disk, kept = [], 0, 0
for key, cell, arm, seed, stem in C.clips():
    on_disk += 1
    if seed not in keep or arm not in C.SCORED:
        continue
    kept += 1
    for n, (part, dims) in enumerate(C.PARTS):
        log = C.VB / f"{key}.{part}.log"
        if not scored(log):
            rank = C.MS_ORDER.index(seed) if part == "ms" and seed in C.MS_ORDER else seed
            todo.append(((n, order[cell["id"]], rank, C.ARMS.index(arm)), part, f"{stem}.mp4 {key} {dims} {log}"))
todo.sort(key=lambda t: t[0])
if "--stage" in sys.argv:
    expected = len(C.cells()) * len(C.SCORED) * len(keep)
    print(on_disk, expected - kept, sum(t[1] == "fast" for t in todo), len(todo))
elif "--count" in sys.argv:
    print(len(todo))
elif todo:
    part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else None
    print("\n".join(t[2] for t in todo if part in (None, t[1])))
