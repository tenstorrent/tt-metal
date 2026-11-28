"""t900: print the `fasth3-score --list` lines of every clip on disk that still lacks a score (from t893's vblist893.py).

Two lines a clip (the three fast dimensions, then motion_smoothness; no dynamic_degree), each to its own log in
<root>/vb/<cell>__<arm>_s<seed>.<fast|ms>.log (root: /home/smarton/fasth3/data/t900). Order: every fast line first,
then the motion lines; within a part the text job before the image job, and a seed's four arms side by side.
Only the seeds in <root>/vb/seeds.txt are scored (0 and 1 when there is none): the 4 shared scoring places took about
25 min a fast line on 2026-11-27, so seeds 2-4 are scored only for a dimension in doubt (write "0 1 2 3 4" there).
Usage: vblist900.py [--count | --stage]
  --count: only the number of lines left
  --stage: "<clips on disk, every seed> <clips of the scored seeds not on disk yet> <fast lines left> <all lines left>"
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells900 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


order = {c["id"]: i for i, c in enumerate(C.cells())}
keep = {int(x) for x in (C.VB / "seeds.txt").read_text().split()} if (C.VB / "seeds.txt").exists() else set(C.MIN_SEEDS)
todo, on_disk, kept = [], 0, 0
for key, cell, arm, seed, stem in C.clips():
    on_disk += 1
    if seed not in keep:
        continue
    kept += 1
    for n, (part, dims) in enumerate(C.PARTS):
        log = C.VB / f"{key}.{part}.log"
        if not scored(log):
            todo.append(((n, order[cell["id"]], seed, C.ARMS.index(arm)), part, f"{stem}.mp4 {key} {dims} {log}"))
todo.sort(key=lambda t: t[0])
if "--stage" in sys.argv:
    expected = len(C.cells()) * len(C.ARMS) * len(keep)
    print(on_disk, expected - kept, sum(t[1] == "fast" for t in todo), len(todo))
elif "--count" in sys.argv:
    print(len(todo))
elif todo:
    print("\n".join(t[2] for t in todo))
