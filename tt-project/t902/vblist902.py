"""t902: print the `fasth3-score --list` lines of every saved clip that still lacks a score (from t890's vblist890.py).

Three lines a clip (the three fast dimensions, motion_smoothness, dynamic_degree), each to its own log in
/home/smarton/fasth3/data/t902/vb/<arm>_<prompt>_s<seed>.<fast|ms|dd>.log; the fast and motion lines come first.
Usage: vblist902.py [--count]   (--count: print only the number of lines left)
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells902 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


lines = {part: [] for part, _ in C.PARTS}
for key, arm, prompt, seed, stem in C.clips():
    for part, dims in C.PARTS:
        log = C.VB / f"{key}.{part}.log"
        if not scored(log):
            lines[part].append(f"{stem}.mp4 {key} {dims} {log}")
todo = [line for part, _ in C.PARTS for line in lines[part]]
print(len(todo) if "--count" in sys.argv else "\n".join(todo))
