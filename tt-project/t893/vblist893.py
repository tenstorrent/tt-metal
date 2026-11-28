"""t893: print the `fasth3-score --list` lines of every clip on disk that still lacks a score.

Three lines a clip (the three fast dimensions, motion_smoothness, dynamic_degree), each to its own log in
/home/smarton/fasth3/data/t893/vb/<cell>__f<forwards>_s<seed>.<fast|ms|dd>.log; the fast and motion lines come first.
Task 807's logs of the 6 s text dense clips are copied in first (same clips), so only their gaps are scored.
Usage: vblist893.py [--count]   (--count: print only the number of lines left)
"""
import shutil
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells893 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


lines = {part: [] for part, _ in C.PARTS}
for key, cell, forwards, seed, stem in C.clips():
    for part, dims in C.PARTS:
        log = C.VB / f"{key}.{part}.log"
        if cell["id"] == "f158_t2v_dense" and not log.exists():
            old = C.T807 / "vb" / f"eros{forwards}_f158_dense_s{seed}.{part}.log"
            if scored(old):
                shutil.copyfile(old, log)
        if not scored(log):
            lines[part].append(f"{stem}.mp4 {key} {dims} {log}")
todo = [line for part, _ in C.PARTS for line in lines[part]]
print(len(todo) if "--count" in sys.argv else "\n".join(todo))
