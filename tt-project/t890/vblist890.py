"""t890: print the `fasth3-score --list` lines of every saved clip that still lacks a score.

Three lines a clip (the three fast dimensions, motion_smoothness, dynamic_degree), each to its own log in
/home/smarton/fasth3/data/t890/vb/<arm>__<prompt>_s<seed>.<fast|ms|dd>.log; the fast and motion lines come first.
Lines that the detached exabox list of run 3331 holds (score890x: `fasth3-score --exabox --list` of
vb/list-exabox.txt) are left out while that list runs (its rc file is not there yet), so post890c.sh's loop does not
send them to exabox a second time; --count and --all always take every line left.
Usage: vblist890.py [--count | --all]   (--count: print only the number of lines left)
"""
import sys

from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells890 as C  # noqa: E402

C.VB.mkdir(parents=True, exist_ok=True)
EXA_LIST = C.VB / "list-exabox.txt"
EXA_RC = Path("/home/smarton/fasth3/tt-metal/tt-project/state/runs/3331/score890x.rc")


def scored(log):
    return log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())


every = "--count" in sys.argv or "--all" in sys.argv
held = set()
if not every and EXA_LIST.exists() and not EXA_RC.exists():
    held = {line.split()[-1] for line in EXA_LIST.read_text().splitlines() if line.strip()}
lines = {part: [] for part, _ in C.PARTS}
for key, arm, prompt, seed, stem in C.clips():
    for part, dims in C.PARTS:
        log = C.VB / f"{key}.{part}.log"
        if not scored(log) and str(log) not in held:
            lines[part].append(f"{stem}.mp4 {key} {dims} {log}")
todo = [line for part, _ in C.PARTS for line in lines[part]]
print(len(todo) if "--count" in sys.argv else "\n".join(todo))
