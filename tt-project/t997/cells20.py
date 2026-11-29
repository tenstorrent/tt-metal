"""t997: t979's post tools on the 20-seed extension of three Mystic 0.25 cells at 8 steps (runx20.sh).

mystic-i2v-10s-8, mystic-i2v-6s-8 and mystic-t2v-10s-8: the 3-seed look of the re-run found the default worse on 1
pair of 3 (a softer print; a doubled object), a first result. Here each has 20 pairs: the re-run's seeds 4243-4245
(postx20.sh links their clips and score logs in) and 4246-4262 (prep20.sh's cases: sulphur's bench cases ex1-ex6).
Clips: /home/smarton/fasth3/data/t979/x20/out-land-bc83f80b9d3c/<cell>/<arm>_s<seed>.mp4; the tools' files under
x20/m025/. Scored: the three fast VBench dimensions of every clip (no motion_smoothness: the cells' own rows have it).
cells20.py <tool> [args] runs tt-project/t979/<tool>.py (vblist979, vbsum979); cells20.py whole | left as cells025.py.
reportk.py takes it as T997_CELLS=cells20 (KINDS, LOOK, TITLE, INTRO below).
T997_M_DATA and T997_M_SHEET move the data root and the sheet folder, T997_X20_NEW=<n> keeps only the first n new
seeds (tests: 0 makes the three cells whole from the linked clips alone).
"""
import json
import os
import runpy
import sys
from pathlib import Path

os.environ.setdefault("T997_M_DATA", "/home/smarton/fasth3/data/t979/x20")
os.environ.setdefault("T997_M_SHEET", "/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025/x20")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cells025 as M  # noqa: E402

C = M.C
OLD, NEW = (4243, 4244, 4245), tuple(range(4246, 4263))[: int(os.environ.get("T997_X20_NEW") or 17)]
CASES = Path("/home/smarton/fasth3/data/t979/fixtures20/cases.json")
M.REF_SEEDS = C.SEEDS = OLD + NEW
C.IDS = C.FIRST = ("mystic-i2v-10s-8", "mystic-i2v-6s-8", "mystic-t2v-10s-8")
C.PARTS, C.MS_ORDER, C.DIMS = C.PARTS[:1], (), C.FAST.split(",")
EX = {4243: "ex2", 4244: "ex3", 4245: "ex6", **({c["seed"]: c["ex"] for c in json.loads(CASES.read_text())} if CASES.exists() else {})}
C.PROMPT = {s: f"case {EX.get(s, '?')}, seed {s}" for s in C.SEEDS}
KINDS = (("i2v-8", "image jobs at 8 steps"), ("t2v-8", "text jobs at 8 steps"))
LOOK = "lookx20.json"
TITLE = "10Eros-Max Mystic 0.25 (v1tm025): three 8-step cells on 20 seeds, dense beside the default (Sol attention), task 997"
INTRO = (
    "<p><b>20-seed extension of the three cells whose 3-seed look found the default worse on 1 pair of 3</b> (image jobs at 8 steps, "
    "10 s and 6 s: a softer print; text jobs at 8 steps, 10 s: a doubled object). Seeds 4243-4245 are the re-run's clips, 4246-4262 "
    "sulphur's bench cases ex1-ex6.</p>"
    "<div class='small'>FastH3 task 997 · blx04, Blackhole Galaxy 4x8 · ltx-rt bc83f80b9d3 · /home/sulphur/models/v1/v1tm025.safetensors · "
    "1344x768 · ref2va pipeline · the default arm sets no switch (3 dense forwards, then 5 sparse, tau 1.13) · off switch H3_SOL_ATTN=0 · "
    "blind A/B pictures in blind/ (key apart from them, in the data folder)</div>"
)

if __name__ == "__main__":
    if sys.argv[1] == "whole":
        print("\n".join(c["id"] for c in C.cells() if C.whole(c)))
    elif sys.argv[1] == "left":
        print(*M.left(False))
    else:
        tool = M.T979 / f"{sys.argv.pop(1)}.py"
        sys.argv[0] = str(tool)
        runpy.run_path(str(tool), run_name="__main__")
