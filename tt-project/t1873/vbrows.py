"""vbrows.py (task 1873): the VBench rows of cell A-fl (task 1857's clips) as a table. CPU only, reads logs.
Run: python vbrows.py [--write]
Reads /home/smarton/fasth3/data/t1857/vb/A-fl-<arm>-s<seed>.log (written by fasth3-score --list), takes the last
`VB {json}` line of each and prints one markdown table: a row per seed and arm, a column per dimension. Exit 1 while
a log has no VB line. --write also puts the table into /home/smarton/fasth3/private/fl2v-ref/CELLS-base.md, right
after task 1857's line 'List ready: ...vb/list.txt' (once: it refuses when the marker of this script is there)."""
import json
import sys
from pathlib import Path

VB = Path("/home/smarton/fasth3/data/t1857/vb")
CELLS = Path("/home/smarton/fasth3/private/fl2v-ref/CELLS-base.md")
MARK = "VBench rows of cell A-fl (added by task #1873"
NAME = {"tw": "4-step twin", "s7": "arm (s7)"}


def flat(d, pre=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{pre}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[pre + k] = v
    return out


rows, missing = [], []
for seed in (42, 43, 44):
    for arm in ("tw", "s7"):
        p = VB / f"A-fl-{arm}-s{seed}.log"
        vb = [l for l in (p.read_text(errors="replace").splitlines() if p.exists() else []) if l.startswith("VB ")]
        if not vb:
            missing.append(p.name)
            continue
        rows.append((seed, arm, flat(json.loads(vb[-1][3:]))))
if missing:
    print("no VB line yet in: " + ", ".join(missing))
    sys.exit(1)
cols = sorted({k for _, _, d in rows for k in d})
md = ["| seed | arm | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 2)]
for seed, arm, d in rows:
    md.append(f"| {seed} | {NAME[arm]} | " + " | ".join(f"{d[c]:.4f}" if c in d else "-" for c in cols) + " |")
text = "\n".join(md)
print(text)
if "--write" in sys.argv:
    t = CELLS.read_text()
    if MARK in t:
        sys.exit("already written")
    key = "`/home/smarton/fasth3/data/t1857/vb/list.txt`."
    i = t.index(key) + len(key)
    stamp = sys.argv[sys.argv.index("--write") + 1] if len(sys.argv) > sys.argv.index("--write") + 1 else ""
    CELLS.write_text(t[:i] + f"\n- {MARK}{', ' + stamp if stamp else ''}; equal encodes, CPU scoring through "
                     "`fasth3-score --list`, one row per clip):\n\n" + text + "\n" + t[i:])
