#!/bin/bash
# Task 1409: the O8 row. Reads dynamic_degree of H4x's 3 orbit clips from the scoring logs (fasth3-score --exabox --list),
# writes "O8" into rows/look.json, re-runs the judge and writes rows/motion.txt. Exits 3 while a clip has no VB line.
set -eu
P=/home/smarton/fasth3/private/mystic-h4x
cd /home/smarton/fasth3/tt-metal/tt-project
/home/smarton/fasth3/tt-metal/python_env/bin/python -I -B - $P <<'PYEOF'
import json, sys
from pathlib import Path

P = Path(sys.argv[1])
vals, missing = [], []
for seed in (42, 43, 44):
    lines = [l for l in (P / f"vb/mys-ex6-10-H4x-s{seed}.dd.log").read_text().splitlines() if l.startswith("VB ")]
    if not lines:
        missing.append(seed)
        continue
    row = json.loads(lines[-1][3:])
    assert row["tag"] == f"mys-ex6-10-H4x-s{seed}", row
    vals.append(float(row["dynamic_degree"]))
if missing:
    print(f"T1409_MOTION no VB line yet for seeds {missing}")
    sys.exit(3)
look = json.loads((P / "rows/look.json").read_text())
look["O8"] = vals
tmp = P / "rows/look.json.new"
tmp.write_text(json.dumps(look, indent=1) + "\n")
tmp.rename(P / "rows/look.json")
mean = sum(vals) / 3
holds = mean >= 1.00 - 0.10
(P / "rows/motion.txt").write_text(
    f"O8 dynamic_degree (VBench, raw export) of H4x's 3 orbit clips, seeds 42/43/44: {vals[0]:g}, {vals[1]:g}, {vals[2]:g}; mean {mean:.2f}. "
    f"Served request (task 1405's row): 1, 1, 1; mean 1.00. Bar: not lower by more than 0.10 => {'holds' if holds else 'MISS'}\n")
print((P / "rows/motion.txt").read_text().strip())
PYEOF
bash t1409/post1409.sh judge > /dev/null
grep -m 2 "O8 \|VERDICT" $P/rows/orbit.txt
