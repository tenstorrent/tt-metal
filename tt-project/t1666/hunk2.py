#!/usr/bin/env python3
"""Second hunk of tt-project/t1658/driver.diff for a driver whose test_t1205 is not the file's last block (patch(1)
refuses the hunk there) or calls _run_plan: the same lines, taken from the diff itself, put in by exact match.
usage: hunk2.py <driver.py>  (hunk 1 already applied)"""
import re, sys
from pathlib import Path

diff = (Path(__file__).resolve().parent.parent / "t1658" / "driver.diff").read_text().rstrip("\n").split("\n")
starts = [i for i, l in enumerate(diff) if l.startswith("@@")]
h = [l or " " for l in diff[starts[1] + 1 :]]  # a blank context line may have lost its space
old = "\n".join(l[1:] for l in h if l[0] in " -") + "\n"
new = "\n".join(l[1:] for l in h if l[0] in " +") + "\n"
p = Path(sys.argv[1])
s = p.read_text()
call = "_run(mesh_device)"
if old not in s:
    call = "_run_plan(mesh_device)"
    old, new = old.replace("_run(mesh_device)", call), new.replace("_run(mesh_device)", call)
if s.count(old) != 1:
    sys.exit(f"hunk2: NOT written, the old block is there {s.count(old)} time(s) in {p}")
p.write_text(s.replace(old, new))
print(f"hunk2: written {p} (call {call})")
