#!/usr/bin/env python3
"""judge1842.py: the lines of tt-project/t1809/RULE-1809.txt on the 4-forward floor pairs of task 1842.

Tree 721c4cfd08d2 (the ltx-rt tip of 2026-12-13), seeds 42 43 44:
  voice: c4o (the block table's floor off) against c4 (the floor on, as the tip runs a 4-forward job)
  sheet: cs4o against cs4
The table's column "as served" is the floor-off arm here: the one the floor is judged against.
It runs tt-project/t1809/judge1809.py unchanged on <data>/4f (out is a link to ../out) and writes <data>/4f/ROWS-floor.md.
Python's standard library only."""

import importlib.util
import os
import sys

H = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("judge1809", os.path.join(H, "..", "t1809", "judge1809.py"))
j = importlib.util.module_from_spec(spec)
spec.loader.exec_module(j)
j.TREE = "tree-721c4cfd08d2"
j.CELLS = (("voice", "c4o", "c4"), ("sheet", "cs4o", "cs4"))
F = j.D + "/4f"
TITLE = (
    "# ROWS-floor, 4 forwards: task 1842, the block table's floor at 79872 on 4-forward reference jobs, by RULE-1809.txt"
    " (column 'as served' = floor off, arms c4o and cs4o; column 'arm' = floor on, arms c4 and cs4, as the tip runs them)"
)


def main():
    os.makedirs(F, exist_ok=True)
    if not os.path.lexists(F + "/out"):
        os.symlink("../out", F + "/out")
    rc = j.main(F)
    p = F + "/ROWS-floor.md"
    with open(p) as f:
        lines = f.read().split("\n")
    lines[0] = TITLE
    with open(p + ".tmp", "w") as f:
        f.write("\n".join(lines))
    os.replace(p + ".tmp", p)
    return rc


if __name__ == "__main__":
    sys.exit(main())
