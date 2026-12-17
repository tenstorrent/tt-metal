#!/usr/bin/env python3
"""task 2065: the 10 at once rows of both arms, printed by task 2058's b10rows2058.py (unchanged logic) over a view
of this task's folders: (first submit to last end) / 10 beside the single-clip row of the same arm, the gap by stage.

usage: b10rows2065.py <bt|be> [--json]
"""
import json
import sys
import types
from pathlib import Path

Q = Path("/home/smarton/fasth3/data/t2065")
SRC = Path("/home/smarton/fasth3/tt-metal/tt-project/t2058/b10rows2058.py")


def tried(phase):
    c = Q / "out" / f"complete-{phase}"
    return Q / "out" / f"{phase}-{c.read_text().split()[1]}" if c.exists() else None


def view():
    v = Q / "view10"
    (v / "bx").mkdir(parents=True, exist_ok=True)
    singles = [l for p in ("st", "se") if tried(p) for l in (tried(p) / "results.jsonl").read_text().splitlines()]
    for arm in ("nosink", "sink"):
        (v / arm).mkdir(exist_ok=True)
        (v / arm / "results.jsonl").write_text("".join(l + "\n" for l in singles if json.loads(l)["label"] == arm))
    batch = [l for p in ("bt", "be") if tried(p) for l in (tried(p) / "batch.jsonl").read_text().splitlines()]
    (v / "bx" / "batch.jsonl").write_text("".join(l + "\n" for l in batch))
    return v


def main():
    mod = types.ModuleType("b10rows2058")
    exec(compile(SRC.read_text(), str(SRC), "exec"), mod.__dict__)
    mod.Q = view()
    mod.SINGLE = {("bx", "nosink"): "nosink", ("bx", "sink"): "sink"}
    mod.NAME = {"nosink": "his Sol settings, without the key", "sink": "his Sol settings + H3_SOL_SINKS=1"}
    mod.MODEL = {"bx": "HyperFlow 8 forwards"}
    sys.argv = ["b10rows2065.py", "bx"] + sys.argv[1:]
    return mod.main()


if __name__ == "__main__":
    sys.exit(main())
