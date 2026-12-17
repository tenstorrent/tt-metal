#!/usr/bin/env python3
"""task 2065: side-by-side clips of the sinks pair, made with task 2058's pair2058.py (unchanged logic).

Left: arm nosink (his Sol settings, without the key). Right: arm sink (the same + H3_SOL_SINKS=1). Beside them
task 2058's dense as-served clip (arm ohd): its own pair with the left arm and the grid of all three.
Each side is 1344 px wide (the frames as rendered), with lossless frames (ffv1) and a manifest with hashes.
Output: /home/smarton/fasth3/private/t2065/pairs/<token>/.

usage: pair2065.py <st|se> <seed>     (run through fasth3-cpu)
"""
import os
import sys
import types
from pathlib import Path

Q = Path("/home/smarton/fasth3/data/t2065")
D58 = Path("/home/smarton/fasth3/data/t2058/out")
SRC = Path("/home/smarton/fasth3/tt-metal/tt-project/t2058/pair2058.py")
CASE = {"st": "st1-n243-t", "se": "ex4-n243-e"}
SOL = "HyperFlow 8 forwards, Sol tau 1.25, every forward and block sparse"


def view(phase, token):
    """A folder laid out as pair2058.py reads it (out/<arm>/<arm>-<token>.*), made of links."""
    d = Q / "out" / f"{phase}-{(Q / 'out' / f'complete-{phase}').read_text().split()[1]}"
    v = Q / "view"
    for arm in ("nosink", "sink"):
        (v / "out" / arm / "frames").mkdir(parents=True, exist_ok=True)
        links = {
            v / "out" / arm / f"{arm}-{token}.json": d / f"{arm}-{token}.json",
            v / "out" / arm / f"{arm}-{token}.audio.npy": d / f"{arm}-{token}.audio.npy",
            v / "out" / arm / "frames" / f"{arm}-{token}.yuv": d / "frames" / f"{arm}-{token}.yuv",
            v / "out" / arm / "setup.jsonl": d / "setup.jsonl",
        }
        for link, target in links.items():
            if link.is_symlink():
                link.unlink()
            link.symlink_to(target)
    for link, target in {v / "out" / "ohd": D58 / "ohd", v / "job": Q / "job"}.items():
        if not link.is_symlink():
            link.symlink_to(target)
    return v


def main():
    phase, seed = sys.argv[1], sys.argv[2]
    token = f"{CASE[phase]}-s{seed}"
    os.environ["T2058_Q"] = str(view(phase, token))
    os.environ["T2058_P"] = "/home/smarton/fasth3/private/t2065"
    mod = types.ModuleType("pair2058")
    mod.__file__ = str(SRC)
    # the left clip here is arm A of the pair, not a baseline: the dense clip is what both are read against
    exec(compile(SRC.read_text().replace('"baseline: "', '"left: "'), str(SRC), "exec"), mod.__dict__)
    mod.LABELS.update(
        {
            "nosink": f"A: ours ltx-rt 11f4a102, {SOL}, without the key (sinks off)",
            "sink": f"B: ours ltx-rt 11f4a102, {SOL}, H3_SOL_SINKS=1 (front rows exact)",
            "ohd": "dense: ours ltx-rt 0f426385, HyperFlow 8 forwards, as served (task 2058)",
        }
    )
    sys.argv = ["pair2065.py", token, "--arms", "nosink,sink,ohd", "--base", "nosink"]
    return mod.main()


if __name__ == "__main__":
    sys.exit(main())
