#!/usr/bin/env python3
"""Whether a commit holds most of a head's own change, decided by the harness's rule (ttp.landed._holds_part).
usage: holds.py <head> <sha> [<sha>...]   read-only; run from a worktree of the project."""
import sys
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[3] / "harness" / "runtime"
# The paths the project keeps off its push branch (delivery.push_exclude_paths): the rule does not judge them.
EXCL = ("tmp", "tt-project", "NOTES.md", "*/NOTES.md", "READY_*.md", "scratch")


def main():
    sys.path.insert(0, str(HARNESS))
    from ttp.landed import _holds_part

    head = sys.argv[1]
    for sha in sys.argv[2:]:
        verdict = "holds" if _holds_part(Path("."), head, sha, EXCL) else "does NOT hold"
        print(f"head {head[:12]} at {sha[:12]}: {verdict}")


main()
