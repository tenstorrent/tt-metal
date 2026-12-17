# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Line-diff of a namespace copy of main's matmul LLK against its original, kept as data.

The copies (mm_main_rm, mm_main) are main's code in their own namespace. The originals change with
every lever of the matmul work, the copies do not: a fix to an original reaches the copy only by hand.
The difference between a copy and its original is therefore frozen as data (one entry per hunk, with the
reason the hunk exists). A hunk that is not in the data, or a recorded hunk that is gone, fails the test.

``python matmul_copy_drift.py <data.json> --print`` prints the current hunks as JSON entries, to be given
a reason when a change of an original or of a copy is intended.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import sys
from pathlib import Path

TT_METAL = Path(__file__).resolve().parents[4]


def _lines(path: Path) -> list[str]:
    return [line.rstrip() for line in path.read_text().splitlines()]


def hunks(original: Path, copy: Path) -> list[dict]:
    a, b = _lines(original), _lines(copy)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
        None, a, b, autojunk=False
    ).get_opcodes():
        if tag == "equal":
            continue
        text = "\n".join(a[i1:i2]) + "\n=>\n" + "\n".join(b[j1:j2])
        out.append(
            {
                "original_first_line": a[i1] if i2 > i1 else "",
                "copy_first_line": b[j1] if j2 > j1 else "",
                "original_lines": i2 - i1,
                "copy_lines": j2 - j1,
                "sha256": hashlib.sha256(text.encode()).hexdigest()[:16],
            }
        )
    return out


def load(data_file: Path) -> dict:
    return json.loads(data_file.read_text())


def diff_against_data(pair: dict) -> tuple[list[str], list[str]]:
    """(hunks present but not recorded, hunks recorded but gone) for one pair of the data file."""
    now = {
        h["sha256"]: h
        for h in hunks(TT_METAL / pair["original"], TT_METAL / pair["copy"])
    }
    frozen = {h["sha256"]: h for h in pair["hunks"]}

    def describe(h):
        return f'{h["sha256"]}: original "{h["original_first_line"]}" ({h["original_lines"]} lines) -> copy "{h["copy_first_line"]}" ({h["copy_lines"]} lines)'

    new = [describe(h) for k, h in now.items() if k not in frozen]
    gone = [describe(h) for k, h in frozen.items() if k not in now]
    return new, gone


if __name__ == "__main__":
    data = load(Path(sys.argv[1]))
    for name, pair in data["pairs"].items():
        print(name)
        for h in hunks(TT_METAL / pair["original"], TT_METAL / pair["copy"]):
            print("   ", json.dumps(h))
