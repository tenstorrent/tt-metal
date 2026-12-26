# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Check that a PR comment draft holds no internal hardware detail. Exit 1 and list the lines if it does.

    python3 public_lint.py draft.md

Mechanical check only: a clean result does not prove the text is public. A person still reads it.
"""
import re
import sys

RULES = [
    ("hardware source file", r"\b\w+\.(sv|svh|vh)\b"),
    ("internal path", r"/(proj_sw|proj_soc|tools_vendor)\b"),
    (
        "internal host",
        r"\b(yyz[\w-]*|bgd-lab[\w-]*|aus-license[\w-]*|(wh|bh)-\d+|yyzo-bh-\d+)\b",
    ),
    ("license server", r"\b\d+@[\w.-]+"),
    ("hierarchical signal path", r"\b[a-z_]\w*(\[\d+\])?(\.[a-z_]\w*(\[\d+\])?){3,}\b"),
    ("signal name", r"\b[iou]_[a-z0-9]+(_[a-z0-9]+)+\b"),
    ("simulator internals", r"\b(RTL|waveforms?|fsdb|vcd|Verdi|simv|VCS|Versim)\b"),
    ("internal page", r"atlassian\.net|confluence"),
    (
        "microarchitecture detail",
        r"\b(icaches?|instruction caches?|BTBs?|LFSRs?|arbiters?|crossbars?|round[- ]robin|ptr_reg)\b",
    ),
]


CASELESS = ("simulator internals", "internal page", "microarchitecture detail")


# Links that are public by definition; every other URL is checked like text.
PUBLIC_URL = r"https://github\.com/tenstorrent/[^\s)>\]]*"


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    text = re.sub(PUBLIC_URL, "", open(sys.argv[1]).read())
    hits = []
    for n, line in enumerate(text.splitlines(), 1):
        for name, rx in RULES:
            flags = re.IGNORECASE if name in CASELESS else 0
            for m in re.finditer(rx, line, flags):
                hits.append(f"{sys.argv[1]}:{n}: {name}: {m.group(0)!r}")
    print("\n".join(hits) or "public_lint: clean")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()
