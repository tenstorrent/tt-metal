# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Per-function diff of two objdump -d listings, with addresses ignored.

python3 fdiff.py base.math.dis head.math.dis [show]

A branch inside a function compares by the index of the instruction it lands on; a call
compares by the name of the function it calls. Output per function: '-'/'+' only on one side,
'~' different code, '?' only lui immediates differ (profiler zone IDs, or a real constant
such as a MOP word: read it with 'show').
"""
import difflib
import re
import sys

TARGET = re.compile(r"\b([0-9a-f]+)\s+<([^>+]+)(\+0x[0-9a-f]+)?>")


def parse(path):
    raw, cur = {}, None
    for line in open(path):
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if m:
            cur = raw.setdefault(m.group(1), [])
            continue
        m = re.match(r"^\s+([0-9a-f]+):\s+[0-9a-f]+\s+(\S+)\s*(.*)$", line)
        if m and cur is not None:
            cur.append(
                (int(m.group(1), 16), m.group(2), re.sub(r"\s*#.*$", "", m.group(3)))
            )
    funcs = {}
    for name, insns in raw.items():
        index = {addr: i for i, (addr, _, _) in enumerate(insns)}

        def target(m, name=name, index=index):
            addr = int(m.group(1), 16)
            if m.group(2) == name and addr in index:
                return f"@{index[addr]}"
            return f"<{m.group(2)}>"

        funcs[name] = [
            f"{op} {TARGET.sub(target, arg)}".strip() for _, op, arg in insns
        ]
    return funcs


def only_lui(x, y):
    """True when every difference is a lui with the same register and another immediate."""
    if len(x) != len(y):
        return False
    for i, j in zip(x, y):
        if i != j and not (
            i.startswith("lui ")
            and j.startswith("lui ")
            and i.split(",")[0] == j.split(",")[0]
        ):
            return False
    return True


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    a, b = parse(sys.argv[1]), parse(sys.argv[2])
    show = len(sys.argv) > 3
    for f in sorted(set(a) | set(b)):
        x, y = a.get(f), b.get(f)
        if x == y:
            continue
        if x is None or y is None:
            print(f"{'+' if x is None else '-'} {f} ({len(x or y)} instructions)")
            continue
        if only_lui(x, y):
            print(f"? {f}: only lui immediates differ (zone IDs or constants)")
        else:
            print(f"~ {f}: {len(x)} -> {len(y)} instructions")
        if show:
            for d in difflib.unified_diff(x, y, lineterm="", n=1):
                print("    " + d)


if __name__ == "__main__":
    main()
