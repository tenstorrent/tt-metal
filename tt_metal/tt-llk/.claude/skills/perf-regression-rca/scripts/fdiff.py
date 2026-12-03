# SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Per-function diff of two objdump -d listings, with addresses, branch targets and profiler zone IDs ignored.

python3 fdiff.py base.math.dis head.math.dis [show]
"""
import difflib
import re
import sys


def parse(path):
    funcs, cur = {}, None
    for line in open(path):
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if m:
            cur = funcs.setdefault(m.group(1), [])
            continue
        m = re.match(r"^\s+[0-9a-f]+:\s+[0-9a-f]+\s+(\S+)\s*(.*)$", line)
        if not (m and cur is not None):
            continue
        op, arg = m.group(1), m.group(2)
        if "_profiler_meta" in arg:  # zone IDs hash the source location
            reg = arg.split(",")[0]
            if cur and cur[-1].startswith(f"lui {reg},"):
                cur[-1] = f"lui {reg},<zone-id>"
            cur.append(f"{op} {reg},<zone-id>")
            continue
        arg = re.sub(r"\s*#.*$", "", arg)
        arg = re.sub(r"\b[0-9a-f]{3,8}\s+<([^>+]+)(\+0x[0-9a-f]+)?>", r"<\1>", arg)
        cur.append(f"{op} {arg}".strip())
    return funcs


def only_constants(x, y):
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
    a, b = parse(sys.argv[1]), parse(sys.argv[2])
    show = len(sys.argv) > 3
    for f in sorted(set(a) | set(b)):
        x, y = a.get(f), b.get(f)
        if x == y:
            continue
        if x is None or y is None:
            print(f"{'+' if x is None else '-'} {f} ({len(x or y)} instructions)")
            continue
        if only_constants(x, y):
            print(f"= {f}: same code, only lui constants differ (profiler zone IDs)")
            continue
        print(f"~ {f}: {len(x)} -> {len(y)} instructions")
        if show:
            for d in difflib.unified_diff(x, y, lineterm="", n=1):
                print("    " + d)


if __name__ == "__main__":
    main()
