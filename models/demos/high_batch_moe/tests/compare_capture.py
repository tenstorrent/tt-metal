# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Compare two captures of tests/test_capture.py (before and after a refactor):

    python3 compare_capture.py BASE.json NEW.json OLD_PKG_DIR NEW_PKG_DIR


Every launch must match exactly (io addresses, programs, kernels, args, CBs, semaphores) except for the index
defines kernel_args adds. For each kernel launch of the new capture, its own index defines are substituted into the new
kernel source, which must then equal the old source (comments and whitespace aside)."""
import json
import os
import re
import sys

base, new = (json.load(open(p)) for p in sys.argv[1:3])
old_dir, new_dir = sys.argv[3:5]
# The defines the new package adds that only name a value (kernel_args' index defines, and the chip layout's):
# substituted into the new source before comparing it with the old.
NAMED, FILETABLE = set(), {}
if os.path.exists(os.path.join(new_dir, "kernel_args.py")):
    _ka = {}
    exec(open(os.path.join(new_dir, "kernel_args.py")).read(), _ka)
    NAMED = {d for v in _ka.values() if isinstance(v, _ka["Layout"]) for d, _ in v.defines()} | set(
        _ka["CONSTANT_DEFINES"]
    )
    # (a file's own layouts: the values of names in #if branches this launch does not compile)
    FILETABLE = {f: dict(_ka["defines"](*ls), **_ka["CONSTANT_DEFINES"]) for f, ls in _ka["FILES"].items()}


class INDEX:
    match = staticmethod(lambda name: name in NAMED)


def strip(text):
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//[^\n]*", " ", text)
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"([(<,\[])0\+", r"\1", text)
    return re.sub(r"\+0([)>,\]])", r"\1", text)


def includes(src, d):
    out, todo = [], [src]
    while todo:
        f = todo.pop()
        if f in out or not os.path.exists(os.path.join(d, "kernels", f)):
            continue
        out.append(f)
        todo += re.findall(r'#include "([a-z0-9_]+\.hpp)"', open(os.path.join(d, "kernels", f)).read())
    return out


problems, checked = [], set()
for cap in (base, new):
    if cap.get("_unreadable"):
        problems.append(f"capture has unreadable values: {cap['_unreadable']}")
cases = [t for t in base if not t.startswith("_")]
for tag in cases:
    if tag not in new:
        problems.append(f"{tag}: missing in new")
        continue
    a, b = base[tag]["launches"], new[tag]["launches"]
    if base[tag]["y"] != new[tag]["y"]:
        problems.append(f"{tag}: output differs")
    if len(a) != len(b):
        problems.append(f"{tag}: {len(a)} launches vs {len(b)}")
    for i, (la, lb) in enumerate(zip(a, b)):
        if la["io"] != lb["io"]:
            problems.append(f"{tag} launch {i}: io addresses differ")
        pa, pb = la["programs"], lb["programs"]
        if isinstance(pa, str) or isinstance(pb, str) or len(pa) != len(pb):
            if pa != pb:
                problems.append(f"{tag} launch {i}: programs differ in shape")
            continue
        for j, ((ra, xa), (rb, xb)) in enumerate(zip(pa, pb)):
            where = f"{tag} launch {i} program {j} {ra}"
            if ra != rb or xa["cbs"] != xb["cbs"] or xa["sems"] != xb["sems"]:
                problems.append(f"{where}: range/CBs/semaphores differ")
            if len(xa["kernels"]) != len(xb["kernels"]):
                problems.append(f"{where}: kernel count differs")
                continue
            for ka, kb in zip(xa["kernels"], xb["kernels"]):
                w = f"{where} {ka['src']}"
                for key in ("src", "ct", "named", "cores", "config") + (
                    () if os.environ.get("SKIP_RT") else ("rt", "crt")
                ):
                    if ka[key] != kb[key]:
                        problems.append(f"{w}: {key} differs")
                da = [tuple(d) for d in ka["defines"]]
                db = [tuple(d) for d in kb["defines"] if not INDEX.match(d[0])]
                if da != db:
                    problems.append(f"{w}: defines differ {da} vs {db}")
                table = {d[0]: d[1] for d in kb["defines"]}
                key = (kb["src"], tuple(sorted(table.items())))
                if key in checked:
                    continue
                checked.add(key)
                for f in includes(kb["src"], new_dir):
                    newsrc = open(os.path.join(new_dir, "kernels", f)).read()
                    table = dict(FILETABLE.get(f, {}), **{d[0]: d[1] for d in kb["defines"]})
                    sub = re.sub(
                        r"\b[A-Z][A-Z0-9_]*\b",
                        lambda m: table.get(m.group(0), m.group(0)) if INDEX.match(m.group(0)) else m.group(0),
                        newsrc,
                    )
                    if strip(sub) != strip(open(os.path.join(old_dir, "kernels", f)).read()):
                        problems.append(f"{w}: {f} with this launch's index defines differs from the old source")
print(
    "\n".join(problems[:60])
    or f"identical: {len(cases)} cases, {sum(len(base[t]['launches']) for t in cases)} launches, {len(checked)} kernel/define pairs checked"
)
sys.exit(1 if problems else 0)
