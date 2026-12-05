#!/usr/bin/env python3
"""Task 1325 step 5, second read: the nodes of the card's workflows that sit after the decode, with their widget values.
Run as `python3 -I cardnodes.py <workflow.json> ...`: the card files are untrusted data and are only read.
A workflow json is one line, so a place in it is given as file:line and the character offset of the node's `"id":N,"type":`."""
import json
import re
import sys
from pathlib import Path

PICK = re.compile(r"postprocess|upscal|decode|save|createvideo|combine|preview|sharp|grain|rife|interpol|color|filter|blur|imagescale", re.I)


def groups(d):
    yield "top", d
    for g in d.get("definitions", {}).get("subgraphs", []):
        if isinstance(g, dict):
            yield "subgraph '%s'" % g.get("name"), g


for p in map(Path, sys.argv[1:]):
    t = p.read_text(errors="replace")
    d = json.loads(t)
    print(f"-- {p} ({len(t.splitlines())} line(s), {len(t)} characters)")
    for where, g in groups(d):
        for n in g.get("nodes", []):
            ty, ti = str(n.get("type")), str(n.get("title") or "")
            named = n.get("widgets_values_named")
            keys = " ".join(i.get("name", "") for i in n.get("inputs", []) if isinstance(i, dict))
            if not (PICK.search(ty) or PICK.search(ti) or PICK.search(keys)):
                continue
            m = re.search(r'"id":\s*%s,\s*"type":\s*"%s"' % (re.escape(str(n.get("id"))), re.escape(ty)), t)
            off = m.start() + 1 if m else None
            line = t.count("\n", 0, m.start()) + 1 if m else None
            ins = {i.get("name"): i.get("link") for i in n.get("inputs", []) if isinstance(i, dict) and i.get("link") is not None}
            print(f"   {p.name}:{line} char {off} | {where} | node {n.get('id')} {ty} '{ti}' mode {n.get('mode', 0)}")
            print(f"      linked inputs: {ins}")
            print(f"      widgets: {json.dumps(named if named is not None else n.get('widgets_values'))[:600]}")
