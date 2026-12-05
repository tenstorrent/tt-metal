#!/usr/bin/env python3
"""Task 1325 step 5, third read: every node of a card workflow that takes or gives a picture (an IMAGE or VIDEO socket),
so the path from the decode to the saved file is complete. `python3 -I cardimage.py <workflow.json> ...` (read only)."""
import json
import sys
from pathlib import Path

for p in map(Path, sys.argv[1:]):
    d = json.loads(p.read_text(errors="replace"))
    print(f"-- {p.name}")
    gs = [("top", d)] + [("subgraph '%s'" % g.get("name"), g) for g in d.get("definitions", {}).get("subgraphs", []) if isinstance(g, dict)]
    names = {g.get("id"): g.get("name") for _, g in gs[1:]}
    for where, g in gs:
        for n in g.get("nodes", []):
            i = [x.get("name") for x in n.get("inputs", []) if isinstance(x, dict) and x.get("type") in ("IMAGE", "VIDEO") and x.get("link") is not None]
            o = [x.get("name") for x in n.get("outputs", []) if isinstance(x, dict) and x.get("type") in ("IMAGE", "VIDEO") and x.get("links")]
            if i or o:
                ty = str(n.get("type"))
                print(f"   {where} | node {n.get('id')} {names.get(ty, ty)} '{n.get('title') or ''}' mode {n.get('mode', 0)} | in {i} out {o}")
