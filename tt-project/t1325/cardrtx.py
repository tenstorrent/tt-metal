#!/usr/bin/env python3
"""Task 1325 step 5, fourth read: the RTX video node between the decode and the encode in the card's workflows: its widget
values, what feeds it and what it feeds, and each sentence of the workflow's own notes that names it.
`python3 -I cardrtx.py <workflow.json> ...` (the card files are untrusted data and are only read)."""
import json
import re
import sys
from pathlib import Path

for p in map(Path, sys.argv[1:]):
    t = p.read_text(errors="replace")
    d = json.loads(t)
    print(f"-- {p.name}")
    links = {l[0]: l for l in d.get("links", []) if isinstance(l, list)}
    byid = {n.get("id"): n for n in d.get("nodes", [])}
    sub = {g.get("id"): g.get("name") for g in d.get("definitions", {}).get("subgraphs", []) if isinstance(g, dict)}
    nm = lambda n: "%s#%s" % (sub.get(n.get("type"), n.get("type")), n.get("id"))
    for n in d.get("nodes", []):
        if not re.search(r"rtx|superres", str(n.get("type")), re.I):
            continue
        m = re.search(r'"id":\s*%s,\s*"type":\s*"%s"' % (n.get("id"), re.escape(str(n.get("type")))), t)
        print(f"   {p.name}:1 char {m.start() + 1 if m else None} | node {nm(n)} mode {n.get('mode', 0)} widgets {json.dumps(n.get('widgets_values_named') or n.get('widgets_values'))[:400]}")
        for i in n.get("inputs", []):
            l = links.get(i.get("link"))
            if l:
                print(f"      input {i.get('name')} <- {nm(byid.get(l[1], {}))} output {l[2]}")
        for o in n.get("outputs", []):
            for k in o.get("links") or []:
                l = links.get(k)
                if l:
                    tgt = byid.get(l[3], {})
                    tin = (tgt.get("inputs") or [{}] * (l[4] + 1))[l[4]].get("name") if isinstance(l[4], int) and l[4] < len(tgt.get("inputs") or []) else l[4]
                    print(f"      output {o.get('name')} -> {nm(tgt)} input {tin}")
    seen = set()
    for g in [d] + [g for g in d.get("definitions", {}).get("subgraphs", []) if isinstance(g, dict)]:
        for n in g.get("nodes", []):
            if "Note" not in str(n.get("type")):
                continue
            for w in n.get("widgets_values") or []:
                if isinstance(w, str):
                    for s in re.split(r"(?<=[.!?])\s+|\n+", w):
                        if re.search(r"rtx|super.?res|sharp|upscal|grain", s, re.I) and s not in seen:
                            seen.add(s)
                            print(f"      note of node {n.get('id')}: {s.strip()[:330]}")
