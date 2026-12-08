#!/usr/bin/env python3
"""Task 1495: read the card's workflow file (data, not code) and print each node's type, widget values and where its
inputs come from. Run with `python3 -I -B wf1495.py <workflow.json> [node id ...]`."""
import json
import sys

wf = json.load(open(sys.argv[1]))
only = set(sys.argv[2:])
nodes = {str(n["id"]): n for n in wf["nodes"]}
links = {}
for l in wf.get("links", []):
    if isinstance(l, dict):
        links[l["id"]] = (str(l["origin_id"]), l["origin_slot"])
    else:
        links[l[0]] = (str(l[1]), l[2])
for nid, n in sorted(nodes.items(), key=lambda kv: int(kv[0])):
    if only and nid not in only:
        continue
    ins = []
    for i in n.get("inputs", []):
        src = links.get(i.get("link"))
        if src:
            ins.append(f"{i['name']}<-{src[0]}({nodes[src[0]]['type']}).{src[1]}")
        elif "widget" not in i:
            ins.append(f"{i['name']}<-none")
    mode = {0: "", 2: " MUTED", 4: " BYPASSED"}.get(n.get("mode", 0), f" mode{n.get('mode')}")
    title = n.get("title", "")
    print(f"{nid} {n['type']}{mode} '{title}' widgets={json.dumps(n.get('widgets_values'))[:300]} | {'; '.join(ins)}")
