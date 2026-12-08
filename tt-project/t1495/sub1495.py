#!/usr/bin/env python3
"""Task 1495: print the nodes and links inside the card workflow's subgraphs (data, not code).
Run with `python3 -I -B sub1495.py <workflow.json> [subgraph name part]`."""
import json
import sys

wf = json.load(open(sys.argv[1]))
want = sys.argv[2] if len(sys.argv) > 2 else ""
for sg in wf.get("definitions", {}).get("subgraphs", []):
    if want and want.lower() not in sg.get("name", "").lower():
        continue
    print(f"== subgraph {sg['id']} '{sg.get('name')}'")
    nodes = {str(n["id"]): n for n in sg["nodes"]}
    ins = {i_: s for i_, s in enumerate(sg.get("inputs", []))}
    outs = {i_: s for i_, s in enumerate(sg.get("outputs", []))}
    print("  inputs:", [f"{k}:{v.get('name')}" for k, v in ins.items()])
    print("  outputs:", [f"{k}:{v.get('name')}" for k, v in outs.items()])
    links = {}
    for l in sg.get("links", []):
        links[l["id"]] = (str(l["origin_id"]), l["origin_slot"], str(l["target_id"]), l["target_slot"])
    def src(lid):
        s = links.get(lid)
        if not s:
            return None
        if s[0] == "-10":
            return f"IN.{ins[s[1]].get('name')}"
        return f"{s[0]}({nodes[s[0]]['type']}).{s[1]}"
    for nid, n in sorted(nodes.items(), key=lambda kv: int(kv[0])):
        ii = []
        for i in n.get("inputs", []):
            s = src(i.get("link"))
            if s:
                ii.append(f"{i['name']}<-{s}")
            elif "widget" not in i:
                ii.append(f"{i['name']}<-none")
        mode = {0: "", 2: " MUTED", 4: " BYPASSED"}.get(n.get("mode", 0), f" mode{n.get('mode')}")
        print(f"  {nid} {n['type']}{mode} '{n.get('title', '')}' widgets={json.dumps(n.get('widgets_values'))[:200]} | {'; '.join(ii)}")
    for k, o in outs.items():
        for lid in o.get("linkIds", []):
            print(f"  OUT.{o.get('name')} <- {src(lid)}")
