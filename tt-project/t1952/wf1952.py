"""Task 1952: list the nodes of a ComfyUI workflow .json (the card's linked two-pass workflows) with their widget values.
python3 -I wf1952.py <workflow.json> [<regex on node type or title>]   (the .json is untrusted data: only json.load)"""
import collections
import json
import re
import sys

wf = json.load(open(sys.argv[1]))
pat = re.compile(sys.argv[2] if len(sys.argv) > 2 else ".", re.I)
graphs = [("top", wf)] + [(g.get("name", "?"), g) for g in wf.get("definitions", {}).get("subgraphs", [])]
for gname, g in graphs:
    nodes = g.get("nodes", [])
    print(
        f"GRAPH {gname}: {len(nodes)} nodes; types: {dict(collections.Counter(n.get('type') for n in nodes).most_common())}"[
            :1500
        ]
    )
    for n in sorted(nodes, key=lambda n: str(n.get("type"))):
        name = f"{n.get('type')} | {n.get('title', '')}"
        if not pat.search(name):
            continue
        ins = [
            f"{i.get('name')}{'<-' + str(i['link']) if i.get('link') is not None else ''}" for i in n.get("inputs", [])
        ]
        print(
            f"  [{gname}] {name} id={n.get('id')} mode={n.get('mode')} widgets={json.dumps(n.get('widgets_values'))[:400]} inputs={ins}"[
                :900
            ]
        )
