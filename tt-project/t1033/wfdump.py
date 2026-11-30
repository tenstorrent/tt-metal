"""Print a ComfyUI workflow's nodes (id, type, title, mode, widget values) and who feeds each input. Read-only."""
import json, sys

wf = json.load(open(sys.argv[1]))
pat = [s.lower() for s in sys.argv[2:]]


def dump(nodes, links, indent=""):
    src = {}
    for l in links:
        if isinstance(l, dict):
            src[l["id"]] = (l["origin_id"], l["origin_slot"])
        else:
            src[l[0]] = (l[1], l[2])
    byid = {n["id"]: n for n in nodes}
    for n in sorted(nodes, key=lambda n: n["id"]):
        title = n.get("title") or ""
        text = f'{n["type"]} {title}'.lower()
        if pat and not any(p in text for p in pat):
            continue
        ins = []
        for i in n.get("inputs", []):
            if i.get("link") is not None and i["link"] in src:
                o, s = src[i["link"]]
                on = byid.get(o, {})
                ins.append(f'{i["name"]}<-{o}:{on.get("type", "?")}[{on.get("title", "")}].{s}')
        w = json.dumps(n.get("widgets_values"))[:400]
        print(f'{indent}#{n["id"]} {n["type"]} "{title}" mode={n.get("mode")} w={w}')
        if ins:
            print(f'{indent}    in: ' + "; ".join(ins))


dump(wf["nodes"], wf["links"])
for sg in wf.get("definitions", {}).get("subgraphs", []):
    print(f'== subgraph {sg.get("name")} {sg.get("id")}')
    dump(sg["nodes"], sg["links"], "  ")
