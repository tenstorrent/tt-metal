"""List the node types of a ComfyUI workflow file and the widget values of those matching a pattern."""
import json, re, sys

wf = json.load(open(sys.argv[1]))
pat = re.compile(sys.argv[2], re.I)
nodes = wf.get("nodes", [])
types = {}
for n in nodes:
    types[n.get("type")] = types.get(n.get("type"), 0) + 1
print("types", json.dumps(types, sort_keys=True)[:1500])
for n in nodes:
    if pat.search(str(n.get("type"))):
        print(n.get("id"), n.get("type"), "mode", n.get("mode"), json.dumps(n.get("widgets_values"))[:300], str(n.get("properties", {}).get("cnr_id"))[:60], str(n.get("properties", {}).get("ver"))[:50])
