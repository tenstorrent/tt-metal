"""Print the shapes of the keys of a safetensors file that match a pattern (header only, no tensor is read)."""
import json, re, struct, sys

path, pat = sys.argv[1], re.compile(sys.argv[2])
with open(path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]
    head = json.loads(f.read(n))
meta = head.pop("__metadata__", None)
print("keys", len(head), "metadata keys", sorted(meta)[:12] if meta else None)
dt = {}
for k, v in head.items():
    dt[v["dtype"]] = dt.get(v["dtype"], 0) + 1
print("dtypes", dt)
for k in sorted(head):
    if pat.search(k):
        print(k, head[k]["dtype"], head[k]["shape"])
