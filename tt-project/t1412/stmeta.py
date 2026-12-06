"""Print the metadata of a safetensors file (header only), each value cut to N characters."""
import json, struct, sys

path, n = sys.argv[1], int(sys.argv[2])
with open(path, "rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    meta = json.loads(f.read(size)).get("__metadata__") or {}
for k in sorted(meta):
    v = meta[k]
    print(f"{k} ({len(v)} chars): {v[:n]!r}")
