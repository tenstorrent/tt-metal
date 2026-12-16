"""Task 1952: print a safetensors file's metadata (header only), each value cut to 300 characters."""
import json, struct, sys

for p in sys.argv[1:]:
    with open(p, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        m = json.loads(f.read(n)).get("__metadata__", {})
    print(p)
    for k in sorted(m):
        print("  ", k, "=", str(m[k])[:300])
