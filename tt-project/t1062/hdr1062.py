"""Print a safetensors header: metadata, tensor count, dtypes, and the shapes of the non-block tensors."""
import json, struct, sys, collections

def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))

if __name__ == "__main__":
    for path in sys.argv[1:]:
        h = header(path)
        meta = h.pop("__metadata__", {}) or {}
        print("==", path, "tensors", len(h))
        for k, v in meta.items():
            print("  meta", k, "=", str(v)[:1500])
        print("  dtypes", dict(collections.Counter(v["dtype"] for v in h.values())))
        for k in sorted(h):
            if not (k.startswith("blocks.") and not k.startswith("blocks.0.")) and not k.startswith("token_refiner.blocks.1"):
                print("  ", k, h[k]["dtype"], h[k]["shape"])
