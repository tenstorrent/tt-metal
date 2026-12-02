"""Read a safetensors header only (no tensor data). Usage: hdr.py FILE [--json OUT]"""
import json, struct, sys


def read_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    return h, meta, 8 + n


if __name__ == "__main__":
    h, meta, off = read_header(sys.argv[1])
    print("tensors", len(h), "data offset", off)
    print("metadata keys", sorted(meta))
    for k, v in sorted(meta.items()):
        s = str(v)
        print("  META", k, "=", s[:600] + ("..." if len(s) > 600 else ""))
    dt = {}
    for k, v in h.items():
        dt[v["dtype"]] = dt.get(v["dtype"], 0) + 1
    print("dtypes", dt)
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        json.dump({k: [v["dtype"], v["shape"]] for k, v in h.items()}, open(out, "w"))
