"""Compare the safetensors headers of two files (task 1417): metadata keys, tensor names, shapes and dtypes. Reads headers only.
usage: python -I hdr1417.py A.safetensors B.safetensors"""
import json
import struct
import sys


def header(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


ha, hb = header(sys.argv[1]), header(sys.argv[2])
for name, h in (("A", ha), ("B", hb)):
    meta = h.get("__metadata__", {})
    print(name, sys.argv[1 if name == "A" else 2].rsplit("/", 1)[-1], "tensors", len(h) - ("__metadata__" in h),
          "metadata keys", sorted(meta))
    for k, v in sorted(meta.items()):
        print("   ", k, "=", (v[:300] + " ...") if len(v) > 300 else v)
ka, kb = set(ha) - {"__metadata__"}, set(hb) - {"__metadata__"}
print("only in A:", len(ka - kb), sorted(ka - kb)[:20])
print("only in B:", len(kb - ka), sorted(kb - ka)[:20])
diff = [(k, ha[k]["shape"], ha[k]["dtype"], hb[k]["shape"], hb[k]["dtype"]) for k in sorted(ka & kb)
        if ha[k]["shape"] != hb[k]["shape"] or ha[k]["dtype"] != hb[k]["dtype"]]
print("same name, other shape or dtype:", len(diff))
for d in diff[:20]:
    print("   ", d)
for h, name in ((ha, "A"), (hb, "B")):
    outs = {k: (v["shape"], v["dtype"]) for k, v in h.items() if k != "__metadata__" and ("_out" in k or "grid" in k or "proj_out" in k)}
    print(name, "out/grid tensors:", dict(sorted(outs.items())[:12]))
    dt = {}
    for k, v in h.items():
        if k != "__metadata__":
            dt[v["dtype"]] = dt.get(v["dtype"], 0) + 1
    print(name, "dtypes:", dt)
