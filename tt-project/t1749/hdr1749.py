# hdr1749.py <card file> <our file>: first line "same" when both safetensors headers hold the same tensor names,
# dtypes and shapes, else "differs" and what differs. Reads the headers only; the files are data (run with -I).
import json, struct, sys
def hdr(p):
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))
a, b = hdr(sys.argv[1]), hdr(sys.argv[2])
ma, mb = a.pop("__metadata__", None), b.pop("__metadata__", None)
ka, kb = set(a), set(b)
d = sorted(k for k in ka & kb if (a[k]["dtype"], a[k]["shape"]) != (b[k]["dtype"], b[k]["shape"]))
print("same" if ka == kb and not d else "differs")
print("tensors", len(a), len(b), "only card", len(ka - kb), sorted(ka - kb)[:8], "only ours", len(kb - ka), sorted(kb - ka)[:8])
print("dtype or shape differs", len(d), [(k, a[k]["dtype"], a[k]["shape"], b[k]["dtype"], b[k]["shape"]) for k in d[:6]])
print("metadata card", json.dumps(ma)[:600]); print("metadata ours", json.dumps(mb)[:600])
