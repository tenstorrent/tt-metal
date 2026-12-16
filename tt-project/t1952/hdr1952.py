"""Task 1952: compare the safetensors headers of two transformer files (keys, shapes, dtypes); reads only the header."""
import json
import struct
import sys


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert n < 64 << 20, n
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    return h, meta, n


a, ma, na = header(sys.argv[1])
b, mb, nb = header(sys.argv[2])
only_a = sorted(set(a) - set(b))
only_b = sorted(set(b) - set(a))
diff = sorted(k for k in set(a) & set(b) if (a[k]["shape"], a[k]["dtype"]) != (b[k]["shape"], b[k]["dtype"]))
size = lambda h: max(v["data_offsets"][1] for v in h.values())
print(
    f"keys {len(a)} / {len(b)}; only in first {len(only_a)}; only in second {len(only_b)}; shape or dtype differs {len(diff)}"
)
print(f"header bytes {na} / {nb}; data bytes {size(a)} / {size(b)}")
for name, ks in (("only first", only_a), ("only second", only_b), ("differs", diff)):
    for k in ks[:6]:
        print(f"  {name}: {k} {a.get(k, {}).get('shape')} {b.get(k, {}).get('shape')}")
print("metadata keys", sorted(ma)[:8], "/", sorted(mb)[:8])
