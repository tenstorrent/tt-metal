"""t1007 (CPU only, read only): how many bytes of file B differ from file A, tensor by tensor (safetensors).
Usage: tensor_diff.py A B OUT.json. Tells how much an rsync of B onto a copy of A has to send."""
import json, mmap, struct, sys

def hdr(p):
    f = open(p, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); return f, 8 + n, h

fa, oa, ha = hdr(sys.argv[1]); fb, ob, hb = hdr(sys.argv[2])
ma = mmap.mmap(fa.fileno(), 0, access=mmap.ACCESS_READ); mb = mmap.mmap(fb.fileno(), 0, access=mmap.ACCESS_READ)
same = diff = only_b = 0; nd = ns = no = 0; names = []
for k, v in hb.items():
    if k == "__metadata__": continue
    b0, b1 = v["data_offsets"]; n = b1 - b0
    a = ha.get(k)
    if a is None or a["data_offsets"][1] - a["data_offsets"][0] != n or a["dtype"] != v["dtype"]:
        only_b += n; no += 1; continue
    a0 = a["data_offsets"][0]
    if ma[oa + a0: oa + a0 + n] == mb[ob + b0: ob + b1]: same += n; ns += 1
    else:
        diff += n; nd += 1
        if len(names) < 40: names.append(k)
out = {"a": sys.argv[1], "b": sys.argv[2], "same_bytes": same, "diff_bytes": diff, "only_b_bytes": only_b,
       "tensors_same": ns, "tensors_diff": nd, "tensors_only_b": no, "only_a_tensors": len([k for k in ha if k not in hb]),
       "meta_a": ha.get("__metadata__"), "meta_b": {k: (v[:200] if isinstance(v, str) else v) for k, v in (hb.get("__metadata__") or {}).items()},
       "first_diff": names}
json.dump(out, open(sys.argv[3], "w"), indent=1); print(json.dumps({k: out[k] for k in list(out)[2:9]}))
