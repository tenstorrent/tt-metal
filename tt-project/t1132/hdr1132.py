# safetensors header only: metadata, tensor count, key families, dtypes, rank; never loads tensors
import json, struct, sys, collections
for p in sys.argv[1:]:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {}) or {}
    print("##", p.split("/")[-1], "header bytes", n, "tensors", len(h))
    for k, v in sorted(meta.items()):
        v = str(v)
        print("   meta", k, "=", v if len(v) < 700 else v[:700] + " ...(%d chars)" % len(v))
    dt = collections.Counter(t["dtype"] for t in h.values())
    print("   dtypes", dict(dt))
    suf = collections.Counter(k.rsplit(".", 2)[-2] + "." + k.rsplit(".", 1)[-1] if k.count(".") > 1 else k for k in h)
    print("   key endings", dict(suf.most_common(12)))
    pre = collections.Counter(k.split(".")[0] for k in h)
    print("   key starts", dict(pre.most_common(8)))
    ranks = collections.Counter()
    for k, t in h.items():
        if "lora_A" in k or "lora_down" in k:
            ranks[t["shape"][0]] += 1
    print("   ranks (lora_A rows)", dict(ranks))
    al = [k for k in h if "alpha" in k.lower()]
    print("   alpha tensors", len(al), al[:3])
    other = [k for k in h if "lora" not in k.lower()]
    print("   non-lora tensors", len(other), other[:12])
