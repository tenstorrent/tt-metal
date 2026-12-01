import json, struct, sys
for p in sys.argv[1:]:
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    keys = sorted(h)
    t = [k for k in keys if "adaln_t" in k or "time" in k.lower() or "adaln_basis" in k or "adaln_mean" in k or "temb" in k]
    print(p, len(keys), "keys; time/adaln-table keys:", [(k, h[k]["shape"], h[k]["dtype"]) for k in t][:12])
    print("  blocks.0.adaln_proj.linear.weight", h.get("blocks.0.adaln_proj.linear.weight", {}).get("shape"), "dtypes", sorted({v["dtype"] for v in h.values()}), "meta keys", list(meta)[:8])
    print("  top-level prefixes", sorted({k.split(".")[0] for k in keys})[:40])
