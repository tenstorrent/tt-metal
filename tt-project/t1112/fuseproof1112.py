#!/usr/bin/env python3
"""fuseproof1112.py TURBO LORA STRENGTH OUT.json: the fix candidate's tensors, fused on the host CPU the way
tt-project/t1049/fuse_det.py does (host CPU; the two files are read only, as tensors; only OUT.json is written).

  W = (W_turbo.float() + strength * (B.float() @ A.float())).to(W_turbo.dtype)      one torch thread
for every target of the LoRA file (`diffusion_model.<key>.lora_A/B.weight`, no alpha keys: fuse_det.py's own key
rule and arithmetic), one target at a time. OUT.json holds the sha256 of every fused tensor's bytes, the picks
drive_t1112_cand.py compares in the device job (as handed to the loader), their sums, and the target count by kind.
`fuseproof1112.py --repick OUT.json` only chooses the picks again from the record.
Run with `python -I` through tt-project/harness/bin/fasth3-cpu."""
import hashlib
import json
import os
import re
import sys
import time

import torch
from safetensors import safe_open


def sha_bytes(t):  # the tensor's own bytes, as drive_t1112.py and keyset1112.py hash them
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def kind(key):
    for name, pat in (("attn", r"blocks\.\d+\.attn\."), ("mlp", r"blocks\.\d+\.mlp\."), ("audio", r"audio")):
        if re.search(pat, key):
            return name
    return "other"


def picks(keys):  # the tensors the device job hashes: the first, middle and last MLP target, and every small non-MLP one
    mlp = sorted(k for k in keys if kind(k) == "mlp")
    rest = sorted(k for k in keys if kind(k) != "mlp")
    return ([mlp[0], mlp[len(mlp) // 2], mlp[-1]] if len(mlp) >= 3 else mlp) + rest[:4]


def repick(out):  # OUT.json's picks by the rule above, from the hashes it already holds (no fuse)
    rec = json.load(open(out))
    rec["picks"] = picks(sorted(rec["fused"]))
    with open(out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(out + ".tmp", out)
    for k in rec["picks"]:
        print("FUSEPROOF1112 pick", k, rec["fused"][k]["sha256"], rec["fused"][k]["shape"])


def main(turbo, lora, strength, out):
    torch.set_num_threads(1)  # fuse_det.py: one thread, so the same CPU and torch build give the same bytes
    strength, t0 = float(strength), time.time()
    rec = {"turbo": turbo, "lora": lora, "lora_bytes": os.path.getsize(lora), "strength": strength,
           "arithmetic": "(W.float() + strength * (B.float() @ A.float())).to(W.dtype), one torch thread (t1049/fuse_det.py)",
           "torch": torch.__version__, "fused": {}, "kinds": {}, "ranks": {}, "lora_dtypes": {}}
    with open(lora, "rb") as f:
        rec["lora_sha256"] = hashlib.sha256(f.read()).hexdigest()
    with safe_open(lora, framework="pt") as L, safe_open(turbo, framework="pt") as B:
        pairs = {}
        for k in L.keys():
            m = re.match(r"diffusion_model\.(.*)\.lora_([AB])\.weight$", k)
            assert m, f"not a lora_A/B key: {k}"
            pairs.setdefault(m.group(1) + ".weight", {})[m.group(2)] = k
        base = set(B.keys())
        assert set(pairs) <= base, sorted(set(pairs) - base)[:5]
        assert all(set(p) == {"A", "B"} for p in pairs.values())
        for key in sorted(pairs):
            a, b = L.get_tensor(pairs[key]["A"]), L.get_tensor(pairs[key]["B"])
            rec["lora_dtypes"][str(a.dtype)] = rec["lora_dtypes"].get(str(a.dtype), 0) + 1
            rec["ranks"][str(a.shape[0])] = rec["ranks"].get(str(a.shape[0]), 0) + 1
            t = B.get_tensor(key)
            assert tuple(t.shape) == (b.shape[0], a.shape[1]), (key, t.shape, a.shape, b.shape)
            w = (t.float() + strength * (b.float() @ a.float())).to(t.dtype)
            d = w.double()
            rec["fused"][key] = {"sha256": sha_bytes(w), "before_sha256": sha_bytes(t), "dtype": str(t.dtype),
                                 "shape": list(t.shape), "sum": float(d.sum()), "abs_sum": float(d.abs().sum()),
                                 "differs_from_turbo": not torch.equal(w, t)}
            rec["kinds"][kind(key)] = rec["kinds"].get(kind(key), 0) + 1
    keys = sorted(rec["fused"])
    rec["picks"] = picks(keys)
    rec["targets"] = len(keys)
    rec["differ_from_turbo"] = sum(v["differs_from_turbo"] for v in rec["fused"].values())
    rec["fuse_s"] = round(time.time() - t0, 1)
    rec["pst"] = time.strftime("%H:%M PST %m-%d", time.gmtime(time.time() - 8 * 3600))
    with open(out + ".tmp", "w") as f:
        json.dump(rec, f, indent=1)
    os.replace(out + ".tmp", out)
    print("FUSEPROOF1112 " + json.dumps({k: rec[k] for k in ("targets", "kinds", "ranks", "lora_dtypes", "differ_from_turbo",
                                                             "picks", "fuse_s", "torch")}))
    for k in rec["picks"]:
        print("FUSEPROOF1112 pick", k, rec["fused"][k]["sha256"], rec["fused"][k]["shape"])


if __name__ == "__main__":
    sys.exit(repick(sys.argv[2]) if sys.argv[1] == "--repick" else main(*sys.argv[1:5]))
