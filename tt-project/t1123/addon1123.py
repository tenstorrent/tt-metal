#!/usr/bin/env python3
"""Task #1123: ErosMax as an add-on to Sulphur 3. Compares the two files' layouts from their headers, and samples
how far the tensors both hold are apart.

  fasth3-cpu python3 -I addon1123.py <sulphur3.safetensors> <erosmax.safetensors> <out.json>   (from another directory)

Reads each file's safetensors header (names, shapes, dtypes) and, for tensors with the same name and shape (each
read in its own dtype), 4 blocks of up to 262144 values at evenly spaced offsets. No tensor is loaded whole, nothing is unpickled, nothing
is written but the JSON. The sampled numbers are estimates of |ErosMax - Sulphur 3| / |Sulphur 3|, not a full pass.
"""
import json
import re
import struct
import sys
from collections import defaultdict

import numpy as np

BLOCK, NBLOCK = 262144, 4
WIDTH = {"BF16": 2, "F16": 2, "F32": 4}


def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    meta = h.pop("__metadata__", {})
    return h, 8 + n, meta


def values(f, base, rec, start, count):
    w = WIDTH[rec["dtype"]]
    f.seek(base + rec["data_offsets"][0] + start * w)
    raw = f.read(count * w)
    if rec["dtype"] == "BF16":
        return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
    return np.frombuffer(raw, "<f2" if rec["dtype"] == "F16" else "<f4").astype(np.float64)


def kind(name):
    return re.sub(r"\d+", "N", name)


def main(a_path, b_path, out_path):
    a, a0, _ = header(a_path)
    b, b0, _ = header(b_path)
    only_a, only_b = sorted(set(a) - set(b)), sorted(set(b) - set(a))
    both = sorted(set(a) & set(b))
    odd = [k for k in both if a[k]["shape"] != b[k]["shape"] or a[k]["dtype"] != b[k]["dtype"]]
    same = [k for k in both if a[k]["shape"] == b[k]["shape"] and a[k]["dtype"] in WIDTH and b[k]["dtype"] in WIDTH]
    groups = defaultdict(lambda: {"tensors": 0, "values": 0, "d2": 0.0, "a2": 0.0, "worst": 0.0, "worst_name": "", "equal": 0})
    with open(a_path, "rb") as fa, open(b_path, "rb") as fb:
        for k in same:
            n = int(np.prod(a[k]["shape"])) if a[k]["shape"] else 1
            count = min(BLOCK, n)
            starts = sorted({(n - count) * i // (NBLOCK - 1) for i in range(NBLOCK)}) if n > count else [0]
            d2 = a2 = 0.0
            for s in starts:
                x, y = values(fa, a0, a[k], s, count), values(fb, b0, b[k], s, count)
                d2 += float(((y - x) ** 2).sum())
                a2 += float((x ** 2).sum())
            g = groups[kind(k)]
            rel = (d2 / a2) ** 0.5 if a2 else (0.0 if d2 == 0 else float("inf"))
            g["tensors"] += 1
            g["values"] += n
            g["d2"] += d2
            g["a2"] += a2
            g["equal"] += d2 == 0
            if rel > g["worst"]:
                g["worst"], g["worst_name"] = rel, k
    rows = {}
    for name, g in groups.items():
        rows[name] = {"tensors": g["tensors"], "values": g["values"], "sampled_equal": g["equal"],
                      "rel": round((g["d2"] / g["a2"]) ** 0.5, 5) if g["a2"] else None,
                      "worst": round(g["worst"], 5), "worst_name": g["worst_name"]}
    d2, a2 = sum(g["d2"] for g in groups.values()), sum(g["a2"] for g in groups.values())
    rest = [g for name, g in groups.items() if "adaln_proj.linear.weight" not in name]
    r2, s2 = sum(g["d2"] for g in rest), sum(g["a2"] for g in rest)
    rec = {
        "sulphur3": a_path, "erosmax": b_path, "tensors": {"sulphur3": len(a), "erosmax": len(b), "both": len(both)},
        "only_sulphur3": {k: [a[k]["shape"], a[k]["dtype"]] for k in only_a},
        "only_erosmax": {k: [b[k]["shape"], b[k]["dtype"]] for k in only_b},
        "shape_or_dtype_differs": {k: [a[k]["shape"], a[k]["dtype"], b[k]["shape"], b[k]["dtype"]] for k in odd},
        "compared": len(same), "values_compared_layout": sum(g["values"] for g in groups.values()),
        "sample": f"{NBLOCK} blocks of up to {BLOCK} values a tensor", "rel_all_sampled": round((d2 / a2) ** 0.5, 5),
        "rel_sampled_without_adaln_proj_weights": round((r2 / s2) ** 0.5, 5),
        "groups": dict(sorted(rows.items(), key=lambda kv: -kv[1]["values"])),
    }
    with open(out_path + ".part", "w") as f:
        json.dump(rec, f, indent=1)
    import os
    os.rename(out_path + ".part", out_path)
    print(json.dumps({k: rec[k] for k in ("tensors", "compared", "rel_all_sampled")}),
          "only_sulphur3", len(only_a), "only_erosmax", len(only_b), "odd", len(odd), "groups", len(rows))


if __name__ == "__main__":
    main(*sys.argv[1:4])
