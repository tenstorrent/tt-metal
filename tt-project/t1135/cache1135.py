#!/usr/bin/env python
"""t1135 N6: are the weights in a device weight cache the ones today's loader produces?

  python -I cache1135.py <keep dir> <cache dir> <out.json>

<keep dir> holds <key>.pt files ({"merged", "base"}, bf16) saved by `merge1135.py hash` for a few adapted weights.
<cache dir> is a TT_DIT_CACHE_DIR leaf with the .tensorbin files the device model was loaded from. The files are read
as raw bytes (no ttnn, no device): every cached weight here is a 3008-byte header and the bf16 values, the same
values the loader made but laid out for the device (transposed, q/k/v joined and their channels reordered, the ff1
gate and up rows interleaved). Two checks per cached file:
  values   the count of every 16-bit pattern in the file equals that of the loader's weight(s): the same numbers,
           whatever the order. A second rounding draw would move about half the weights by one step and fail it.
  placed   where the layout is plain (to_out, ff2), the bytes equal the loader's weight transposed and put in the
           device's tile order, value by value.
The same counts against the unmerged base weight are printed as a control (they must differ).
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

keep_dir, cache_dir, out_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
HEADER = 3008


def bits(tensor):
    return tensor.contiguous().view(torch.int16).numpy().view(np.uint16)


def counts(values):
    return np.bincount(values.reshape(-1), minlength=65536)


def tiles(matrix):
    """Row-major values of a matrix whose sides are multiples of 32 -> the device's order: 32x32 tiles row by row,
    each as four 16x16 faces."""
    rows, cols = matrix.shape
    return matrix.reshape(rows // 32, 2, 16, cols // 32, 2, 16).transpose(0, 3, 1, 4, 2, 5).reshape(-1)


def cached(name, n_values):
    path = cache_dir / f"{name}.tensorbin"
    size = path.stat().st_size
    if size != HEADER + 2 * n_values:
        return None, f"{path.name}: {size} bytes, expected {HEADER + 2 * n_values}"
    raw = np.fromfile(path, dtype=np.uint8)
    # the header may sit before or after the values: try both
    return [raw[HEADER:].view(np.uint16), raw[: 2 * n_values].view(np.uint16)], None


def check(name, keys, placed):
    parts = [torch.load(keep_dir / f"{key}.pt") for key in keys]
    merged = [bits(p["merged"]) for p in parts]
    base = [bits(p["base"]) for p in parts]
    row = {"cache_file": f"{name}.tensorbin", "keys": keys, "values": int(sum(m.size for m in merged))}
    views, problem = cached(name, row["values"])
    if problem:
        row.update(problem=problem, equal=False)
        return row
    want = sum(counts(m) for m in merged)
    control = sum(counts(b) for b in base)
    row["values_equal"] = False
    for where, view in zip(("after the header", "before the header"), views):
        have = counts(view)
        if np.array_equal(have, want):
            row.update(values_equal=True, values_at=where)
            row["base_values_equal"] = bool(np.array_equal(have, control))
            if placed:
                # [out, in] -> [in, out], as whole tile rows (ff2, split over devices along `in`) or as 4 shards
                # along `out` (to_out), each in the device's tile order
                flat = bits(parts[0]["merged"].T)
                shards = np.split(flat, 4, axis=1)
                row["placed_equal"] = bool(np.array_equal(view, tiles(flat))
                                           or np.array_equal(view, np.concatenate([tiles(s) for s in shards])))
            break
    row["equal"] = bool(row["values_equal"] and not row.get("base_values_equal", False))
    return row


def main():
    have = sorted(p.name[:-3] for p in keep_dir.glob("*.pt"))
    groups = {}
    for key in have:
        stem, _, tail = key.partition(".attn.")
        if tail in ("to_q.weight", "to_k.weight", "to_v.weight"):
            groups.setdefault((f"{stem}.attn.to_qkv.weight", False), []).append(key)
        elif tail == "to_out.0.weight":
            groups[(f"{stem}.attn.to_out.weight", True)] = [key]
        elif key.endswith(".ff.net.0.proj.weight"):
            groups[(key.replace(".ff.net.0.proj.weight", ".ff.ff1.weight"), False)] = [key]
        elif key.endswith(".ff.net.2.weight"):
            groups[(key.replace(".ff.net.2.weight", ".ff.ff2.weight"), True)] = [key]
    rows = []
    for (name, placed), keys in sorted(groups.items()):
        if name.endswith("to_qkv.weight") and len(keys) != 3:
            continue
        rows.append(check(name, sorted(keys), placed))
        print(json.dumps(rows[-1]), flush=True)
    result = {"checked": len(rows), "equal": sum(r["equal"] for r in rows),
              "placed": sum(bool(r.get("placed_equal")) for r in rows),
              "cache": str(cache_dir), "rows": rows}
    Path(out_path).write_text(json.dumps(result, indent=1) + "\n")


main()
