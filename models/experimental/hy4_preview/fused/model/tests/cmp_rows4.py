# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""python cmp_rows4.py <file a> <file b>: two files kept by tests/test_rows4.py (HY4_ROWS4_KEEP), output by output,
THE ROWS IN USE of each pass in every bit (a value with one entry a token row is compared on the pass's rows; a list
of such values entry by entry; anything else whole). Prints one line an output that differs and the totals; exit 1
when something differs."""

import sys

import torch

ROWS = 8


def rows_of(value, live):
    """value restricted to the rows in use, as something == compares exactly."""
    if isinstance(value, torch.Tensor):
        if value.dim() >= 1 and value.shape[0] == ROWS:
            return [value[r].clone() for r in live]
        return value
    if isinstance(value, (list, tuple)):
        if len(value) == ROWS and not any(isinstance(v, (list, tuple, dict)) for v in value):
            return [rows_of_leaf(value[r]) for r in live]
        return [rows_of(v, live) for v in value]
    if isinstance(value, dict):
        return {k: rows_of(v, live) for k, v in value.items()}
    return value


def rows_of_leaf(v):
    return v


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, (list, tuple)) or isinstance(b, (list, tuple)):
        return (
            isinstance(a, (list, tuple))
            and isinstance(b, (list, tuple))
            and len(a) == len(b)
            and all(same(x, y) for x, y in zip(a, b))
        )
    if isinstance(a, dict) or isinstance(b, dict):
        return isinstance(a, dict) and isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    return a == b


def count(value) -> int:
    if isinstance(value, torch.Tensor):
        return value.numel()
    if isinstance(value, (list, tuple)):
        return sum(count(v) for v in value)
    if isinstance(value, dict):
        return sum(count(v) for v in value.values())
    return 1


def main(path_a, path_b) -> int:
    a, b = torch.load(path_a, weights_only=False), torch.load(path_b, weights_only=False)
    oa, ob = a["out"], b["out"]
    print(f"a: {path_a} (the half-height set {'ON' if a['on'] else 'off'}), {len(oa)} outputs, ms {a['ms']}")
    print(f"b: {path_b} (the half-height set {'ON' if b['on'] else 'off'}), {len(ob)} outputs, ms {b['ms']}")
    if [o[0] for o in oa] != [o[0] for o in ob]:
        print("the two files hold different outputs")
        return 1
    differ, values, idle = 0, 0, 0
    for (name, live, va), (_, live_b, vb) in zip(oa, ob):
        assert live == live_b, name
        if name.startswith("warm pass"):  # (8 rows in use: outside the half-height set's range; rows 0..3 said)
            live = [0, 1, 2, 3] if (a["on"] or b["on"]) else live
        ra, rb = rows_of(va, live), rows_of(vb, live)
        values += count(ra)
        if not same(ra, rb):
            differ += 1
            where = ""
            if isinstance(va, torch.Tensor) and va.dim() >= 1 and va.shape[0] == ROWS:
                where = f": rows {[r for r in live if not torch.equal(va[r], vb[r])]}"
            print(f"DIFFERS {name} (rows in use {live}){where}")
        if isinstance(va, torch.Tensor) and va.dim() >= 1 and va.shape[0] == ROWS:
            rest = [r for r in range(ROWS) if r not in live]
            idle += sum(1 for r in rest if not torch.equal(va[r], vb[r]))
    verdict = "EQUAL IN EVERY BIT on the rows in use" if not differ else f"{differ} outputs DIFFER"
    print(
        f"{len(oa)} outputs, {values} values on the rows in use: {verdict}; rows not in use that differ (not "
        f"compared): {idle}"
    )
    for k in a["ms"]:
        if k in b["ms"]:
            print(f"layout {k}: {a['ms'][k]:.3f} -> {b['ms'][k]:.3f} ms a pass ({b['ms'][k] - a['ms'][k]:+.3f})")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
