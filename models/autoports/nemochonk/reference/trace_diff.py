# SPDX-License-Identifier: Apache-2.0
"""Per-position and per-layer errors of a tt.trace_long capture."""

import argparse
import csv
import sys
from pathlib import Path

import torch


def load(p):
    return torch.load(p, map_location="cpu", mmap=True, weights_only=True)


def layer_rows(gold, positions):
    """Map absolute positions to saved FP32 rows, including suffix-only traces."""
    ix = torch.tensor(list(positions), dtype=torch.long)
    if ix.ndim != 1 or not ix.numel() or (ix < 0).any():
        raise ValueError("Expected nonnegative absolute positions")
    if "positions" not in gold:
        return ix
    saved = gold["positions"]
    if (
        saved.ndim != 1
        or saved.dtype != torch.long
        or not saved.numel()
        or saved[0] < 0
        or not (saved[1:] > saved[:-1]).all()
    ):
        raise ValueError("Expected sorted unique reference positions")
    rows = torch.searchsorted(saved, ix)
    if (rows >= len(saved)).any() or not torch.equal(saved[rows], ix):
        raise ValueError("Position missing from reference layer")
    return rows


def err(x, y):
    x = x.flatten().double()
    y = y.flatten().double()
    assert x.shape == y.shape
    return float((x - y).norm() / y.norm())


def comparisons(candidate, reference):
    trace = load(candidate)
    if reference.is_dir():
        last = -1
        for file in sorted(reference.glob("layer_*.pt")):
            i = int(file.stem[-2:])
            gold = load(file)
            for j, layer in [(i, "attention"), (i + 1, "ffn")]:
                if f"{layer}_input" not in gold:
                    continue
                assert j == last + 1
                last = j
                for offset, obs in trace.items():
                    ix = int(layer_rows(gold, [offset])[0])
                    ref = dict(
                        x=gold[f"{layer}_input"][ix],
                        update=gold[f"{layer}_output"][ix],
                        output=gold["post_attention" if layer == "attention" else "output"][ix],
                    )
                    if layer == "ffn" and "expert_ids" in gold:
                        ref.update(selected=gold["expert_ids"][ix], shortcut=gold["shortcut"][ix])
                    yield row(offset, j, obs[j], ref)
        assert last == 71
    else:
        prior = load(reference)
        for j in range(72):
            for offset, obs in trace.items():
                yield row(offset, j, obs[j], prior[offset][j])


def row(offset, layer, x, y):
    out = dict(offset=offset, layer=layer)
    for key in ("x", "update", "output", "shortcut"):
        out[key] = err(x[key], y[key]) if key in y else None
    out["missing"] = None
    if "selected" in y:
        out["missing"] = len(set(y["selected"].tolist()) - set(x["selected"].tolist()))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("reference", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    writer = None
    for entry in comparisons(args.candidate, args.reference):
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(entry), lineterminator="\n")
            writer.writeheader()
        writer.writerow(entry)
