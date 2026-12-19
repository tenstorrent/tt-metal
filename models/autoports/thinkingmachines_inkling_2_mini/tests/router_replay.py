# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Separate activation and router-score rounding over all FP32 prefix visits."""

import argparse
from pathlib import Path

import torch

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.roofline import VISITS
from .prefix_routes import load


def estimate(root, start_visit, visits, rows):
    ckpt = Checkpoint(CHECKPOINT)
    counts = torch.zeros(5, dtype=torch.int64)
    eligible = 0
    for v, layer in enumerate(VISITS[:visits]):
        if v < start_visit:
            continue
        g = load(root / f"layer_{v:02d}.pt")
        assert (g["visit"], g["layer"]) == (v, layer)
        x, p, margin = (g[k] for k in ("mlp_input", "scores", "margin"))
        prefix = f"layers.{layer}.mlp.gate"
        weight = ckpt.tensor(prefix + ".weight").double().T
        bias = ckpt.tensor(prefix + ".bias")
        expected = g["router_ids"].sort().values
        assert torch.equal((p + bias).topk(8, sorted=False).indices.sort().values, expected)
        # Use the *same* FP32 states for every measurement. A dot product
        # computed in FP64 changes only the summation and final sigmoid.
        hi = x.bfloat16().float()
        lo = (x - hi).bfloat16().float()
        packed = hi + lo
        a = x.double() @ weight
        b = packed.double() @ weight
        # A lower noise encoding to bound potential gains.
        lead = (x * 64).half().float() / 64
        low = ((x - lead) * 65536).half().float() / 65536
        assert torch.isfinite(lead + low).all()
        c = (lead + low).double() @ weight
        result = []
        for raw in (
            a.float().sigmoid(),
            a.sigmoid().float(),
            b.float().sigmoid(),
            b.sigmoid().float(),
            c.float().sigmoid(),
        ):
            mismatch = ((raw + bias).topk(8, sorted=False).indices.sort().values != expected).any(-1)
            result.append(mismatch)
        changed = torch.stack(result)
        counts += changed.sum(1)
        eligible += len(x)
        where = torch.where(changed.any(0))[0]
        print(
            "visit",
            v,
            "count",
            changed.sum(1).tolist(),
            "over",
            len(x),
            "margins",
            [(i, round(float(margin[i]) * 1e6, 4)) for i in where.tolist()[:10]],
            flush=True,
        )
        if v == 0:
            for index in rows:
                row = p[index] + bias
                pair = row.topk(9).indices[-2:]

                def difference(score):
                    return round(float((score[index] + bias)[pair].diff().neg()) * 1e6, 4)

                print(
                    "initial difference",
                    pair.tolist(),
                    [difference(y) for y in (p, a.float().sigmoid(), b.float().sigmoid(), c.float().sigmoid())],
                    flush=True,
                )
    print("totals", counts.tolist(), eligible, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--visits", type=int, choices=range(1, len(VISITS) + 1), default=len(VISITS))
    parser.add_argument("--start-visit", type=int, choices=range(len(VISITS)), default=0)
    parser.add_argument("--rows", type=int, nargs="*", default=[])
    args = parser.parse_args()
    if args.start_visit >= args.visits:
        parser.error("Need a nonempty interval")
    torch.set_num_threads(5)
    estimate(args.root, args.start_visit, args.visits, args.rows)
