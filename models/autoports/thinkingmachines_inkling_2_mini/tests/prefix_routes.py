# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Locate the onset and spread of expert-selection changes over the full prompt."""

import argparse
from pathlib import Path

import torch

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.roofline import VISITS
from .route_margins import sensitivity


def load(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def compare(root, records, visits):
    ckpt = Checkpoint(CHECKPOINT)
    data = [load(p).long().sort().values for p in records]
    length = data[0].shape[1]
    for tt in data:
        assert tt.shape == (len(VISITS), length, 8)
        assert (tt.diff(dim=-1) > 0).all() and tt.min() >= 0 and tt.max() < 128
    earlier = torch.zeros(len(data), length, dtype=torch.bool)
    counts = torch.zeros(len(data), dtype=torch.long)
    for v, layer in enumerate(VISITS[:visits]):
        g = load(root / f"layer_{v:02d}.pt")
        assert (g["layer"], g["visit"]) == (layer, v)
        expected = g["router_ids"][:length].sort().values
        changes = torch.stack([(tt[v] != expected).any(dim=-1) for tt in data])
        new = changes & ~earlier
        prefix = f"layers.{layer}.mlp.gate"
        # Estimate sensitivity around the saved FP32 output, without
        # allocating a two-expert Jacobian over the entire sequence.
        probe = torch.where(new.any(0))[0][:32]
        print(
            "visit",
            v,
            "changed",
            changes.sum(1).tolist(),
            "new",
            new.sum(1).tolist(),
            "ever",
            (earlier | changes).sum(1).tolist(),
            flush=True,
        )
        if probe.numel():
            detail = sensitivity(
                g["mlp_input"][probe],
                ckpt.tensor(prefix + ".weight"),
                g["scores"][probe],
                ckpt.tensor(prefix + ".bias"),
                expected[probe],
            )
            torch.testing.assert_close(detail[:, 0], g["margin"][probe], atol=0, rtol=0)
            for i, row in enumerate(probe[:5].tolist()):
                print(
                    "row",
                    v,
                    row,
                    "new",
                    new[:, row].int().tolist(),
                    "gap",
                    float(detail[i, 0]) * 1e6,
                    "noise",
                    float(detail[i, 1]) * 1e6,
                    flush=True,
                )
        counts += changes.sum(1)
        earlier |= changes
    print("total", counts.tolist(), "over", length * visits, "different positions", earlier.sum(1).tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("records", type=Path, nargs="+")
    p.add_argument("--visits", type=int, choices=range(1, len(VISITS) + 1), default=len(VISITS))
    args = p.parse_args()
    torch.set_num_threads(2)
    compare(args.root, args.records, args.visits)
