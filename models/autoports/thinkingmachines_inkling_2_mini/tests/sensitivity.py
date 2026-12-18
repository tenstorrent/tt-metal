# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Round FP32 visit outputs independently of device kernels and record route propagation."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch

from ..reference.metrics import compare
from ..reference.model import Reference
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from .agent_drift import load


def rounded(y, bits):
    if bits == 11:
        return y.half().float()
    if not 2 <= bits <= 24:
        raise ValueError(bits)
    m, e = torch.frexp(y)
    scale = 1 << bits
    return torch.ldexp(torch.round(m * scale) / scale, e)


class Perturbed(Reference):
    def __init__(self, checkpoint, layers, bits, first):
        super().__init__(checkpoint)
        self.layers = layers
        self.bits = bits
        self.first = first
        self.changes = []
        self.errors = []
        self.start = monotonic()

    def layer(self, index, w, x, blocks, messages=None, save=None):
        visit = len(self.changes)
        g = load(self.layers / f"layer_{visit:02d}.pt")
        assert g["visit"] == visit and g["layer"] == index
        rec = {}
        y, blocks = super().layer(index, w, x, blocks, messages, rec)
        if visit == 0:
            torch.testing.assert_close(y, g["output"], rtol=0, atol=0)
        if visit == 0 or not self.first:
            y = rounded(y, self.bits)
        err = (y - g["output"]).norm(dim=1) / g["output"].norm(dim=1).clamp_min(1e-12)
        assert torch.isfinite(err).all()
        changed = (rec["router_ids"].sort().values != g["router_ids"].sort().values).any(-1)
        self.errors.append(err)
        self.changes.append(changed)
        print(
            "data",
            visit,
            "routes",
            int(changed.sum()),
            "first",
            changed.nonzero().flatten()[:5].tolist(),
            "p50/max",
            err.median().item(),
            err.max().item(),
            "over01",
            int((err > 0.01).sum()),
            "elapsed",
            round(monotonic() - self.start, 2),
            flush=True,
        )
        return y, blocks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bits", nargs="+", type=int, default=[17])
    p.add_argument("--first", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(5)
    ids, pos, mask, ref = (load(args.root / f"{name}.pt") for name in ("ids", "positions", "mask", "logits"))
    assert torch.equal(pos, torch.arange(len(ids)))
    split = json.loads((args.root / "origin.json").read_text())["prompt"] - 1
    for bits in args.bits:
        path = args.output / f"{'first' if args.first else 'all'}_{bits}.pt"
        if path.exists():
            raise FileExistsError(path)
        print("precision", bits, "first", args.first, flush=True)
        net = Perturbed(Checkpoint(CHECKPOINT), args.layers, bits, args.first)
        _, actual = net.forward(ids, pos)
        stats = compare(
            ref,
            actual,
            pos,
            mask,
            subsets={"prompt": mask & (pos < split), "generated": mask & (pos >= split)},
        )
        print("stats", bits, json.dumps(stats), flush=True)
        torch.save(dict(errors=torch.stack(net.errors), changed=torch.stack(net.changes), stats=stats), path)


if __name__ == "__main__":
    main()
