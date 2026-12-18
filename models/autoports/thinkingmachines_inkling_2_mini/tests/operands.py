# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Apply two-term projection rounding to an entire teacher-forced trajectory on CPU."""

import argparse
import json
from pathlib import Path
from time import monotonic

import torch
import torch.nn.functional as F

from ..reference.metrics import compare
from ..reference.model import Reference
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from .agent_drift import load


class LinearTerms(torch.overrides.TorchFunctionMode):
    def __init__(self, terms):
        super().__init__()
        self.terms = terms
        self.n = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not F.linear:
            return func(*args, **kwargs)
        assert len(args) == 2 and not kwargs
        x, w = args
        if w.shape[0] > 100000:
            # Leave the final vocabulary projection at reference precision.
            return func(*args)
        self.n += 1
        top = x.bfloat16().float()
        result = func(top, w)
        for _ in range(1, self.terms):
            x = x - top
            top = x.bfloat16().float()
            result.add_(func(top, w))
        return result


def run(root, layers, output, terms):
    ids, pos, mask, ref = (load(root / f"{s}.pt") for s in ("ids", "positions", "mask", "logits"))
    assert torch.equal(pos, torch.arange(len(ids)))
    split = json.loads((root / "origin.json").read_text())["prompt"] - 1
    net = Reference(Checkpoint(CHECKPOINT))
    mode = LinearTerms(terms)
    changes = []
    errors = []
    start = monotonic()

    def capture(visit, index, passno, rec):
        g = load(layers / f"layer_{visit:02d}.pt")
        assert (g["layer"], g["pass_index"], g["visit"]) == (index, passno, visit)
        changed = (rec["router_ids"].sort().values != g["router_ids"].sort().values).any(-1)
        err = (rec["output"] - g["output"]).norm(dim=-1) / g["output"].norm(dim=-1).clamp_min(1e-12)
        assert torch.isfinite(err).all() and mode.n > 0
        print(
            terms,
            visit,
            "calls",
            mode.n,
            "changes",
            int(changed.sum()),
            "first",
            changed.nonzero().flatten()[:4].tolist(),
            "error",
            float(err.median()),
            float(err.max()),
            "elapsed",
            round(monotonic() - start, 2),
            flush=True,
        )
        changes.append(changed)
        errors.append(err)

    with mode:
        _, actual = net.forward(ids, pos, save_layer=capture)
    stats = compare(
        ref, actual, pos, mask, subsets={"prompt": mask & (pos < split), "generated": mask & (pos >= split)}
    )
    print("scores", terms, json.dumps(stats), flush=True)
    torch.save(dict(changed=torch.stack(changes), errors=torch.stack(errors), stats=stats), output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--terms", nargs="+", type=int, choices=(2, 3), default=[2, 3])
    args = p.parse_args()
    torch.set_num_threads(4)
    for n in args.terms:
        dest = args.output / f"operand_{n}.pt"
        if dest.exists():
            raise FileExistsError(dest)
        run(args.root, args.layers, dest, n)


if __name__ == "__main__":
    main()
