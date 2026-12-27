# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Recover FP32 Mamba boundaries outside the retained layer 19–42 trajectory."""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from .goldens import Checkpoint
from .max_later import TOTAL, emit, observe_recurrent, valid
from .max_mamba import rel
from .max_reconstruct import load
from .streaming import streamed_block

# Only regenerate from retained full-row checkpoints, in original block order.
# For the first three Mamba layers each incoming residual survived independently.
GROUPS = {
    "first": ((0, 0), (2, 2), (4, 4)),
    "after5": ((6, 11),),
    "after12": ((13, 18),),
    "after42": ((43, 50),),
}


def reference(tree, i):
    root = "exact" if i <= 4 or i >= 42 else "middle"
    return load(tree / root / f"{i}.pt")


def initial(a, tree, prev):
    if prev == -1:
        teacher = load(a.directory / "max.pt")
        table = Checkpoint(a.weights).weight("backbone.embeddings.weight")
        x = F.embedding(teacher["tokens"], table)
    elif prev == 42:
        snapshot = load(a.directory / "resume.pt")
        assert snapshot["resume"] == 43 and snapshot["snapshot"] == str(a.weights.resolve())
        assert torch.equal(snapshot["tokens"], load(a.directory / "max.pt")["tokens"])
        x = snapshot["x"].clone()
    else:
        root = "exact" if prev < 5 else "middle"
        x = load(tree / root / f"full{prev}.pt").clone()
    assert x.dtype == torch.float32 and x.shape == (TOTAL, 2688)
    assert torch.equal(x[-16384:], reference(tree, prev))
    return x


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    tree = a.directory / "max-diag"
    for group in a.groups:
        for first, last in GROUPS[group]:
            emit("start", group=group, first=first, last=last)
            x = initial(a, tree, first - 1)
            for i in range(first, last + 1):
                layer = Checkpoint(a.weights).block(i)
                if layer.block_type == "linear_attention":
                    observe_recurrent(layer, x, i, a.output)
                else:
                    assert layer.block_type == "moe"
                    streamed_block(layer, x)
                assert valid(x)
                truth = reference(tree, i)
                error = rel(x[-len(truth) :] - truth, truth)
                emit("check", group=group, layer=i, rel=error)
                if error >= 1e-6:
                    raise ArithmeticError(f"Layer {i} disagrees with the original FP32 trajectory")
                del layer
            del x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("groups", choices=list(GROUPS), nargs="+")
    p.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    run(p.parse_args())
