# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare per-layer maximum-context residuals to the corresponding FP32 suffix."""

import argparse
from pathlib import Path

import torch

from ..results import table


def load(path):
    t = torch.load(path, weights_only=True, mmap=True)
    if t.dtype != torch.float32 or t.ndim != 2 or t.shape[1] != 2688:
        raise ValueError(f"Expected FP32 residuals in {path}")
    return t


def stats(x, y):
    assert x.shape == y.shape
    error = (x - y).norm(dim=-1)
    reference = y.norm(dim=-1)
    assert torch.isfinite(error).all() and reference.min() > 0
    rel = error / reference
    return float(error.norm() / reference.norm()), float(rel.quantile(0.95)), float(rel.max())


def compare(derived, reference, layers):
    rows = []
    previous = None
    for layer in layers:
        x = load(derived / f"residual-{layer}.pt")
        y = load(reference / f"{layer}.pt")
        n = min(len(x), len(y))
        if n < 385:
            raise ValueError("Need all decode inputs and at least the last prefill row")
        if previous is not None and previous[0] + 1 == layer:
            n = min(n, len(previous[1]), len(previous[2]))
        for label, sl in (("prompt", slice(-n, -384)), ("decode", slice(-384, None))):
            a, b = x[sl], y[sl]
            res = stats(a, b)
            branch = ("—",) * 3
            if previous is not None and previous[0] + 1 == layer:
                branch = [f"{v:.6f}" for v in stats(a - previous[1][sl], b - previous[2][sl])]
            rows.append((layer, label, len(a), *[f"{v:.6f}" for v in res], *branch))
        previous = (layer, x, y)
    table(["Layer", "Stage", "Rows", "Rel L2", "Row p95", "Row max", "Branch rel L2", "Branch p95", "Branch max"], rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("capture", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("layers", type=int, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(3)
    compare(args.capture, args.reference, args.layers)
