# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Separate the rounding of the gate input from changes in preceding layers."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from ..results import table


def load(name):
    return torch.load(name, weights_only=True, mmap=True)


def shift(index, weights, paths, tt, exact):
    def get(suffix):
        key = f"backbone.layers.{index}." + suffix
        with safe_open(weights / paths[key], framework="pt") as f:
            return f.get_tensor(key).float()

    g = get("norm.weight")
    w = get("mixer.gate.weight").T
    bias = get("mixer.gate.e_score_correction_bias")

    def norm(x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * g

    def score(x):
        return ((x @ w).sigmoid() + bias).topk(6).indices.sort(1).values

    def read(i):
        a = load(tt / f"residual-{i}.pt")
        b = load(exact / f"{i}.pt")
        assert a.shape == b.shape == (16384, 2688)
        return a, b

    a, b = read(index - 1)
    c, d = read(index)
    u = norm(a)
    v = norm(b)
    target = score(v)
    upstream = (score(u) != target).any(1)
    direct = (score(v.bfloat16().float()) != target).any(1)
    both = (score(u.bfloat16().float()) != target).any(1)
    error = ((c - a) - (d - b)).square().sum(1)
    signal = (d - b).square().sum(1)
    for name, s in (("prompt", slice(None, -384)), ("decode", slice(-384, None))):
        e = error[s]
        t = both[s]
        rel = (e.sum() / signal[s].sum()).sqrt().item()
        mismatch = e[t].sum() / e.sum().clamp_min(1e-30)
        yield index, name, len(t), int(direct[s].sum()), int(upstream[s].sum()), int(
            t.sum()
        ), f"{100*mismatch:.2f}", f"{rel:.5f}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("experts", type=int, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    files = json.loads((args.weights / "model.safetensors.index.json").read_text())["weight_map"]
    rows = []
    for i in args.experts:
        rows.extend(shift(i, args.weights, files, args.capture, args.reference))
    table(
        [
            "Layer",
            "Stage",
            "Rows",
            "Input rounding",
            "Inherited",
            "Combined",
            "Error energy % on changed rows",
            "Branch rel L2",
        ],
        rows,
    )
