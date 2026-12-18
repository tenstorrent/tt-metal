# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Report first-order route sensitivity separately from sequential activation drift."""

import argparse
from pathlib import Path

import torch

from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.roofline import VISITS


def sensitivity(hidden, weight, probability, bias, expected):
    score = probability + bias
    assert torch.equal(score.topk(8).indices.sort().values, expected.sort().values)
    values, experts = score.topk(9)
    margin = values[:, 7] - values[:, 8]
    p = probability.gather(1, experts[:, 7:9])
    gradient = weight[experts[:, 7:9]] * (p * (1 - p)).unsqueeze(-1)
    difference = gradient[:, 0] - gradient[:, 1]
    # The standard deviation of an iid component at unit relative RMS.
    scale = hidden.square().mean(-1).sqrt() * difference.norm(dim=-1)
    assert (scale > 0).all() and torch.isfinite(scale).all()
    return torch.stack([margin, margin / scale], dim=-1)


def measure(directory, checkpoint):
    estimates = []
    choices = []
    for visit, layer in enumerate(VISITS):
        gold = torch.load(directory / f"layer_{visit:02d}.pt", map_location="cpu", weights_only=True, mmap=True)
        prefix = f"layers.{layer}.mlp.gate"
        weight = checkpoint.tensor(prefix + ".weight")
        bias = checkpoint.tensor(prefix + ".bias")
        estimates.append(sensitivity(gold["mlp_input"], weight, gold["scores"], bias, gold["router_ids"]))
        choices.append(gold["router_ids"].sort().values)
    return torch.stack(estimates), torch.stack(choices)


def quantiles(t):
    return [round(float(x), 8) for x in torch.quantile(t, torch.tensor([0.0, 0.01, 0.1, 0.5, 0.9]))]


def report(estimates, choices, paths):
    for tag, region in (("all", slice(None)), ("first six", slice(6)), ("first 128", slice(None))):
        values = estimates[region, : 128 if tag == "first 128" else None, 1]
        print(
            tag,
            "n",
            values.numel(),
            "quantiles",
            quantiles(values),
            "counts",
            [int((values < x).sum()) for x in (1e-5, 1e-4, 2e-4, 5e-4, 1e-3)],
        )
    for path in paths:
        data = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        ids = data["experts"].sort().values
        matched = ids.shape[1]
        changed = (choices[:, :matched] != ids).any(-1)
        assert torch.equal(changed, data["errors"][:, :, 2] > 0)
        first = changed & (changed.int().cumsum(0) == 1)
        radius = estimates[:, :matched, 1]
        print(
            path.stem,
            "n",
            matched,
            "first among rows",
            int(first.sum()),
            "quantiles first",
            quantiles(radius[first]),
            "all",
            quantiles(radius[changed]),
        )
        for v in range(6):
            idx = torch.where(first[v])[0].tolist()
            for i in idx:
                print(
                    "early",
                    path.stem,
                    v,
                    i,
                    "margin",
                    round(float(estimates[v, i, 0]), 8),
                    "scale",
                    round(float(radius[v, i]), 8),
                )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    p.add_argument("paths", nargs="*", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    report(*measure(args.directory, Checkpoint(CHECKPOINT)), args.paths)


if __name__ == "__main__":
    main()
