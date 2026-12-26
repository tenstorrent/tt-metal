# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Predict the value of coalescing expert reads on the golden trajectories."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def routes(weights, hidden):
    config = json.loads((weights / "config.json").read_text())
    files = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    for i, kind in enumerate(config["hybrid_override_pattern"]):
        if kind != "E":
            continue

        def tensor(key):
            name = f"backbone.layers.{i}.{key}"
            with safe_open(weights / files[name], framework="pt") as f:
                return f.get_tensor(name).float()

        norm = torch.nn.functional.rms_norm(hidden[i], (2688,), tensor("norm.weight"), 1e-5)
        gate = (norm @ tensor("mixer.gate.weight").T).sigmoid()
        ids = (gate + tensor("mixer.gate.e_score_correction_bias")).topk(6).indices
        for size in [1, 16, 32, 128]:
            groups = ids.split(size)
            yield i, size, [len(g.unique()) for g in groups]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("weights", type=Path)
    parser.add_argument("--golden", default="/tmp/cascade-reference/short.pt")
    args = parser.parse_args()
    torch.set_num_threads(2)
    values = list(routes(args.weights, torch.load(args.golden, mmap=True, weights_only=True)["hidden"]))
    for b in [1, 16, 32, 128]:
        groups = torch.tensor([g for i, size, g in values if size == b], dtype=torch.float32)
        compulsory = groups + 2
        chunks = (compulsory / 8).ceil()
        print(
            b,
            "mean unique",
            groups.mean().item(),
            "min/max",
            groups.min().item(),
            groups.max().item(),
            "8-slice groups",
            chunks.mean().item(),
            "read reduction",
            1 - chunks.mean().item() / b,
        )
        print("first group union", [int(g[0]) for g in groups])
