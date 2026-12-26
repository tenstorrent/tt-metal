# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bound grouped prompt expert reads on the golden trajectory."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def groups(ids, width):
    # Greedily consume ascending experts, allowing a popular expert to
    # continue in a later wave. The slot limit is on distinct tokens.
    work = []
    row = set()
    count = 0
    for i in range(130):
        tokens = set(range(128)) if i >= 128 else set((ids == i).any(1).nonzero().view(-1).tolist())
        while tokens:
            allowed = 32 - len(row)
            consumed = tokens & row
            consumed.update(sorted(tokens - row)[:allowed])
            if consumed:
                row |= consumed
                count += 1
                tokens -= consumed
            if count == width or tokens:
                work.append((count, len(row)))
                count = 0
                row = set()
    if count:
        work.append((count, len(row)))
    return work


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    hidden = torch.load("/tmp/cascade-reference/short.pt", mmap=True, weights_only=True)["hidden"]
    pattern = json.loads((a.weights / "config.json").read_text())["hybrid_override_pattern"]
    files = json.loads((a.weights / "model.safetensors.index.json").read_text())["weight_map"]
    routes = []
    for i, kind in enumerate(pattern):
        if kind != "E":
            continue

        def get(key):
            name = f"backbone.layers.{i}.{key}"
            with safe_open(a.weights / files[name], framework="pt") as f:
                return f.get_tensor(name).float()

        x = torch.nn.functional.rms_norm(hidden[i], (2688,), get("norm.weight"), 1e-5)
        ids = ((x @ get("mixer.gate.weight").T).sigmoid() + get("mixer.gate.e_score_correction_bias")).topk(6).indices
        routes.append(ids)
    for width in (4, 5, 6, 8):
        waves = [groups(ids, width) for ids in routes]
        active = sum(n for w in waves for n, _ in w)
        total = sum(len(w) for w in waves)
        print(
            width,
            "waves/layer",
            total / 23,
            "mean valid",
            active / 23,
            "padded",
            total * width / 23,
            "DRAM ms",
            1000 * active * 2 * 480 * 2688 * 2 / 512e9,
        )
