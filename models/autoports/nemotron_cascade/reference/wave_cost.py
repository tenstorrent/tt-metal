# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Count per-chip up-weight reads under alternate schedules, without changing down order."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open


def counts(records):
    resident = paired = 0
    for g in range(0, len(records), 6):
        reload = [e for j, e in enumerate(records[g : g + 6]) if not g or records[g + j - 6] != e]
        resident += len(reload)
        paired += sum((n + 1) // 2 for n in Counter(reload).values())

    # In a block of 6W records, six lanes can each process W units
    # of work (one record per wave). Each cold lane needs at least one
    # load per distinct expert that it owns. Overfull experts need more
    # lanes. Charging no reads for weights left in any lane by the prior
    # block gives an optimistic lower bound, ignoring packing conflicts.
    def cost(w):
        total = hot = 0
        prior = set()
        width = w * 6
        for i in range(0, len(records), width):
            sl = records[i : i + width]
            c = Counter(sl)
            need = sum((n + w - 1) // w for n in c.values())
            total += need
            # Lists stay in ascending expert order from block to block.
            saved = 0
            if sl[0] in prior:
                saved = min(6, (c[sl[0]] + w - 1) // w)
            hot += need - saved
            prior = set(sl)
        return total, hot

    return [len(records), resident, paired, len(set(records)), *cost(2), *cost(3), *cost(4)]


def study(weights, short):
    files = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]
    pattern = json.loads((weights / "config.json").read_text())["hybrid_override_pattern"]
    hidden = torch.load(short, mmap=True, weights_only=True)["hidden"]
    totals = []
    for i, mode in enumerate(pattern):
        if mode != "E":
            continue

        def tensor(suffix):
            key = f"backbone.layers.{i}." + suffix
            with safe_open(weights / files[key], framework="pt") as f:
                return f.get_tensor(key).float()

        x = hidden[i]
        x = torch.cat([x] + [x[torch.randperm(128)] + x.std() * torch.randn_like(x) * 0.12 for _ in range(7)])
        norm = torch.nn.functional.rms_norm(x, (2688,), tensor("norm.weight"), 1e-5)
        gates = (norm @ tensor("mixer.gate.weight").T).sigmoid() + tensor("mixer.gate.e_score_correction_bias")
        hist = torch.bincount(gates.topk(6).indices.flatten(), minlength=128).tolist() + [1024, 1024]
        records = [e for e, n in enumerate(hist) for _ in range((n + 31) // 32)]
        assert len(records) <= 381
        totals.append(counts(records))
    sums = torch.tensor(totals).sum(0)
    print("All, six-lane, adjacent pairs, unique, W=2/3/4 cold and optimistic carry")
    print("Reads", sums.tolist())
    print("DRAM ms", [round(v * 1260 * 2048 / 512e6, 4) for v in sums.tolist()])
    print("Avoidable pair traffic MB", round(float(sums[1] - sums[2]) * 1260 * 2048 / 1e6, 3))
    print("NoC injection ms", round(float(sums[1] - sums[2]) * 1260 * 2048 / (90 * 32 * 1350e3), 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("--short", type=Path, default=Path("/tmp/cascade-reference/short.pt"))
    args = p.parse_args()
    torch.set_num_threads(3)
    torch.manual_seed(1729)
    study(args.weights, args.short)
