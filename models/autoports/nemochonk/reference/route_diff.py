# SPDX-License-Identifier: Apache-2.0
"""Replay the first divergent expert set on CPU at each boundary of the served router."""

import argparse
from pathlib import Path

import torch

from .fp32 import Checkpoint, read, snapshot_path
from .trace_diff import layer_rows, load


def project(ckpt, gold, observations, i):
    base = f"layers.{i}."
    weight = ckpt(base + "gate.weight")
    bias = ckpt(base + "router_biases")
    gamma = ckpt(base + "shortcut_moe_pre_norm.weight")
    gains = ckpt(base + "shortcut_moe_reader.read_logit")
    ix = layer_rows(gold, observations)
    obs = [o[i + 1] for o in observations.values()]
    src = torch.stack([o[i - 1]["output"].reshape(3, -1) for o in observations.values()]).float()
    norm = read(src, gains, gamma)
    corrected = torch.stack([r["shortcut"].reshape(-1, 3072).float().sum(0) for r in obs])

    def route(x):
        return torch.nn.functional.linear(x, weight).sigmoid() + bias

    ideal = route(gold["shortcut"][ix])
    actual = torch.stack([r["scores"][:512] for r in obs]) + bias
    selected = torch.stack([r["selected"] for r in obs]).long().sort().values

    def ids(y):
        return y.topk(10).indices.sort().values

    ref = gold["expert_ids"][ix].long().sort().values
    assert torch.equal(ref, ids(ideal))
    assert torch.equal(selected, ids(actual))
    stages = [ref, ids(route(norm)), ids(route(corrected)), selected]
    differ = torch.stack([(a != b).any(1) for a, b in zip(stages, stages[1:])], 1)
    margins = ideal.topk(11).values
    return (ref != selected).any(1), differ, margins[:, 9] - margins[:, 10], (route(corrected) - actual).abs().amax(1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("goldens", type=Path)
    a = p.parse_args()
    torch.set_num_threads(3)
    rows = load(a.trace)
    ckpt = Checkpoint(snapshot_path())
    n = total = 0
    seen = set()
    switches = torch.zeros(3, dtype=torch.long)
    maximum = 0.0
    for f in sorted(a.goldens.glob("layer_*.pt")):
        gold = load(f)
        if "expert_ids" not in gold:
            continue
        i = int(f.stem[-2:])
        mismatch, deltas, margins, errors = project(ckpt, gold, rows, i)
        maximum = max(maximum, errors.max().item())
        switches += deltas.sum(0)
        n += len(rows)
        total += int(mismatch.sum())
        for j, k in enumerate(rows):
            if mismatch[j] and k not in seen:
                print(
                    k,
                    "first",
                    i + 1,
                    "fp32 margin",
                    float(margins[j]),
                    "changes",
                    deltas[j].int().tolist(),
                    "score error",
                    float(errors[j]),
                    flush=True,
                )
                seen.add(k)
    print(
        total,
        "of",
        n,
        "different, residual / normalized input / gate transitions",
        switches.tolist(),
        "max score error",
        maximum,
    )


if __name__ == "__main__":
    main()
