# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bound expert grid and ratio rounding errors independently of selection changes."""

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from .gate_alignment import aligned, bf, coarse, load


def errors(x, w):
    exact = x @ w.T
    assert exact.isfinite().all() and exact.norm() > 0
    upper = coarse(w, 4, 8)
    lower = w - upper
    assert torch.equal(lower, bf(lower))

    def rel(z):
        return round(float((z - exact).norm() / exact.norm()) * 1e6, 3)

    values = {}
    for bits in [2, 3, 4, 5]:
        hi = coarse(x, bits, 8)
        lo = bf(x - hi)
        values[f"a{bits}"] = rel(aligned(hi, w) + aligned(lo, w))
        if bits >= 4:
            values[f"a{bits}w4"] = rel(
                aligned(hi, upper) + aligned(hi, lower) + aligned(lo, upper) + aligned(lo, lower)
            )
    return values


def measure(weights, paths, capture, index):
    def get(suffix):
        key = f"backbone.layers.{index}." + suffix
        with safe_open(weights / paths[key], framework="pt") as f:
            return f.get_tensor(key).float()

    x = load(capture / f"residual-{index-1}.pt")[-1024:]
    norm = torch.nn.functional.rms_norm(x, (2688,), get("norm.weight"), 1e-5)
    scores = (norm @ get("mixer.gate.weight").T).sigmoid()
    ids = (scores + get("mixer.gate.e_score_correction_bias")).topk(6).indices
    selected = scores.gather(1, ids).double()
    exact = selected * 2.5 / selected.sum(1, keepdim=True)
    v = (selected * 2**24).long()
    total = v.sum(1, keepdim=True)
    assert total.min() > 0
    q = v * 160 // ((total + 512) >> 10).clamp_min(1)
    # The quotient can be corrected from the low word of the remainder.
    r = (v * 163840 - q * total).int().long()
    corrected = q + r // total
    assert torch.equal(corrected, v * 163840 // total)

    def ratio(k):
        z = torch.where(k < 64512, ((k + 1) >> 1) * 2, ((k + 4) >> 3) * 8).double() / 65536
        return round(float((z - exact).norm() / exact.norm()) * 1e6, 3)

    expert = ids.flatten().bincount().argmax()
    rows, slots = torch.where(ids == expert)
    rows, slots = rows[:8], slots[:8]
    x = norm[rows]
    w = get(f"mixer.experts.{expert}.up_proj.weight")[:464]
    down = get(f"mixer.experts.{expert}.down_proj.weight")[:, :464]
    activated = (x @ w.T).relu().square() * exact[rows, slots, None].float()
    gate = get("mixer.gate.weight")
    return dict(
        layer=index,
        expert=int(expert),
        ratio=ratio(q),
        corrected_ratio=ratio(corrected),
        up=errors(x, w[::5]),
        down=errors(activated, down[::28]),
        router=errors(x, gate),
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("weights", type=Path)
    a.add_argument("capture", type=Path)
    a.add_argument("--layers", type=int, nargs="+", default=[1, 3, 6, 22, 38, 47])
    args = a.parse_args()
    torch.set_num_threads(2)
    paths = json.loads((args.weights / "model.safetensors.index.json").read_bytes())["weight_map"]
    start = time.monotonic()
    for index in args.layers:
        print(
            json.dumps(dict(**measure(args.weights, paths, args.capture, index), elapsed=time.monotonic() - start)),
            flush=True,
        )
