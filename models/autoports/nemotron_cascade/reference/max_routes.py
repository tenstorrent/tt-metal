# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure top-six sensitivity to router input rounding on recorded decode rows."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open


def bf(x):
    return x.bfloat16().float()


def assess(weights, index, i, x, local):
    def weight(name):
        key = f"backbone.layers.{i}.{name}"
        with safe_open(weights / index[key], framework="pt") as f:
            return f.get_tensor(key).float()

    norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5) * weight("norm.weight")
    gate, bias = weight("mixer.gate.weight"), weight("mixer.gate.e_score_correction_bias")

    def route(logit):
        return (logit.sigmoid() + bias).topk(6).indices.sort(1).values

    logit = norm @ gate.T
    high = bf(norm)
    approx = high @ gate.T
    corrected = approx + bf(norm - high) @ gate.T
    ref = route(logit)
    changed = (ref != route(approx)).any(1)
    after = (ref != route(corrected)).any(1)
    values = (logit.sigmoid() + bias).topk(7).values
    margin = values[:, 5] - values[:, 6]
    peak = local["where"]
    return dict(
        layer=i,
        rows=len(x),
        changes=int(changed.sum()),
        after=int(after.sum()),
        peak_changed=bool(changed[peak]),
        peak_row=peak,
        peak_relative=local["peak"],
        peak_margin=float(margin[peak]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("captures", type=Path)
    p.add_argument("local", type=Path, help="JSON lines output of max_mamba")
    args = p.parse_args()
    torch.set_num_threads(1)
    index = json.loads((args.weights / "model.safetensors.index.json").read_text())["weight_map"]
    results = []
    with args.local.open() as f:
        for r in map(json.loads, (line for line in f if line.startswith("{"))):
            if r["type"] != "moe":
                continue
            i = r["layer"]
            x = torch.load(args.captures / f"residual-{i-1}.pt", weights_only=True, mmap=True)[-384:]
            assert x.shape == (384, 2688) and x.dtype == torch.float32
            result = assess(args.weights, index, i, x, r["decode"])
            print(json.dumps(result), flush=True)
            results.append(result)
    if len(results) != 23 or len({r["layer"] for r in results}) != 23:
        raise ValueError("Expected one entry per expert layer")
    print(json.dumps({k: sum(r[k] for r in results) for k in ("rows", "changes", "after", "peak_changed")}))


if __name__ == "__main__":
    main()
