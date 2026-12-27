# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate MoE precision contributions on real activations with routes fixed."""

import argparse
import json
import time
from pathlib import Path

import torch

from .goldens import Checkpoint


def bf(x):
    return x.bfloat16().float()


def pair(x):
    h = bf(x)
    return h + bf(x - h)


def raw_gate(x, w, selected):
    s = (x @ w.T).sigmoid().gather(1, selected)
    return s * 2.5 / s.sum(1, keepdim=True)


def gate_scale(x, w, selected):
    # Match the Q24 gate, Q14 denominator and Q16 quotient in moe_writer.hpp.
    q = ((x @ w.T).sigmoid().gather(1, selected) * 2**24).long()
    den = (q.sum(1, keepdim=True) + 512) >> 10
    v = ((q * 160 + den // 2) // den.clamp_min(1)).float() / 65536
    # The conversion rounds halfway away from zero.
    return ((v.view(torch.int32) + 0x8000) & -65536).view(torch.float32)


def rel(x, ref):
    return float((x - ref).norm() / ref.norm())


@torch.inference_mode()
def measure(model, index, x, actual):
    block = model.block(index)
    a = block.mixer
    norm = block.norm(x)
    _, weights, ids = a.gate(norm)
    ids = ids.reshape(-1, 6)
    weights = weights.reshape(-1, 6)
    w = a.gate.weight
    raw = raw_gate(norm, w, ids)
    torch.testing.assert_close(raw, weights, rtol=1e-5, atol=2e-6)
    fixed = gate_scale(norm, w, ids)
    # Variant costs are observed on the same rows and the same top-six
    # as FP32. No compensating change of experts in these measurements.
    cases = {
        "fp": (norm, raw, lambda x: x),
        "input": (bf(norm), raw, lambda x: x),
        "activation": (norm, raw, bf),
        "gate": (norm, fixed, lambda x: x),
        "combined": (bf(norm), gate_scale(bf(norm), w, ids), bf),
        "paired": (pair(norm), raw_gate(pair(norm), w, ids), pair),
        "paired_q16": (pair(norm), gate_scale(pair(norm), w, ids), pair),
    }
    out = {k: torch.zeros(4, *x.shape) for k in cases}
    shared = a.shared_experts
    iw = shared.up_proj.weight.chunk(2)
    ow = shared.down_proj.weight.chunk(2, dim=1)
    for i in range(130):
        if i < 128:
            rows, slots = torch.where(ids == i)
            if len(rows) == 0:
                continue
            u = a.experts.up_proj[i]
            v = a.experts.down_proj[i]
        else:
            rows = torch.arange(len(x))
            u, v = iw[i - 128], ow[i - 128]
        products = {}
        values = []
        for key, (z, s, rounding) in cases.items():
            if id(z) not in products:
                products[id(z)] = (z[rows] @ u.T).relu().square()
            h = products[id(z)]
            values.append(rounding(h * s[rows, slots, None]) if i < 128 else rounding(h))
        stack = torch.cat(values).reshape(len(values) * len(rows), 4, 464).transpose(0, 1)
        down = torch.bmm(stack, v.T.reshape(4, 464, 2688)).reshape(4, len(values), len(rows), 2688)
        for j, k in enumerate(cases):
            out[k][:, rows] += down[:, j]
    ref = out["fp"].sum(0)
    result = {k: rel(y.sum(0), ref) for k, y in out.items()}
    result.update(tp=rel(bf(out["fp"]).sum(0), ref), all_bf=rel(bf(out["combined"]).sum(0), ref))
    if actual is not None:
        err = (actual - x - ref).norm(dim=1) / ref.norm(dim=1)
        result.update(device=rel(actual - x, ref), med=float(err.median()), p95=float(err.quantile(0.95)))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("capture", type=Path)
    p.add_argument("--layers", nargs="+", type=int, default=[1, 3, 6, 13, 22, 38])
    p.add_argument("--rows", type=int, default=384)
    p.add_argument("--threads", type=int, default=3)
    opts = p.parse_args()
    torch.set_num_threads(opts.threads)
    m = Checkpoint(opts.weights)
    start = time.monotonic()
    for i in opts.layers:
        a, b = [
            torch.load(opts.capture / f"residual-{j}.pt", mmap=True, weights_only=True)[-opts.rows :]
            for j in (i - 1, i)
        ]
        results = measure(m, i, a, b)
        print(json.dumps(dict(layer=i, elapsed=time.monotonic() - start, **results)), flush=True)
