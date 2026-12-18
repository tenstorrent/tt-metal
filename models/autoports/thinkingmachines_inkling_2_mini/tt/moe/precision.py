# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU error attribution for exact expert weights and two-term BF16 activations."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import linear

from ...reference.weights import Checkpoint, dequantize
from ..roofline import VISITS


def expert_weights(ckpt, key, selected):
    """Return inner BF16-exact weights and independent outer factors."""
    data = ckpt.raw(key)
    scale = ckpt.raw(key + "_scale")
    factors = torch.ones(len(data))
    outer = key + "_amax" in ckpt.files
    if outer:
        factors = ckpt.raw(key + "_amax").float() / ckpt.raw(key + "_outer_scale_denominator").float()

    def read(expert):
        block = slice(expert, expert + 1)
        original = (data[block], scale[block])
        if outer:
            inner = dequantize(*original, torch.ones(1), torch.ones(1))[0]
        else:
            inner = dequantize(*original)[0]
        packed = inner.bfloat16()
        assert torch.equal(packed.float(), inner)
        return packed

    return {expert: (read(expert), factors[expert]) for expert in selected}


def accumulate(x, weight, split):
    high = x.bfloat16().float()
    y = linear(high, weight)
    if split:
        y += linear((x - high).bfloat16().float(), weight)
    return y


def measure(ckpt, golden, visit, rows):
    index = VISITS[visit]
    prefix = f"layers.{index}.mlp."
    g = torch.load(golden / f"layer_{visit:02d}.pt", weights_only=True)
    x = g["mlp_input"][:rows].float()
    gate = ckpt.raw(prefix + "gate.weight")
    bias = ckpt.raw(prefix + "gate.bias")
    assert torch.equal(gate.float(), gate.bfloat16().float())
    picks = g["router_ids"][:rows]
    used = sorted(int(v) for v in picks.unique())
    pair = expert_weights(ckpt, prefix + "experts.w13_weight", used)
    down = expert_weights(ckpt, prefix + "experts.w2_weight", used)
    print(f"visit {visit}, layer {index}, {len(used)} experts", flush=True)
    # Fix the selected expert set to separate arithmetic errors from top-k changes.
    routes = {}
    for split in (False, True):
        scores = accumulate(x, gate.float(), split).sigmoid()
        ids = (scores + bias.float()).topk(8).indices
        changed = (ids.sort(1).values != picks.sort(1).values).any(1)
        r = scores.gather(1, picks)
        routes[split] = r * (8.0 / r.sum(1, keepdim=True))
        print("input terms", 1 + int(split), "changed routes", int(changed.sum()))

    # Columns select exact W13, exact W2, a low input term and a low SiTU term.
    variants = {
        "current": (False, False, False, False),
        "gate": (True, False, False, False),
        "down": (False, True, False, False),
        "scaled": (True, True, False, False),
        "scaled+x": (True, True, True, False),
        "scaled+a": (True, True, False, True),
        "scaled+x+a": (True, True, True, True),
    }
    outputs = {name: torch.zeros_like(x) for name in variants}
    for e in used:
        token, rank = torch.where(picks == e)
        pair_inner, s13 = pair[e]
        down_inner, s2 = down[e]
        w13, w2 = pair_inner.float(), down_inner.float()
        old13 = (w13 * s13).bfloat16().float()
        old2 = (w2 * s2).bfloat16().float()
        projections = {}
        for name, (exact13, exact2, low_x, low_a) in variants.items():
            key = exact13, low_x
            if key not in projections:
                p = accumulate(x[token], w13 if exact13 else old13, low_x)
                if exact13:
                    p *= s13
                q, u = p[:, 0::2], p[:, 1::2]
                projections[key] = (q / 4).tanh() * q.sigmoid() * (u / 25).tanh() * 100
            weight = routes[low_x][token, rank, None]
            activation = projections[key] * (weight * s2 if exact2 else weight)
            y = accumulate(activation, w2 if exact2 else old2, low_a)
            outputs[name].index_add_(0, token, y)
    ref = g["moe"][:rows]
    for name, out in outputs.items():
        err = float((out - ref).norm() / ref.norm())
        gain = float((out * ref).sum() / ref.square().sum())
        print(f"{visit:02} {name:<12} rel {err:.7g} gain {gain:.7f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, choices=range(1, 33), default=32)
    ap.add_argument("--visits", type=int, nargs="+", default=[0, 5, 18, 23, 47])
    args = ap.parse_args()
    torch.set_num_threads(4)
    model = Path(__file__).resolve().parents[2]
    ckpt = Checkpoint(next((model.parents[3] / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    for visit in args.visits:
        measure(ckpt, model / "reference/artifacts/micro_fp32", visit, args.rows)


if __name__ == "__main__":
    main()
