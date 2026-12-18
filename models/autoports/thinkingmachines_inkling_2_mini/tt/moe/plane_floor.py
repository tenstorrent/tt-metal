# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Bound expert projection precision independently of hardware dot-product rounding."""

import argparse
from pathlib import Path

import torch
from torch.nn.functional import linear

from ...reference.weights import Checkpoint
from ..roofline import VISITS
from .precision import expert_weights
from .situ import rational, relative


def pieces(x, terms):
    for _ in range(terms):
        high = x.bfloat16().float()
        yield high
        x = x - high


def project(x, weight, terms):
    high, *rest = pieces(x, terms)
    product = linear(high, weight)
    for piece in rest:
        product += linear(piece, weight)
    return product


def sample(ckpt, model, visit, terms):
    # Hold selected IDs fixed. Compare computed route weights, gate/up
    # and activation independently against the same stored reference.
    saved = torch.load(model / f"reference/artifacts/micro_fp32/layer_{visit:02d}.pt", weights_only=True)
    count = len(saved["w13"])
    x = saved["mlp_input"][:count]
    ids = saved["router_ids"][:count]
    routes = saved["router_weights"][:count]
    output = saved["moe"][:count]
    prefix = f"layers.{VISITS[visit]}.mlp."
    scores = project(x, ckpt.raw(prefix + "gate.weight").float(), terms).sigmoid().gather(1, ids)
    predicted = scores * (8 / scores.sum(1, keepdim=True))
    pair = torch.zeros_like(saved["w13"])
    activation = torch.zeros_like(saved["activation"])
    fp_down, split_down, computed, exact = [torch.zeros_like(output) for _ in range(4)]
    for e in ids.unique().tolist():
        rows, slots = torch.where(ids == e)
        w, f = expert_weights(ckpt, prefix + "experts.w13_weight", [e])[e]
        pre = project(x[rows], w.float(), terms) * f
        pair[rows, slots] = pre
        gate, up = pre[..., 0::2], pre[..., 1::2]

        def situ(tanh):
            return 4 * tanh(gate * 0.25) * gate.sigmoid() * (25 * tanh(up * 0.04))

        y = situ(rational)
        activation[rows, slots] = y
        d, scale = expert_weights(ckpt, prefix + "experts.w2_weight", [e])[e]
        d = d.float()
        ref_weight = routes[rows, slots, None] * scale
        fp_down[rows] += linear(y * ref_weight, d)
        split_down[rows] += project(y * ref_weight, d, terms)
        computed[rows] += project(y * predicted[rows, slots, None] * scale, d, terms)
        exact[rows] += project(situ(torch.tanh) * predicted[rows, slots, None] * scale, d, terms)
    return dict(
        x=relative(sum(pieces(x, terms)), x),
        route=relative(predicted, routes),
        w13=relative(pair, saved["w13"]),
        activation=relative(activation, saved["activation"]),
        fp_down=relative(fp_down, output),
        split_down=relative(split_down, output),
        full=relative(computed, output),
        torch_tanh=relative(exact, output),
        tanh_delta=relative(computed, exact),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visits", type=int, nargs="+", default=[0, 5, 18, 23, 47])
    parser.add_argument("--terms", type=int, nargs="+", choices=(2, 3), default=[2, 3])
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = Path(__file__).resolve().parents[2]
    ckpt = Checkpoint(next((model.parents[3] / "hf/hub").glob("models--thinkingmachines--Inkling-2-Mini/snapshots/*")))
    for visit in args.visits:
        for terms in args.terms:
            errors = sample(ckpt, model, visit, terms)
            print(visit, terms, {name: float(f"{val:.4g}") for name, val in errors.items()}, flush=True)
            assert errors["full"] < 1e-5


if __name__ == "__main__":
    main()
