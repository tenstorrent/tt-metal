# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Measure FP32 sensitivity to expert accumulation order using unchanged router outputs."""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..reference.metrics import compare
from ..reference.model import Reference, short_conv, softcap
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT


def reverse_moe(x, w, cfg):
    # The same scores, selected ids, route normalization, expert weights
    # and token order as reference.model.moe. Only the sum is reversed.
    scores = F.linear(x, w["mlp.gate.weight"]).sigmoid()
    selected = torch.topk(scores + w["mlp.gate.bias"], cfg.num_experts_per_tok, dim=-1, sorted=False).indices
    route = scores.gather(1, selected)
    route = route / (route.sum(-1, keepdim=True) + 1e-20) * cfg.route_scale
    output = torch.zeros_like(x)
    for expert in reversed(range(cfg.n_routed_experts)):
        slot, token = torch.where(selected.T == expert)
        if token.numel() == 0:
            continue
        pair = F.linear(x[token], w["mlp.experts.w13_weight"][expert])
        gate, up = pair[..., 0::2].contiguous(), pair[..., 1::2].contiguous()
        activation = softcap(gate, cfg.mlp_gate_softcap) * gate.sigmoid() * softcap(up, cfg.mlp_up_softcap)
        y = F.linear(activation, w["mlp.experts.w2_weight"][expert])
        output.index_add_(0, token, y * route[token, slot, None])
    return output, selected


class OrderedReference(Reference):
    def __init__(self, checkpoint, goldens):
        super().__init__(checkpoint)
        self.goldens = goldens
        self.visit = 0

    def layer(self, index, w, x, blocks, messages=None, save=None):
        hidden, residual, blocks = self.prepare_layer(index, w, x, blocks, messages)
        experts, choices = reverse_moe(hidden, w, self.cfg)
        out = residual + short_conv(experts, w["mlp_sconv.weight"])
        g = torch.load(self.goldens / f"layer_{self.visit:02d}.pt", weights_only=True, map_location="cpu", mmap=True)
        assert g["layer"] == index
        expected = g["router_ids"]
        rows = len(expected)
        changed = (expected.sort().values != choices[-rows:].sort().values).any(-1)
        relative = (out[-rows:] - g["output"]).norm() / g["output"].norm()
        if self.visit == 0:
            assert not changed.any() and relative < 1e-6
        print("order", self.visit, "rows", rows, "changed", int(changed.sum()), "relative", float(relative), flush=True)
        self.visit += 1
        return out, blocks


def run(root, dataset):
    t = time.monotonic()
    directory = root / dataset

    def load(name):
        return torch.load(directory / (name + ".pt"), weights_only=True, mmap=True, map_location="cpu")

    net = OrderedReference(Checkpoint(CHECKPOINT), root / ("tail32k" if dataset == "long" else dataset))
    positions = load("positions")
    _, logits = net.forward(
        load("ids"), positions, progress=lambda v, *args: print("seconds", v, time.monotonic() - t, flush=True)
    )
    print("alternate", dataset, compare(load("logits"), logits, positions, load("mask")), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--datasets", nargs="+", choices=("micro_fp32", "short", "long"), default=["short", "long"])
    p.add_argument("--threads", type=int, default=5)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    for name in args.datasets:
        run(args.root, name)
