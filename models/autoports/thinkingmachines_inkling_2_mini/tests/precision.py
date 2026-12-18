# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate short-chat sensitivity to casting operands, keeping FP32 reductions and softmax."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as functional

from ..reference import model
from ..reference.metrics import compare
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT

ROOT = Path(__file__).resolve().parents[1] / "reference/artifacts/short"


class RoundLinear:
    def __init__(self, mode):
        self.mode = mode

    def __getattr__(self, key):
        return getattr(functional, key)

    def linear(self, x, w, *args, **kwargs):
        if self.mode in ("all", "inputs") or (self.mode == "router" and w.shape[0] == 128):
            x = x.bfloat16().float()
        if self.mode in ("all", "weights"):
            w = w.bfloat16().float()
        return functional.linear(x, w, *args, **kwargs)


def evaluate(ckpt, mode):
    def get(key):
        return torch.load(ROOT / (key + ".pt"), mmap=True, weights_only=True)

    start = perf_counter()
    mismatches = []

    def layer(visit, index, pass_no, save):
        g = get(f"layer_{visit:02d}")
        route = (save["router_ids"].sort().values != g["router_ids"].sort().values).any(dim=-1)
        mismatches.append(route)

        def error(key):
            return round(float((save[key] - g[key]).norm() / g[key].norm()), 6)

        print(
            mode,
            visit,
            "changed routes",
            int(route.sum()),
            "output",
            error("output"),
            "residual",
            error("residual"),
            "elapsed",
            round(perf_counter() - start, 2),
            flush=True,
        )

    original = model.F
    try:
        model.F = RoundLinear(mode)
        _, candidate = model.Reference(ckpt).forward(get("ids"), get("positions"), save_layer=layer)
    finally:
        model.F = original
    scores = compare(get("logits"), candidate, get("positions"), get("mask"))
    print(mode, "reference KL", json.dumps(scores), "route changes", int(torch.stack(mismatches).sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=("all", "inputs", "weights", "router"),
        default=["all", "weights", "inputs", "router"],
    )
    args = parser.parse_args()
    torch.set_num_threads(2)
    for mode in args.mode:
        evaluate(Checkpoint(CHECKPOINT), mode)
