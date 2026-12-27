# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Replay the pinned trajectory and explain large KL rows by layer."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

from .goldens import Checkpoint
from .streaming import streamed_block


def load(path):
    return torch.load(path, mmap=True, weights_only=True)


def reference(weights, g, out, count):
    # Use the same lengths and thread counts as trajectory.generate.
    start = time.monotonic()
    out.mkdir(parents=True, exist_ok=False)
    model = Checkpoint(weights)
    x = F.embedding(g["tokens"], model.weight("backbone.embeddings.weight"))
    torch.save(x[-count:].clone(), out / "-1.pt")
    for i, kind in enumerate(model.config.layers_block_type):
        layer = model.block(i)
        streamed_block(layer, x)
        del layer
        if not torch.isfinite(x).all():
            raise ArithmeticError(f"Nonfinite layer {i}")
        torch.save(x[-count:].clone(), out / f"{i}.pt")
        print(i, kind, time.monotonic() - start, flush=True)
    z = model.logits(x[g["positions"]])
    delta = (z - g["logits"]).abs().max()
    print("Logit max delta", float(delta), flush=True)
    torch.testing.assert_close(z, g["logits"], rtol=0, atol=0)
    torch.save(z, out / "verified.pt")
    print("Verified", len(z), time.monotonic() - start, flush=True)


def analyze(weights, g, out, count, observed):
    """Sort by KL alone, without filtering misses by argmax or confidence."""
    z = load(out / "verified.pt")
    torch.testing.assert_close(z, g["logits"], rtol=0, atol=0)
    device = load(observed / "observed.pt")
    kl = (z.softmax(-1) * (z.log_softmax(-1) - device.log_softmax(-1))).sum(-1)
    kl.masked_fill_(~g["score_mask"], 0)
    top = kl.topk(12).indices
    positions = g["positions"][top]
    rows = positions - (len(g["tokens"]) - count)
    assert rows.min() >= 0
    print(json.dumps(dict(positions=positions.tolist(), kl=kl[top].tolist(), fraction=float(kl[top].sum() / kl.sum()))))
    paths = json.loads((weights / "model.safetensors.index.json").read_text())["weight_map"]

    def value(key):
        with safe_open(weights / paths[key], framework="pt") as f:
            return f.get_tensor(key).float()

    def relative(x, y):
        return ((x - y).norm(dim=1) / y.norm(dim=1).clamp_min(1e-8)).tolist()

    a = b = load(out / "-1.pt")[rows]
    for i in range(52):
        x = load(out / f"{i}.pt")[rows]
        y = load(observed / f"residual-{i}.pt")[rows]
        report = dict(layer=i, relative=relative(y, x), branch=relative(y - b, x - a))
        key = f"backbone.layers.{i}."
        if key + "mixer.gate.weight" in paths:
            gamma = value(key + "norm.weight")
            gate = value(key + "mixer.gate.weight").T
            bias = value(key + "mixer.gate.e_score_correction_bias")

            def scores(r):
                v = r * torch.rsqrt(r.square().mean(dim=-1, keepdim=True) + 1e-5) * gamma
                return ((v @ gate).sigmoid() + bias).topk(7)

            ideal = scores(a)
            inherited = scores(b)
            orig = ideal.indices[:, :6].sort(1).values
            other = inherited.indices[:, :6].sort(1).values
            report["inherited"] = (orig != other).any(1).int().tolist()
            report["gap"] = (ideal.values[:, 5] - ideal.values[:, 6]).tolist()
        print(json.dumps(report), flush=True)
        a, b = x, y


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("golden", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--observed", type=Path, help="Directory from tt.max_suffix. Analyze instead of generating.")
    a = p.parse_args()
    g = load(a.golden)
    count, threads = {1024: (1024, 3), 33152: (1408, 6)}[len(g["tokens"])]
    if a.observed is None:
        torch.set_num_threads(threads)
        reference(a.weights, g, a.output, count)
    else:
        torch.set_num_threads(2)
        analyze(a.weights, g, a.output, count, a.observed)


if __name__ == "__main__":
    main()
