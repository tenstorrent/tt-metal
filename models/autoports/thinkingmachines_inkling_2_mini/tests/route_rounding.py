# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Separate activation rounding effects on the first routing margin from reduction error."""

import argparse
from pathlib import Path
from time import monotonic

import torch

from ..reference.model import Reference, rms
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from .agent_drift import load


def pair(x, half):
    def term(z, power):
        if not half:
            return z.bfloat16().float()
        scaled = z * (2.0**power)
        value = scaled.masked_fill(scaled.abs() < 2**-14, 0).half()
        assert torch.isfinite(value).all()
        return value.float() * (2.0**-power)

    a = term(x, 6)
    return a + term(x - a, 16)


def run(args):
    start = monotonic()
    ckpt = Checkpoint(CHECKPOINT)
    model = Reference(ckpt)
    trace = load(args.gradient)
    grad = trace["grad"]
    ids = load(args.root / "ids.pt")
    x = rms(ckpt.raw("embed.weight")[ids].float(), model.cfg.rms_norm_eps, ckpt.tensor("embed_norm.weight"))
    blocks = ()
    total = torch.zeros(2, 5, dtype=torch.float64)
    for v in range(trace["visit"] + 1):
        g = load(args.layers / f"layer_{v:02d}.pt")
        assert v == g["layer"] == g["visit"] and g["pass_index"] == 0
        w = ckpt.layer(v, experts=None)
        save = {}
        mlp, residual, new = model.prepare_layer(v, w, x.detach().requires_grad_(), blocks, save=save)
        torch.testing.assert_close(mlp, g["mlp_input"], rtol=0, atol=0)
        torch.testing.assert_close(residual, g["residual"], rtol=0, atol=0)
        inputs = [save[k + "_input"] for k in "qkv"]
        dq, dk, dv, do = torch.autograd.grad(residual, (*inputs, save["attn"]), grad_outputs=grad[v]["residual"])
        with torch.no_grad():
            gated = save["context"].flatten(1) * save["gate"]
            dgated = do @ w["attn.wo_ud.weight"]
            data = (*inputs, gated, mlp)
            derivatives = (dq, dk, dv, dgated, grad[v]["mlp_input"])
            for fmt in [False, True]:
                parts = torch.stack(
                    [
                        ((pair(c, fmt) - c).double() * d.double()).sum() * 1e6
                        for c, d in zip(data, derivatives, strict=True)
                    ]
                )
                total[int(fmt)] += parts
                print("rounding", v, fmt, parts.tolist(), "elapsed", monotonic() - start, flush=True)
        blocks = tuple(t.detach() for t in new)
        x = g["output"]
    print("total Q K V WO MLP", total.tolist(), "combined", total.sum(1).tolist(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "layers", "gradient"):
        p.add_argument("--" + name, type=Path, required=True)
    torch.set_num_threads(5)
    run(p.parse_args())
