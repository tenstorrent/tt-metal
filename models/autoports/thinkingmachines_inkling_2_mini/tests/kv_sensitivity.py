# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Isolate cache rounding on frozen 32K queries and early routing margins."""

import argparse
from pathlib import Path
from time import perf_counter

import torch

from ..reference.model import Reference, rms
from ..reference.weights import Checkpoint
from ..serving.launch import CHECKPOINT
from ..tt.attention.packing import byte_code, byte_low, half_rhs, offset_code, offset_low
from .cache_drift import attend, l2, load


def roundings(x):
    """Decode stored high and residual to FP64 before adding the two words."""
    high = half_rhs(x)
    base = high.double() / 512
    yield "single", base
    yield "expanded", base + half_rhs(x - base.float()).double() / 512
    code = byte_code(x, high, ninth_bit=True)
    yield "signed", base + byte_low(high, code, ninth_bit=True).double() / 512
    upper, code = offset_code(x, ninth_bit=True)
    yield "offset", (upper.double() + offset_low(upper, code, ninth_bit=True).double()) / 512


def sensitivity(ckpt, args):
    model = Reference(ckpt)
    traces = [load(p) for p in args.gradients]
    assert len({t["visit"] for t in traces}) == len(traces)
    ids = load(args.ids)
    x = rms(ckpt.raw("embed.weight")[ids].float(), model.cfg.rms_norm_eps, ckpt.tensor("embed_norm.weight"))
    blocks = ()
    for visit in range(max(t["visit"] for t in traces) + 1):
        g = load(args.layers / f"layer_{visit:02d}.pt")
        assert visit == g["visit"] == g["layer"] and len(x) == len(g["output"])
        w = ckpt.layer(visit, experts=None)
        saved = {}
        _, residual, states = model.prepare_layer(visit, w, x.detach().requires_grad_(), blocks, save=saved)
        torch.testing.assert_close(g["residual"], residual, rtol=0, atol=0)
        kv = (saved["k"], saved["v"])
        basis = torch.stack(kv).detach()
        directions = {k: v - basis for k, v in roundings(basis)}
        live = [t for t in traces if t["visit"] >= visit]
        for i, trace in enumerate(live):
            seed = trace["grad"][visit]["residual"]
            grad = torch.autograd.grad(residual, kv, grad_outputs=seed, retain_graph=i + 1 < len(live))
            vector = torch.stack(grad).double()
            change = {k: float((v * vector).sum()) * 1e6 for k, v in directions.items()}
            print("effect ppm", trace["visit"], trace["position"], visit, change, flush=True)
        blocks = tuple(b.detach() for b in states)
        x = g["output"]


def suffix(ckpt, args):
    for visit in range(48):
        g = load(args.prefix / f"layer_{visit:02d}.pt")
        assert g["start"] == 32768
        proj = ckpt.tensor(f'layers.{g["layer"]}.attn.rel_logits_proj.proj').double()
        past = len(g["history_k"])
        ref = torch.stack([torch.cat((g["history_" + name], g[name])) for name in ("k", "v")])
        ix = torch.arange(0, len(g["q"]), args.stride)
        ctrl = {k: g[k].double() for k in ("q", "rel", "sink")}
        ctrl["history_start"] = g["history_start"]

        def context(pair):
            ctrl["k"], ctrl["v"] = pair[:, past:]
            return attend(ctrl, pair[:, :past], proj, ix)[0]

        exact = context(ref.double())
        assert l2(exact, g["context"][ix].double()) < 1e-5
        errors = {k: 1e6 * float(l2(context(v), exact)) for k, v in roundings(ref)}
        print("context ppm", visit, errors, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", required=True, type=Path)
    p.add_argument("--layers", required=True, type=Path)
    p.add_argument("--gradients", required=True, type=Path, nargs="+")
    p.add_argument("--prefix", required=True, type=Path)
    p.add_argument("--stride", type=int, default=32)
    opts = p.parse_args()
    torch.set_num_threads(5)
    start = perf_counter()
    ckpt = Checkpoint(CHECKPOINT)
    sensitivity(ckpt, opts)
    print("gradient seconds", perf_counter() - start, flush=True)
    suffix(ckpt, opts)
    print("total seconds", perf_counter() - start, flush=True)
