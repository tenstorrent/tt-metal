# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare attention operand precision with FP32 given the same residual and earlier cache."""

import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

if __package__:
    from .max_attention import compare, load, logical, sdpa, weights
else:
    from max_attention import compare, load, logical, sdpa, weights


def bf(x):
    return x.bfloat16().float()


def split(x):
    return bf(x) + bf(x - bf(x))


def probe(snapshot, root, layer, positions):
    now = time.monotonic()
    path = snapshot / f"attn-{layer}.pt"
    data = load(path)
    x = load(snapshot / f"residual-{layer-1}.pt")
    first = int(data["start"])
    table = data["table"].reshape(-1)[: (len(x) + first) // 128].long()
    k, v = [logical(data[key], table) for key in ("k", "v")]
    gamma, qw, kw, vw, ow = weights(root, layer)
    norm = F.rms_norm(x, (2688,), gamma, 1e-5)
    pos = torch.tensor(positions)
    off = pos - first
    assert int(off.min()) >= 0 and int(off.max()) < len(x)
    qs = norm[off]
    proj = lambda x: F.linear(x, qw).view(-1, 32, 128)
    q = torch.stack([proj(qs), bf(proj(bf(qs))), bf(proj(split(qs))), proj(split(qs))])
    prefix, stats = sdpa(q, k, v, torch.full_like(pos, first - 1), first, 16384)

    def replay(mode, operand):
        tail_k, tail_v = [F.linear(operand(norm), w).view(-1, 2, 128).transpose(0, 1) for w in (kw, vw)]
        if mode:
            tail_k, tail_v = bf(tail_k), bf(tail_v)
        sl = slice(mode, mode + 1)
        exact, local = sdpa(q[sl], tail_k, tail_v, off, 0, 16384)
        delta = (local[..., 0] - stats[sl, ..., 0]) + stats[sl, ..., 1].log() - local[..., 1].log()
        return torch.lerp(prefix[sl], exact, delta.sigmoid().unsqueeze(-1))[0].flatten(1)

    truth = replay(0, lambda z: z)
    target = F.linear(truth, ow)
    ref = x[off] + target
    out = {}

    def record(name, mixed, orig):
        hidden = F.linear(mixed, ow)
        parts = [F.linear(u, w) for u, w in zip(mixed.chunk(4, -1), ow.chunk(4, -1), strict=True)]
        rounded = sum(bf(part) for part in parts)
        out[name] = dict(
            mixer=compare(orig, truth)["rel"],
            operand=compare(mixed, truth)["rel"],
            o=compare(hidden, target)["rel"],
            post=compare(hidden + x[off], ref)["rel"],
            worst=compare(hidden + x[off], ref)["worst"],
            bf_partial=compare(rounded + x[off], ref)["rel"],
        )

    for mode, operand in enumerate((lambda z: z, bf, split, split)):
        trans = truth if mode == 0 else replay(mode, operand)
        for label, post in (("packed", bf), ("split", split)):
            record(f"{mode}.{label}", post(trans), trans)
    print(json.dumps(dict(layer=layer, positions=positions, results=out, elapsed=time.monotonic() - now)), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("positions", nargs="+", type=int)
    p.add_argument("--layers", nargs="+", type=int, default=[5, 12, 19, 26, 33, 42])
    args = p.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        for i in args.layers:
            probe(args.snapshot, args.weights, i, args.positions)
