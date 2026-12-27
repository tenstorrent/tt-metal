# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate a K8 shared-exponent split on actual million-token attention operands."""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from models.autoports.nemotron_cascade.reference.face_alignment import errors, exponent, truncate
from models.autoports.nemotron_cascade.tt.max_attention import load, weights


def grid(x, bits, width):
    if bits == 0:
        h = x
    else:
        e = exponent(x.reshape(len(x), -1, width)).amax(-1, keepdim=True)
        q = torch.exp2((e - bits).float().clamp_min(-126))
        h = ((x.reshape(len(x), -1, width) / q).round() * q).reshape_as(x)
    h = h.bfloat16().float()
    return h, (x - h).bfloat16().float()


def sweep(x, w):
    # Estimate only matmul error. Full trajectories must also include
    # preceding accumulation errors, activation nonlinearities and TP.
    truth = x @ w.T
    wm = w.reshape(len(w), -1, 8)
    ew = exponent(wm)
    wh = truncate(wm, ew, 4)
    parts = ew, wh, wm - wh
    result = {}
    for bits, width in ((0, 8), (2, 8), (3, 8), (4, 8), (3, 16)):
        h, l = grid(x, bits, width)
        quant = (h + l - x) @ w.T
        err = sum(errors(t.reshape(len(t), -1, 8), parts).sum(0) for t in (h, l)) + quant
        result[f"{bits}/{width}"] = float(err.norm() / truth.norm())
    return result


def run(args, i):
    data = load(args.snapshot / f"attn-{i}.pt")
    prior = load(args.snapshot / f"residual-{i-1}.pt")
    gamma, qw, kw, vw, ow = weights(args.weights, i)
    selected = torch.linspace(0, data["qkv"].shape[1] - 1, 12).round().long()
    x = F.rms_norm(prior[selected], (2688,), gamma, 1e-5)
    mixed = data["mixed"][:, selected].float().transpose(0, 1).reshape(len(x), 4096)
    projected = F.linear(x, qw).view(len(x), 2, 16, 128)
    table = data["table"].flatten().long()
    rows = torch.cat((torch.arange(32), torch.arange(128, 1048576, 8192)))
    cache = data["k"].reshape(2, -1, 128)[:, table[rows // 128] * 128 + rows % 128].float()
    result = {"q": sweep(x, qw[11::121]), "kv": sweep(x, torch.cat((kw[::16], vw[::16]))), "o": sweep(mixed, ow[7::85])}
    for rank in (0, 1):
        result[f"qk{rank}"] = sweep(projected[:, rank].reshape(-1, 128), cache[rank])
    print(json.dumps(dict(layer=i, results=result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--layers", nargs="+", type=int, default=[5, 12, 19, 26, 33, 42])
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        for layer in args.layers:
            run(args, layer)
