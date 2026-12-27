# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compare candidate two-term activation grids using an inferred HiFi4 error model.

The high-phase model follows tt/tp_alignment.py. Lower phase shifts are
hypotheses based on retained fraction widths. This estimates candidates
to measure on the device and does not replace a hardware accuracy check.
"""

import argparse
from pathlib import Path

import torch

from .goldens import Checkpoint


def exponent(x):
    return torch.where(x == 0, -1000, torch.frexp(x.abs()).exponent - 1)


def truncate(x, e, bits):
    q = torch.exp2((e - bits).float().clamp_min(-126))
    return torch.trunc(x / q) * q


def errors(x, weight_parts):
    """Sum errors over K16 groups and return a matrix per phase."""
    ex = exponent(x)
    ew, wh, wl = weight_parts
    xh = truncate(x, ex, 6)
    xl = x - xh
    mx = ex[:, None] + ew[None]
    quantum = torch.exp2((mx.amax(-1, keepdim=True) - 10).float().clamp_min(-110))
    terms = []
    for a, b, shift in [(xh, wh, 0), (xh, wl, 4), (xl, wh, 6), (xl, wl, 10)]:
        product = a[:, None] * b[None]
        q = quantum * (2.0**-shift)
        aligned = torch.trunc(product.abs() / q + 0.5) * q * product.sign()
        terms.append((aligned - product).sum((-2, -1)))
    return torch.stack(terms)


def candidates(x, e):
    for bits in (7, 4, 3, 2):
        q = torch.exp2((e - bits).float().clamp_min(-126))
        yield f"bf{bits}", (x / q).round() * q
    peak = torch.frexp(x.square().mean().sqrt()).exponent.item() - 1
    for bits in (2, 3, 4, 5, 6):
        q = 2.0 ** (peak - bits)
        yield f"abs{bits}", (x / q).round() * q
        yield f"cut{bits}", torch.where(x.abs() < q, 0, x)
        group = torch.exp2((e.amax(-1, keepdim=True) - bits).float().clamp_min(-126))
        yield f"face{bits}", (x / group).round() * group


def sweep(a, weight):
    w = weight.contiguous().view(len(weight), -1, 16)
    ew = exponent(w)
    wh = truncate(w, ew, 4)
    parts = ew, wh, w - wh
    truth = a @ w.flatten(1).T
    x = a.contiguous().view(len(a), -1, 16)
    print("grid quantization hh hh+quantization high low total", flush=True)
    for label, high in candidates(x, exponent(x)):
        high = high.bfloat16().float()
        low = (x - high).bfloat16().float()
        quant = (high + low - x).flatten(1) @ w.flatten(1).T
        first = errors(high, parts)
        second = errors(low, parts)
        delta = first + second
        residuals = quant, delta[0], delta[0] + quant, first.sum(0), second.sum(0), delta.sum(0) + quant
        print(label, *(f"{r.norm() / truth.norm():.8f}" for r in residuals), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("golden", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 2, 32])
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    model = Checkpoint(args.snapshot)
    source = torch.load(args.golden, mmap=True, weights_only=True)["hidden"]
    for i in args.layers:
        layer = model.block(i)
        x = layer.norm(source[i, 1::8])
        w = layer.mixer.in_proj.weight[13::101]
        print("layer", i, x.shape, w.shape, flush=True)
        sweep(x, w)


if __name__ == "__main__":
    main()
