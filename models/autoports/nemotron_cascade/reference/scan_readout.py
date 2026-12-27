# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate the effects of SSD operand precision at the FP32 output projection.

Use the original 128-row per-layer teacher, 32-token blocks and K8
alignment groups. The lower FPU phases are estimates. This probe
does not alter the reference or score any device output.
"""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.models.nemotron_h import modeling_nemotron_h as hf

from .face_alignment import errors, exponent, truncate
from .goldens import Checkpoint
from .scan_control import rel, split
from .streaming import chunk_scan


def dot(a, b):
    """Apply HiFi4 error model to each pair of split operands, both in [..., rows, K]."""
    out = sum(a) @ sum(b).transpose(-1, -2)
    for aa in a:
        for bb in b:
            mats = (v.reshape(-1, *v.shape[-2:]) for v in (aa, bb, out))
            for x, w, z in zip(*mats, strict=True):
                wt = w.unflatten(-1, (-1, 8))
                e = exponent(wt)
                h = truncate(wt, e, 4)
                z.add_(errors(x.unflatten(-1, (-1, 8)), (e, h, wt - h)).sum(0))
    return out


def paired(x):
    return split(x, 5, True)


def pointwise(x, triple=False):
    if triple:
        step = torch.exp2((exponent(x).clamp_min(-1) - 4).float())
        high = (x / step).round().clamp(-31, 31) * step
        low = (x - high).bfloat16().float()
        return high, low, (x - high - low).bfloat16().float()
    step = torch.exp2((exponent(x).clamp_min(-3) - 5).float())
    high = (x / step).round().clamp(-63, 63) * step
    return high, (x - high).bfloat16().float()


def operands(x, dt, da, b, c, simulate):
    # Compute each group's C Bᵀ once before broadcasting to all heads.
    w = dot(paired(c), paired(b)) if simulate else c @ b.transpose(-1, -2)
    w = w.repeat_interleave(8, dim=1)
    w = w * hf.segment_sum(da.flatten(0, 1)).exp().view_as(w) * dt.transpose(-1, -2)
    cum = da.cumsum(-1)
    weighted = b.repeat_interleave(8, dim=1) * (cum[..., -1:] - cum).exp()[..., None]
    scaled = (x * dt).transpose(-1, -2)
    if simulate:
        # The BF16 transpose in the state update operates on two separate components.
        scaled = sum(split(scaled, 7))
        updates = dot(paired(scaled), paired(weighted.transpose(-1, -2)))
    else:
        updates = scaled @ weighted
    states = [torch.zeros_like(updates[0])]
    for j in range(len(x) - 1):
        states.append(states[-1] * cum[j, :, -1, None, None].exp() + updates[j])
    state = torch.stack(states)
    c = c.repeat_interleave(8, dim=1)
    readout = dot(paired(c), paired(state)) if simulate else c @ state.transpose(-1, -2)
    return w, readout * cum.exp()[..., None]


def probe(layer, data):
    scan, norm = [], []

    def collect(hidden, steps, A, B, C, **kwargs):
        dt = F.softplus(steps + kwargs["dt_bias"])
        da = (dt * A).reshape(-1, 32, 64).transpose(1, 2)
        x = hidden.reshape(-1, 32, 64, 64).transpose(1, 2)
        step = dt.reshape(-1, 32, 64).transpose(1, 2)[..., None]
        b, c = [v.reshape(-1, 32, 8, 128).transpose(1, 2) for v in (B, C)]
        scan.extend((x, step, da, b, c))
        return chunk_scan(hidden, steps, A, B, C, **kwargs)

    with (
        patch.object(hf, "mamba2_chunk_scan", collect),
        layer.mixer.norm.register_forward_pre_hook(lambda m, xs: norm.extend(xs)),
    ):
        out = layer(data[None], past_key_values=DynamicCache(config=layer.config))[0]
    act, gate = norm
    truth = layer.mixer.out_proj(layer.mixer.norm(act, gate))
    torch.testing.assert_close(truth[0], out - data, atol=5e-6, rtol=2e-6)
    x = scan[0]
    w, prior = operands(*scan, False)
    exact = w @ x + prior
    w, prior = operands(*scan, True)
    parts = split(w, 3)
    third = (w - sum(parts)).bfloat16().float()
    for mask in (0, 1, 2, 3, 7):
        a = (*parts, third) if mask & 2 else parts
        xt = x.transpose(-1, -2)
        b = pointwise(xt, bool(mask & 4)) if mask & 1 else split(xt, 7)
        delta = dot(a, b) + prior - exact
        mixed = layer.mixer.norm(act + delta.transpose(1, 2).reshape_as(act), gate)
        for bits in (3, 5) if not mask else (5, 6):
            got = layer.mixer.out_proj(sum(split(mixed, bits, bits >= 5)))
            print(f"output={bits} mask={mask} rel_l2={rel(got, truth):.8f}", flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("short", type=Path)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 2, 4, 32])
    args = parser.parse_args()
    torch.set_num_threads(2)
    ref = Checkpoint(args.weights)
    data = torch.load(args.short, weights_only=True, mmap=True)["hidden"]
    for idx in args.layers:
        print("layer", idx, flush=True)
        probe(ref.block(idx), data[idx])


if __name__ == "__main__":
    main()
