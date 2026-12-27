# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Estimate isolated SSD arithmetic errors on the inputs used by tt.test_scan_face.

The dot-product model uses K8 high-phase alignment. As in face_alignment,
the lower-phase shifts are estimates. Only device comparisons test the kernels.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F
from transformers import DynamicCache
from transformers.models.nemotron_h import modeling_nemotron_h as hf

from .face_alignment import errors, exponent, truncate
from .goldens import Checkpoint
from .streaming import chunk_scan


def approximate_softplus(x):
    # Blackhole ckernel_sfpu_softplus.h without INP_FLOAT32. Use the
    # polynomial coefficients with ordinary PyTorch arithmetic.
    y = torch.addcmul(x.new_tensor(127.0), x.abs(), x.new_tensor(-1.4426950216293335))
    n = torch.trunc(y)
    r = y - n
    p = 1 + r * (0.6954193115234375 + r * (0.226318359375 + 0.078125 * r))
    u = torch.where(y > 0, torch.ldexp(p, n.int() - 127), 0.0)
    h = -0.497802734375 + u * (0.309326171875 + u * (-0.1614990234375 + u * 0.04315185546875))
    return x.clamp_min(0) + u * (1 + u * h)


def rel(actual, target):
    return float((actual - target).norm() / target.norm())


def split(x, bits, cap=False):
    if bits == 7:
        high = x.bfloat16().float()
    else:
        v = x.unflatten(-1, (-1, 8))
        e = exponent(v).amax(-1, keepdim=True)
        step = torch.exp2((e - bits).clamp_min(-110).float())
        q = (v / step).round()
        if cap:
            limit = 2 ** (bits + 1) - 1
            q = q.clamp(-limit, limit)
        high = (q * step).reshape_as(x)
    return high, (x - high).bfloat16().float()


def carry_quantization(x, dt, b, cum):
    """Store the high/low pairs as BF16, omitting any extra FPU product loss."""
    xt = (x * dt).transpose(-1, -2)
    decay = (cum[..., -1:] - cum).exp()
    carry = cum[..., -1, None, None].exp()
    bt = b.transpose(-1, -2) * decay[..., None, :]

    def propagate(a, b):
        updates = a @ b.transpose(-1, -2)
        s = updates[0]
        for i in range(1, len(updates)):
            s = s * carry[i] + updates[i]
        return s

    truth = propagate(xt, bt)
    xt = sum(split(xt, 7))  # The first pair is transposed before re-splitting.
    out = {}
    for a, b in [(4, 4), (5, 5), (6, 6), (4, 6), (6, 4)]:
        for cap in (False, True):
            got = propagate(sum(split(xt, a, cap)), sum(split(bt, b, cap)))
            out[f"{a},{b},{int(cap)}"] = rel(got, truth)
    return out


def aligned_readout(w, x):
    left, right = split(w, 3), split(x, 7)
    out = sum(left) @ sum(right)
    for i in left:
        for j in right:
            for a, b, z in zip(i.flatten(0, 1), j.flatten(0, 1), out.flatten(0, 1), strict=True):
                operand = b.T.reshape(64, 4, 8)
                e = exponent(operand)
                h = truncate(operand, e, 4)
                z.add_(errors(a.reshape(32, 4, 8), (e, h, operand - h)).sum(0))
    return out


@torch.inference_mode()
def probe(layer, data, readout):
    scan, norm = [], []

    def reference(hidden, steps, A, B, C, **kwargs):
        dt = F.softplus(steps + kwargs["dt_bias"])
        da = (dt * A).reshape(-1, 32, 64).transpose(1, 2)
        x = hidden.reshape(-1, 32, 64, 64).transpose(1, 2)
        step = dt.reshape(-1, 32, 64).transpose(1, 2)[..., None]
        b, c = [v.reshape(-1, 32, 8, 128).transpose(1, 2).repeat_interleave(8, dim=1) for v in (B, C)]
        scan.extend((x, step, da, b, c))
        return chunk_scan(hidden, steps, A, B, C, **kwargs)

    def approximation(*args, **kwargs):
        kwargs["chunk_size"] = 32
        with patch.object(F, "softplus", approximate_softplus):
            return chunk_scan(*args, **kwargs)

    def run(fn):
        with patch.object(hf, "mamba2_chunk_scan", fn):
            cache = DynamicCache(config=layer.config)
            y = layer(data[None], past_key_values=cache)[0]
            return y - data, cache.layers[layer.mixer.layer_idx].recurrent_states[0]

    with layer.mixer.norm.register_forward_pre_hook(lambda m, x: norm.extend(x)):
        target, state = run(reference)
    got, actual = run(approximation)
    x, dt, da, b, c = scan
    result = dict(
        softplus_branch=rel(got, target),
        softplus_state=rel(actual, state),
        grid=carry_quantization(x, dt, b, da.cumsum(-1)),
    )
    if readout:
        y, gate = norm

        def project(v):
            return layer.mixer.out_proj(layer.mixer.norm(v, gate))

        truth = project(y)
        torch.testing.assert_close(truth[0], target, atol=5e-6, rtol=2e-6)
        w = (c @ b.transpose(-1, -2)) * hf.segment_sum(da.flatten(0, 1)).exp().view(-1, 64, 32, 32)
        for label, lhs, rhs in (("time_on_x", w, x * dt), ("time_on_w", w * dt.transpose(-1, -2), x)):
            delta = aligned_readout(lhs, rhs) - lhs @ rhs
            result[label] = rel(project(y + delta.transpose(1, 2).reshape_as(y)), truth)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("short", type=Path)
    p.add_argument("--layers", type=int, nargs="+", default=[0, 2, 32])
    args = p.parse_args()
    torch.set_num_threads(1)
    ref = Checkpoint(args.weights)
    data = torch.load(args.short, weights_only=True, mmap=True)["hidden"]
    for idx in args.layers:
        layer = ref.block(idx)
        for length in (128, 1024):
            rows = torch.cat([torch.arange(128).roll(13 * i) for i in range(length // 128)])
            result = probe(layer, data[idx][rows], length == 128)
            print(json.dumps(dict(layer=idx, rows=length, **result)), flush=True)
