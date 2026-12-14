# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Autograd ops Qwen3.5 needs that ttml does not ship.

Slice/concat/split/sigmoid are reused from the DeepSeek port. The two new ops are
the Gated DeltaNet decay gate and a last-dim L2 norm (both match HF Qwen3.5).
"""

from __future__ import annotations

import ttml
import ttnn
from ttml.models.deepseek.autograd_ops import autograd_concat, autograd_sigmoid, autograd_split

__all__ = [
    "autograd_concat",
    "autograd_sigmoid",
    "autograd_split",
    "deltanet_decay",
    "sigmoid_fp32",
]


FULL = ttml.autograd.PreferredPrecision.FULL
NATIVE = ttml.autograd.PreferredPrecision.NATIVE


def _fp32(t):
    return t if t.dtype == ttnn.float32 else ttnn.typecast(t, ttnn.float32)


def _like(t, ref):
    return t if t.dtype == ref.dtype else ttnn.typecast(t, ref.dtype)


def _sum_to_param(g, param_shape):
    """Reduce a [B,1,T,H] gradient to a [1,1,1,H] parameter gradient."""
    out = g
    for dim in (0, 2):
        if out.shape[dim] != param_shape[dim]:
            out = ttnn.sum(out, dim=dim, keepdim=True)
    return out


class DeltaNetDecay(ttml.autograd.Function):
    """g = -exp(A_log) * softplus(a + dt_bias), in fp32 (HF Qwen3_5GatedDeltaNet).

    a: [B,1,T,HV]; A_log, dt_bias: [1,1,1,HV]. Inputs are read at full precision (fp32 masters, as HF reads them)
    and gradients returned in each input's native dtype. reset: optional [B,1,T,1] fp32 offsets, broadcast over the
    heads. Returns g [B,1,T,HV] fp32.
    """

    @staticmethod
    def forward(ctx, a, a_log, dt_bias, reset=None):
        u = ttnn.add(_fp32(a.get_value(FULL)), _fp32(dt_bias.get_value(FULL)))
        e = ttnn.exp(_fp32(a_log.get_value(FULL)))
        g = ttnn.neg(ttnn.multiply(e, ttnn.softplus(u)))
        ctx.save_for_backward(u, e, g)
        if reset is not None:  # constant per-token offset (packed-sequence resets); its gradient is not needed
            g = ttnn.add(g, _fp32(reset))
        ctx.a_ref = a.get_value(NATIVE)
        ctx.alog_ref = a_log.get_value(NATIVE)
        ctx.dtb_ref = dt_bias.get_value(NATIVE)
        return g

    @staticmethod
    def backward(ctx, grad_output):
        u, e, g = ctx.saved_tensors
        dg = _fp32(grad_output)
        # d softplus(u) / du = sigmoid(u)
        du = ttnn.neg(ttnn.multiply(ttnn.multiply(dg, e), ttnn.sigmoid(u)))
        # dg / dA_log = -exp(A_log) * softplus(u) = g
        dalog = ttnn.multiply(dg, g)
        param_shape = list(ctx.dtb_ref.shape)
        return (
            _like(du, ctx.a_ref),
            _like(_sum_to_param(dalog, param_shape), ctx.alog_ref),
            _like(_sum_to_param(du, param_shape), ctx.dtb_ref),
        )


class SigmoidFp32(ttml.autograd.Function):
    """beta = sigmoid(b) returned in fp32 (the gated delta rule forward requires fp32 beta)."""

    @staticmethod
    def forward(ctx, x):
        y = ttnn.sigmoid(_fp32(x.get_value(FULL)))
        ctx.save_for_backward(y)
        ctx.x_ref = x.get_value(NATIVE)
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (y,) = ctx.saved_tensors
        dx = ttnn.multiply(_fp32(grad_output), ttnn.multiply(y, ttnn.rsub(y, 1.0)))
        return _like(dx, ctx.x_ref)


def sigmoid_fp32(x):
    return SigmoidFp32.apply(x)


def deltanet_decay(a, a_log, dt_bias, reset=None):
    """reset: optional ttnn tensor [B,1,T,1] added to g (no gradient), e.g. packed-sequence state resets."""
    if reset is None:
        return DeltaNetDecay.apply(a, a_log, dt_bias)
    return DeltaNetDecay.apply(a, a_log, dt_bias, reset)
