# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3.5's own autograd ops and its DeltaNet q/k L2 norm, forward and backward, against torch autograd (fp32)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import ttml  # noqa: E402
from tensor_helpers import relative_l2  # noqa: E402
from ttml.models.qwen3_5.autograd_ops import deltanet_decay, sigmoid_fp32  # noqa: E402
from ttml.models.qwen3_5.gated_deltanet import Qwen3_5GatedDeltaNet  # noqa: E402
from ttml.models.qwen3_5.packing import RESET  # noqa: E402

import ttnn  # noqa: E402

pytestmark = pytest.mark.requires_device

FP32 = ttnn.DataType.FLOAT32
B, T, HV = 1, 64, 32
# ttnn's fp32 exp / softplus / sigmoid are approximations: measured relative L2 ~1e-3 forward, ~1.7e-3 backward
# (a wrong or missing backward term moves gradients by O(1)).
FW_TOL, BW_TOL = 2e-3, 5e-3


def _leaf(arr):
    t = ttml.autograd.Tensor.from_numpy(np.ascontiguousarray(arr, np.float32), ttnn.Layout.TILE, FP32)
    t.set_requires_grad(True)
    return t


def _backward(out, weight):
    ttml.ops.unary.mean(
        ttml.ops.binary.mul(out, ttml.autograd.Tensor.from_numpy(weight, ttnn.Layout.TILE, FP32))
    ).backward(False)
    ttml.autograd.AutoContext.get_instance().reset_graph()


@pytest.mark.parametrize("with_reset", [False, True])
def test_deltanet_decay_matches_torch(with_reset):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((B, 1, T, HV)).astype(np.float32)
    a_log = np.log(rng.uniform(0.05, 16.0, (1, 1, 1, HV))).astype(np.float32)
    dt_bias = rng.uniform(-4.0, 1.0, (1, 1, 1, HV)).astype(np.float32)
    reset = np.zeros((B, 1, T, 1), np.float32)
    reset[:, :, [17, 40]] = RESET
    w = rng.standard_normal((B, 1, T, HV)).astype(np.float32)

    ta, tl, tb = (torch.tensor(x, requires_grad=True) for x in (a, a_log, dt_bias))
    g_ref = -torch.exp(tl) * torch.nn.functional.softplus(ta + tb)
    if with_reset:
        g_ref = g_ref + torch.from_numpy(reset)
    (g_ref * torch.from_numpy(w)).mean().backward()

    xa, xl, xb = _leaf(a), _leaf(a_log), _leaf(dt_bias)
    r = ttml.autograd.Tensor.from_numpy(reset, ttnn.Layout.TILE, FP32).get_value() if with_reset else None
    g = deltanet_decay(xa, xl, xb, r)
    g_np = g.to_numpy(FP32)
    _backward(g, w)

    assert relative_l2(g_np, g_ref.detach().numpy()) < FW_TOL
    for x, ref in ((xa, ta), (xl, tl), (xb, tb)):  # the reset is a constant: gradients are unchanged by it
        assert relative_l2(x.get_grad_tensor().to_numpy(FP32), ref.grad.numpy()) < BW_TOL


def test_sigmoid_fp32_matches_torch():
    rng = np.random.default_rng(1)
    x = (4 * rng.standard_normal((B, 1, T, HV))).astype(np.float32)
    w = rng.standard_normal(x.shape).astype(np.float32)
    tx = torch.tensor(x, requires_grad=True)
    y_ref = torch.sigmoid(tx)
    (y_ref * torch.from_numpy(w)).mean().backward()

    xx = _leaf(x)
    y = sigmoid_fp32(xx)
    assert y.get_value(ttml.autograd.PreferredPrecision.NATIVE).dtype == ttnn.float32  # an fp32 beta
    y_np = y.to_numpy(FP32)
    _backward(y, w)
    assert relative_l2(y_np, y_ref.detach().numpy()) < FW_TOL
    assert relative_l2(xx.get_grad_tensor().to_numpy(FP32), tx.grad.numpy()) < BW_TOL


def test_l2norm_heads_matches_hf_l2norm():
    """The DeltaNet's per-head q/k L2 norm (an RMSNorm with gamma 1/sqrt(K), eps/K) equals HF/FLA's
    x * rsqrt(sum(x^2) + eps), values and gradients."""
    heads, k = 4, 128
    rng = np.random.default_rng(2)
    x = rng.standard_normal((B, 1, T, heads * k)).astype(np.float32)
    x[:, :, 5, :k] *= 1e-4  # a near-zero head: eps matters
    w = rng.standard_normal(x.shape).astype(np.float32)

    tx = torch.tensor(x, requires_grad=True)
    th = tx.reshape(B, T, heads, k)
    y_ref = (th * torch.rsqrt((th * th).sum(-1, keepdim=True) + 1e-6)).reshape(x.shape)
    (y_ref * torch.from_numpy(w)).mean().backward()

    layer = SimpleNamespace(head_k_dim=k, _l2_gamma=None)
    xx = _leaf(x)
    y = Qwen3_5GatedDeltaNet._l2norm_heads(layer, xx, heads)
    y_np = y.to_numpy(FP32)
    _backward(y, w)
    assert relative_l2(y_np, y_ref.detach().numpy()) < 1e-2
    assert relative_l2(xx.get_grad_tensor().to_numpy(FP32), tx.grad.numpy()) < 2e-2
