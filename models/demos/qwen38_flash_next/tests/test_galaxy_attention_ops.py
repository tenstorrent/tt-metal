# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The fused ops of AttentionOpts on device, against the ops they replace and an fp32 reference (one chip: the ops run
per device):

- norm_weight_in_rms_norm: ttnn.rms_norm with the q/k norm weight (1 + w, built in fp32 and rounded to bf16 once,
  the same values as the separate multiply's weight) vs rms_norm followed by that multiply. Both must match
  HF's x / rms(x) * (1 + w) in fp32; the fused op skips the bf16 rounding of the intermediate, so it may only be closer.
- sigmoid_in_gate_multiply: multiply with sigmoid as the b-input activation vs sigmoid followed by multiply.
At head dim 256, prefill [1, heads, N, 256] and decode [1, 1, heads, 256] shapes, q (6 heads) and k (1 head).
"""

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.tp_common import replicate
from models.demos.qwen38_flash_next.tests.galaxy import pcc
from models.demos.qwen38_flash_next.tt.attention import _norm_gamma

HEAD_DIM = 256
EPS = 1e-6
OP_PCC = 0.9999
SHAPES = {"prefill_q": (1, 6, 128, HEAD_DIM), "prefill_k": (1, 1, 128, HEAD_DIM), "decode_q": (1, 1, 32, HEAD_DIM)}


def _to(mesh_device, x):
    return ttnn.from_torch(x, device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def _host(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()


def _report(what, got, ref):
    p = pcc(got, ref)
    err = (got - ref).abs().max().item()
    print(f"{what}: PCC {p:.7f}, max abs error {err:.5f}")
    return p, err


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
@pytest.mark.parametrize("shape", list(SHAPES.values()), ids=list(SHAPES))
def test_norm_weight_in_rms_norm_matches_separate_multiply(mesh_device, shape):
    g = torch.Generator().manual_seed(1)
    x = (torch.randn(*shape, generator=g) * 3).to(torch.bfloat16)
    w = (torch.randn(HEAD_DIM, generator=g) * 0.2).to(torch.bfloat16)  # zero-centred HF q/k norm weight
    ref = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS) * (1.0 + w.float())

    x_tt = _to(mesh_device, x)
    gamma = _norm_gamma(mesh_device, w)  # fused path's weight
    weight = replicate(w.to(torch.float32) + 1.0, mesh_device, None)  # separate multiply's weight (as tp.py)
    fused = _host(ttnn.rms_norm(x_tt, epsilon=EPS, weight=gamma))
    normed = ttnn.rms_norm(x_tt, epsilon=EPS)
    separate = _host(ttnn.multiply(normed, weight))

    p_fused, err_fused = _report("fused rms_norm(weight) vs fp32", fused, ref)
    p_sep, err_sep = _report("rms_norm + multiply vs fp32", separate, ref)
    _report("fused vs rms_norm + multiply", fused, separate)
    assert p_fused >= OP_PCC and p_sep >= OP_PCC
    assert err_fused <= err_sep * 1.5 + 1e-3, "the fused weight is less accurate than the separate multiply"


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
@pytest.mark.parametrize("shape", list(SHAPES.values()), ids=list(SHAPES))
def test_sigmoid_in_gate_multiply_matches_separate_sigmoid(mesh_device, shape):
    g = torch.Generator().manual_seed(2)
    attn = torch.randn(*shape, generator=g).to(torch.bfloat16)
    gate = (torch.randn(*shape, generator=g) * 4).to(torch.bfloat16)
    ref = attn.float() * torch.sigmoid(gate.float())

    a_tt, g_tt = _to(mesh_device, attn), _to(mesh_device, gate)
    fused = _host(ttnn.multiply(a_tt, g_tt, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID]))
    separate = _host(ttnn.multiply(a_tt, ttnn.sigmoid(g_tt)))

    p_fused, _ = _report("multiply(sigmoid activation) vs fp32", fused, ref)
    p_sep, _ = _report("sigmoid + multiply vs fp32", separate, ref)
    _report("fused vs sigmoid + multiply", fused, separate)
    assert p_fused >= OP_PCC and p_sep >= OP_PCC
