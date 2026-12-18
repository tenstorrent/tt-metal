# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Stage 2b unit tests for Mol-1 TriangleMultiplication, TriangleAttention, and AttentionPairBias.

Validates TTNN BF16 and FP32 implementations against upstream ``molence/Mol-1`` PyTorch CPU
references across non-32/128-aligned sequence lengths (N=245, N=644, N=69/133) and explicit
padded-token garbage-injection stress tests.
"""

from __future__ import annotations

import math
import sys
import types

import pytest
import torch
import torch.nn as nn

import ttnn

from models.experimental.mol1.ops.attention import AttentionPairBiasOp
from models.experimental.mol1.ops.triangle import TriangleAttentionOp, TriangleMultiplicationOp
from models.experimental.mol1.tests.utils import check_accuracy, ensure_mol1_src_on_path

# Reuse a single device across all tests in this module to keep runtime fast.
pytestmark = pytest.mark.use_module_device


def _import_upstream_modules():
    """Import actual upstream Mol-1 PyTorch reference classes from mol1-src."""
    ensure_mol1_src_on_path()
    # Upstream mol/model/utils.py imports optree only for tree_map/tree_flatten in chunk_layer.
    # Provide a pure-PyTorch fallback if optree is not installed in the tt-metal container.
    if "optree" not in sys.modules:
        try:
            import optree  # noqa: F401
        except ModuleNotFoundError:
            import torch.utils._pytree as _pytree

            shim = types.ModuleType("optree")
            shim.tree_map = _pytree.tree_map
            shim.tree_flatten = _pytree.tree_flatten
            sys.modules["optree"] = shim

    from mol.model.modules.transformer import AttentionPairBias
    from mol.model.triangular.triangular import (
        TriangleAttention,
        TriangleMultiplicationIncoming,
        TriangleMultiplicationOutgoing,
    )

    return (
        TriangleMultiplicationOutgoing,
        TriangleMultiplicationIncoming,
        TriangleAttention,
        AttentionPairBias,
    )


def _randomize_module_params(module: nn.Module, seed: int) -> None:
    """Replace zero-initialized weights/biases in upstream Mol-1 modules with well-conditioned random values.

    Upstream OpenfoldLinear/Linear initializes gating/final projections and LayerNorm biases to zero.
    Randomizing all parameters (including non-zero LayerNorm biases and Q biases) ensures every
    projection, gate, bias, and padding mask is genuinely exercised.
    """
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, param in module.named_parameters():
            if param.ndim >= 2:
                fan_in = param.shape[-1]
                std = min(0.1, 1.0 / math.sqrt(max(1, fan_in)))
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float32) * std)
            elif "norm" in name and name.endswith("weight"):
                param.copy_(1.0 + 0.1 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
            else:
                # LayerNorm bias or Linear bias (non-zero so padding leakage is strictly tested).
                param.copy_(0.15 * torch.randn(param.shape, generator=gen, dtype=torch.float32))
    module.eval()


def _to_ttnn(t: torch.Tensor, device, dtype: ttnn.DataType) -> ttnn.Tensor:
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    return ttnn.from_torch(
        t.to(dtype=torch_dtype).contiguous(),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )


def _pad_square_with_garbage(z_valid: torch.Tensor, n_pad: int, garbage: float = 100.0) -> torch.Tensor:
    """Pad ``[N_valid, N_valid, C]`` to ``[n_pad, n_pad, C]`` with large finite garbage in padded entries."""
    n_valid, _, c = z_valid.shape
    z_padded = torch.full((n_pad, n_pad, c), garbage, dtype=z_valid.dtype)
    z_padded[:n_valid, :n_valid, :] = z_valid
    return z_padded


def _pad_seq_with_garbage(x_valid: torch.Tensor, n_pad: int, garbage: float = 100.0) -> torch.Tensor:
    """Pad ``[..., N_valid, C]`` to ``[..., n_pad, C]`` with large finite garbage in padded rows."""
    n_valid = x_valid.shape[-2]
    padded_shape = list(x_valid.shape)
    padded_shape[-2] = n_pad
    x_padded = torch.full(padded_shape, garbage, dtype=x_valid.dtype)
    x_padded[..., :n_valid, :] = x_valid
    return x_padded


# ---------------------------------------------------------------------------
# 1. TriangleMultiplication (Outgoing & Incoming) — BF16 & FP32 + Padded Mask
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
@pytest.mark.parametrize(
    "n_tokens,c_z",
    [
        (245, 320),
        (245, 448),
        (644, 320),
    ],
    ids=["N245_C320", "N245_C448", "N644_C320"],
)
def test_trimul_bf16(device, outgoing: bool, n_tokens: int, c_z: int):
    TriMulOut, TriMulIn, _, _ = _import_upstream_modules()
    cls = TriMulOut if outgoing else TriMulIn
    seed = 100 + (0 if outgoing else 10) + n_tokens + c_z

    torch_mod = cls(c_z=c_z, c_hidden=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref = torch_mod(z_torch, triangle_multiplicative="torch")

    tt_op = TriangleMultiplicationOp.from_torch_module(torch_mod, device, dtype=ttnn.bfloat16)
    z_tt = _to_ttnn(z_torch, device, ttnn.bfloat16)
    out_tt = tt_op(z_tt)
    actual = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    tag = "TriMulOut" if outgoing else "TriMulIn"
    check_accuracy(ref, actual, dtype=ttnn.bfloat16, name=f"{tag}_bf16_N{n_tokens}_C{c_z}")


@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
def test_trimul_bf16_padded_garbage_mask(device, outgoing: bool):
    """Inject garbage=100.0 into padded positions [245:256] and verify valid [:245, :245] matches unpadded CPU ref."""
    TriMulOut, TriMulIn, _, _ = _import_upstream_modules()
    cls = TriMulOut if outgoing else TriMulIn
    n_valid, n_pad, c_z = 245, 256, 320
    seed = 200 + (0 if outgoing else 10)

    torch_mod = cls(c_z=c_z, c_hidden=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    z_valid = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5
    z_padded = _pad_square_with_garbage(z_valid, n_pad, garbage=100.0)

    with torch.no_grad():
        ref_valid = torch_mod(z_valid, triangle_multiplicative="torch")

    tt_op = TriangleMultiplicationOp.from_torch_module(torch_mod, device, dtype=ttnn.bfloat16)
    z_tt = _to_ttnn(z_padded, device, ttnn.bfloat16)
    out_tt = tt_op(z_tt, n_valid=n_valid, zero_padded_output=True)
    actual_full = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    assert not torch.isnan(actual_full).any() and not torch.isinf(actual_full).any()
    assert actual_full[n_valid:, :, :].abs().max().item() == 0.0
    assert actual_full[:, n_valid:, :].abs().max().item() == 0.0

    tag = "TriMulOut" if outgoing else "TriMulIn"
    check_accuracy(
        ref_valid,
        actual_full[:n_valid, :n_valid, :],
        dtype=ttnn.bfloat16,
        name=f"{tag}_bf16_padded_N{n_valid}_to_{n_pad}_C{c_z}",
    )


@pytest.mark.parametrize("outgoing", [True, False], ids=["out", "in"])
def test_trimul_fp32_confidence_head(device, outgoing: bool):
    """ConfidenceHead FP32 TriMul (c_z=448, non-32-aligned N=133)."""
    TriMulOut, TriMulIn, _, _ = _import_upstream_modules()
    cls = TriMulOut if outgoing else TriMulIn
    n_tokens, c_z = 133, 448
    seed = 300 + (0 if outgoing else 10)

    torch_mod = cls(c_z=c_z, c_hidden=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    z_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref = torch_mod(z_torch, triangle_multiplicative="torch")

    tt_op = TriangleMultiplicationOp.from_torch_module(torch_mod, device, dtype=ttnn.float32)
    z_tt = _to_ttnn(z_torch, device, ttnn.float32)
    out_tt = tt_op(z_tt)
    actual = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    tag = "TriMulOut" if outgoing else "TriMulIn"
    check_accuracy(ref, actual, dtype=ttnn.float32, name=f"{tag}_fp32_N{n_tokens}_C{c_z}")


# ---------------------------------------------------------------------------
# 2. TriangleAttention (Starting & Ending) — BF16 SDPA + FP32 Row-Chunked
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
@pytest.mark.parametrize(
    "n_tokens,c_z,no_heads,c_hidden",
    [
        (245, 320, 10, 32),
        (245, 448, 14, 32),
        (644, 320, 10, 32),
    ],
    ids=["N245_C320_H10", "N245_C448_H14", "N644_C320_H10"],
)
def test_triatt_bf16(device, starting: bool, n_tokens: int, c_z: int, no_heads: int, c_hidden: int):
    _, _, TriAtt, _ = _import_upstream_modules()
    seed = 400 + (0 if starting else 20) + n_tokens + c_z

    torch_mod = TriAtt(c_in=c_z, c_hidden=c_hidden, no_heads=no_heads, starting=starting)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    x_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref = torch_mod(x_torch, triangle_attention="torch")

    tt_op = TriangleAttentionOp.from_torch_module(torch_mod, device, dtype=ttnn.bfloat16)
    x_tt = _to_ttnn(x_torch, device, ttnn.bfloat16)
    out_tt = tt_op(x_tt)
    actual = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(x_tt)
    ttnn.deallocate(out_tt)

    tag = "TriAttStart" if starting else "TriAttEnd"
    check_accuracy(ref, actual, dtype=ttnn.bfloat16, name=f"{tag}_bf16_N{n_tokens}_C{c_z}_H{no_heads}")


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
def test_triatt_bf16_padded_neginf_mask(device, starting: bool):
    """Inject garbage=100.0 into padded positions [245:256] and verify -inf key masking."""
    _, _, TriAtt, _ = _import_upstream_modules()
    n_valid, n_pad, c_z, no_heads, c_hidden = 245, 256, 320, 10, 32
    seed = 500 + (0 if starting else 20)

    torch_mod = TriAtt(c_in=c_z, c_hidden=c_hidden, no_heads=no_heads, starting=starting)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    x_valid = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5
    x_padded = _pad_square_with_garbage(x_valid, n_pad, garbage=100.0)

    with torch.no_grad():
        ref_valid = torch_mod(x_valid, triangle_attention="torch")

    tt_op = TriangleAttentionOp.from_torch_module(torch_mod, device, dtype=ttnn.bfloat16)
    x_tt = _to_ttnn(x_padded, device, ttnn.bfloat16)
    out_tt = tt_op(x_tt, n_valid=n_valid)
    actual_full = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(x_tt)
    ttnn.deallocate(out_tt)

    assert not torch.isnan(actual_full).any() and not torch.isinf(actual_full).any()
    tag = "TriAttStart" if starting else "TriAttEnd"
    check_accuracy(
        ref_valid,
        actual_full[:n_valid, :n_valid, :],
        dtype=ttnn.bfloat16,
        name=f"{tag}_bf16_padded_N{n_valid}_to_{n_pad}_C{c_z}",
    )


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
def test_triatt_fp32_confidence_head(device, starting: bool):
    """Row-chunked FP32 TriAtt (ConfidenceHead: H=14, D=32, c_z=448, N=245)."""
    _, _, TriAtt, _ = _import_upstream_modules()
    n_tokens, c_z, no_heads, c_hidden = 245, 448, 14, 32
    seed = 600 + (0 if starting else 20)

    torch_mod = TriAtt(c_in=c_z, c_hidden=c_hidden, no_heads=no_heads, starting=starting)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    x_torch = torch.randn((n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref = torch_mod(x_torch, triangle_attention="torch")

    tt_op = TriangleAttentionOp.from_torch_module(torch_mod, device, dtype=ttnn.float32)
    x_tt = _to_ttnn(x_torch, device, ttnn.float32)
    out_tt = tt_op(x_tt, chunk_size=32)
    actual = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(x_tt)
    ttnn.deallocate(out_tt)

    tag = "TriAttStart" if starting else "TriAttEnd"
    check_accuracy(ref, actual, dtype=ttnn.float32, name=f"{tag}_fp32_N{n_tokens}_C{c_z}_H{no_heads}")


@pytest.mark.parametrize("starting", [True, False], ids=["start", "end"])
def test_triatt_fp32_padded_neginf_mask(device, starting: bool):
    """Row-chunked FP32 TriAtt with N_valid=69 padded to N_pad=128 + garbage=100.0."""
    _, _, TriAtt, _ = _import_upstream_modules()
    n_valid, n_pad, c_z, no_heads, c_hidden = 69, 128, 448, 14, 32
    seed = 650 + (0 if starting else 20)

    torch_mod = TriAtt(c_in=c_z, c_hidden=c_hidden, no_heads=no_heads, starting=starting)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    x_valid = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5
    x_padded = _pad_square_with_garbage(x_valid, n_pad, garbage=100.0)

    with torch.no_grad():
        ref_valid = torch_mod(x_valid, triangle_attention="torch")

    tt_op = TriangleAttentionOp.from_torch_module(torch_mod, device, dtype=ttnn.float32)
    x_tt = _to_ttnn(x_padded, device, ttnn.float32)
    out_tt = tt_op(x_tt, n_valid=n_valid, chunk_size=32)
    actual_full = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(x_tt)
    ttnn.deallocate(out_tt)

    assert not torch.isnan(actual_full).any() and not torch.isinf(actual_full).any()
    tag = "TriAttStart" if starting else "TriAttEnd"
    check_accuracy(
        ref_valid,
        actual_full[:n_valid, :n_valid, :],
        dtype=ttnn.float32,
        name=f"{tag}_fp32_padded_N{n_valid}_to_{n_pad}_C{c_z}",
    )


# ---------------------------------------------------------------------------
# 3. AttentionPairBias — BF16 (24->32 static weight-pad SDPA) & FP32
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_tokens,c_z",
    [
        (245, 320),
        (245, 448),
        (644, 320),
    ],
    ids=["N245_C320", "N245_C448", "N644_C320"],
)
def test_apb_bf16_trunk(device, n_tokens: int, c_z: int):
    """Trunk BF16 AttentionPairBias (has_s=False, c_a=384, H=16, D=24->32 static weight-pad)."""
    _, _, _, APB = _import_upstream_modules()
    c_a, n_heads = 384, 16
    seed = 700 + n_tokens + c_z

    torch_mod = APB(has_s=False, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_a, c_z=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    a_torch = torch.randn((1, n_tokens, c_a), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((1, n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref = torch_mod(a=a_torch, s=None, z=z_torch)

    tt_op = AttentionPairBiasOp.from_torch_module(torch_mod, device, dtype=ttnn.bfloat16)
    a_tt = _to_ttnn(a_torch, device, ttnn.bfloat16)
    z_tt = _to_ttnn(z_torch, device, ttnn.bfloat16)
    out_tt = tt_op(a_tt, z=z_tt)
    actual = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(a_tt)
    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    check_accuracy(ref, actual, dtype=ttnn.bfloat16, name=f"APB_bf16_N{n_tokens}_Ca{c_a}_Cz{c_z}_H{n_heads}")


def test_apb_bf16_padded_neginf_mask(device):
    """BF16 AttentionPairBias with N_valid=245 padded to N_pad=256 + garbage=100.0."""
    _, _, _, APB = _import_upstream_modules()
    n_valid, n_pad, c_a, c_z, n_heads = 245, 256, 384, 320, 16
    seed = 750

    torch_mod = APB(has_s=False, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_a, c_z=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    a_valid = torch.randn((1, n_valid, c_a), generator=gen, dtype=torch.float32) * 0.5
    z_valid = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5

    a_padded = _pad_seq_with_garbage(a_valid, n_pad, garbage=100.0)
    z_padded = _pad_square_with_garbage(z_valid, n_pad, garbage=100.0).unsqueeze(0)

    with torch.no_grad():
        ref_valid = torch_mod(a=a_valid, s=None, z=z_valid.unsqueeze(0))

    tt_op = AttentionPairBiasOp.from_torch_module(torch_mod, device, dtype=ttnn.bfloat16)
    a_tt = _to_ttnn(a_padded, device, ttnn.bfloat16)
    z_tt = _to_ttnn(z_padded, device, ttnn.bfloat16)
    out_tt = tt_op(a_tt, z=z_tt, n_valid=n_valid)
    actual_full = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(a_tt)
    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    assert not torch.isnan(actual_full).any() and not torch.isinf(actual_full).any()
    check_accuracy(
        ref_valid,
        actual_full[:, :n_valid, :],
        dtype=ttnn.bfloat16,
        name=f"APB_bf16_padded_N{n_valid}_to_{n_pad}_Ca{c_a}_Cz{c_z}",
    )


@pytest.mark.parametrize("n_tokens", [245, 644], ids=["N245", "N644"])
def test_apb_fp32_diffusion_precomputed_pair_bias(device, n_tokens: int):
    """DiffusionTransformer FP32 AttentionPairBias (has_s=True, c_a=768, c_s=384, H=16, D=48, cached pair_bias)."""
    _, _, _, APB = _import_upstream_modules()
    c_a, c_s, c_z, n_heads = 768, 384, 320, 16
    seed = 800 + n_tokens

    torch_mod = APB(has_s=True, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_s, c_z=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    a_torch = torch.randn((1, n_tokens, c_a), generator=gen, dtype=torch.float32) * 0.5
    s_torch = torch.randn((1, n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((1, n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        pb_ref = torch_mod.project_pair_bias(z_torch)
        ref = torch_mod(a=a_torch, s=s_torch, z=z_torch, pair_bias=pb_ref)

    tt_op = AttentionPairBiasOp.from_torch_module(torch_mod, device, dtype=ttnn.float32)
    a_tt = _to_ttnn(a_torch, device, ttnn.float32)
    s_tt = _to_ttnn(s_torch, device, ttnn.float32)
    z_tt = _to_ttnn(z_torch, device, ttnn.float32)

    # Precompute pair_bias on device (as DiffusionTransformer does once per recycle) and reuse it.
    pb_tt = tt_op.project_pair_bias(z_tt)
    ttnn.deallocate(z_tt)
    out_tt = tt_op(a_tt, s=s_tt, pair_bias=pb_tt)
    actual = ttnn.to_torch(out_tt).float()

    # Verify precomputed pair_bias remained allocated and reusable on a second call.
    out_tt_2 = tt_op(a_tt, s=s_tt, pair_bias=pb_tt)
    actual_2 = ttnn.to_torch(out_tt_2).float()

    ttnn.deallocate(a_tt)
    ttnn.deallocate(s_tt)
    ttnn.deallocate(pb_tt)
    ttnn.deallocate(out_tt)
    ttnn.deallocate(out_tt_2)

    check_accuracy(ref, actual, dtype=ttnn.float32, name=f"APB_fp32_diff_N{n_tokens}_Ca{c_a}_Cs{c_s}_H{n_heads}")
    assert torch.allclose(actual, actual_2, atol=0.0, rtol=0.0), "Cached pair_bias was mutated across calls"


def test_apb_fp32_confidence_head(device):
    """ConfidenceHead FP32 AttentionPairBias (has_s=False, c_a=384, H=16, D=24, c_z=448, N=245)."""
    _, _, _, APB = _import_upstream_modules()
    n_tokens, c_a, c_z, n_heads = 245, 384, 448, 16
    seed = 850

    torch_mod = APB(has_s=False, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_a, c_z=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    a_torch = torch.randn((1, n_tokens, c_a), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((1, n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        ref = torch_mod(a=a_torch, s=None, z=z_torch)

    tt_op = AttentionPairBiasOp.from_torch_module(torch_mod, device, dtype=ttnn.float32)
    a_tt = _to_ttnn(a_torch, device, ttnn.float32)
    z_tt = _to_ttnn(z_torch, device, ttnn.float32)
    out_tt = tt_op(a_tt, z=z_tt)
    actual = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(a_tt)
    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    check_accuracy(ref, actual, dtype=ttnn.float32, name=f"APB_fp32_conf_N{n_tokens}_Ca{c_a}_Cz{c_z}_H{n_heads}")


@pytest.mark.parametrize("has_s", [False, True], ids=["conf_has_s_False", "diff_has_s_True"])
def test_apb_fp32_padded_neginf_mask(device, has_s: bool):
    """FP32 AttentionPairBias with N_valid=245 padded to N_pad=256 + garbage=100.0."""
    _, _, _, APB = _import_upstream_modules()
    n_valid, n_pad, n_heads = 245, 256, 16
    c_a = 768 if has_s else 384
    c_s = 384
    c_z = 320 if has_s else 448
    seed = 900 + (10 if has_s else 0)

    torch_mod = APB(has_s=has_s, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_s, c_z=c_z)
    _randomize_module_params(torch_mod, seed=seed)

    gen = torch.Generator().manual_seed(seed + 1)
    a_valid = torch.randn((1, n_valid, c_a), generator=gen, dtype=torch.float32) * 0.5
    s_valid = torch.randn((1, n_valid, c_s), generator=gen, dtype=torch.float32) * 0.5 if has_s else None
    z_valid = torch.randn((n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5

    a_padded = _pad_seq_with_garbage(a_valid, n_pad, garbage=100.0)
    s_padded = _pad_seq_with_garbage(s_valid, n_pad, garbage=100.0) if has_s else None
    z_padded = _pad_square_with_garbage(z_valid, n_pad, garbage=100.0).unsqueeze(0)

    with torch.no_grad():
        ref_valid = torch_mod(a=a_valid, s=s_valid, z=z_valid.unsqueeze(0))

    tt_op = AttentionPairBiasOp.from_torch_module(torch_mod, device, dtype=ttnn.float32)
    a_tt = _to_ttnn(a_padded, device, ttnn.float32)
    s_tt = _to_ttnn(s_padded, device, ttnn.float32) if has_s else None
    z_tt = _to_ttnn(z_padded, device, ttnn.float32)

    out_tt = tt_op(a_tt, s=s_tt, z=z_tt, n_valid=n_valid)
    actual_full = ttnn.to_torch(out_tt).float()

    ttnn.deallocate(a_tt)
    if s_tt is not None:
        ttnn.deallocate(s_tt)
    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)

    assert not torch.isnan(actual_full).any() and not torch.isinf(actual_full).any()
    check_accuracy(
        ref_valid,
        actual_full[:, :n_valid, :],
        dtype=ttnn.float32,
        name=f"APB_fp32_padded_has_s_{has_s}_N{n_valid}_to_{n_pad}_Ca{c_a}",
    )
