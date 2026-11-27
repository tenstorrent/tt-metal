# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g1_minimal_matmul (immutable spec; see op_design.md).

    out = act(A @ B + bias)

Every numerical case stays inside Phase 0 SUPPORTED: bf16 A; bf16 / bfp8 / bfp4 B; TILE; fp32 DEST; no bias;
activation none or swiglu; tile-aligned or M-non-aligned; A as one tensor or [prefix, suffix]; leading dims
single or folded. The reference multiplies the operands as the device stores them (bfp8 / bfp4 quantization
applied on host), so the gate measures the op. Limits are the golden suite's own (helpers.TOLERANCES at HiFi4,
helpers.LOW_FIDELITY_TOLERANCES at HiFi2 / LoFi), keyed by (output dtype, fp32_dest_acc_en).

Shapes are picked to land in each built regime on any grid >= 8x8 (op_design.md, Work Distribution):
R1a 2-D line multicast, R1b / R1b-bank (one tile row, wide N), R1e (tall, narrow), multi-K-block walks,
one-K-block walks, folded leading dims with per-slice M padding, and a concat seam inside a K-block.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_minimal_matmul.helpers import LOW_FIDELITY_TOLERANCES, TOLERANCES
from eval.metrics import check_output
from ttnn.operations.g1_minimal_matmul import default_compute_kernel_config, g1_minimal_matmul

TILE = 32


# ---------------------------------------------------------------------------
# Reference and operand helpers
# ---------------------------------------------------------------------------


def pad32(x):
    return -(-int(x) // TILE) * TILE


def quantize(t, dtype):
    """The values a `dtype` TILE tensor stores for `t` (host-side round trip)."""
    if dtype in (ttnn.bfloat8_b, ttnn.bfloat4_b):
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()
    if dtype == ttnn.bfloat16:
        return t.to(torch.bfloat16).float()
    return t.float()


def swiglu_pairs(y):
    """silu(gate) * up over (gate, up) tile pairs: gate = y[..., 64j:64j+32], up = y[..., 64j+32:64j+64]."""
    *lead, n = y.shape
    t = y.reshape(*lead, n // (2 * TILE), 2, TILE)
    return (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)


def reference(a_q, b_q, *, swiglu=False):
    """fp32 torch reference: A's leading dims kept, B's leading 1s dropped."""
    k, n = b_q.shape[-2], b_q.shape[-1]
    y = torch.matmul(a_q.float(), b_q.float().reshape(k, n))
    return swiglu_pairs(y) if swiglu else y


def to_device(t, device, dtype, memory_config=None, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        t, dtype=dtype, layout=layout, device=device, memory_config=memory_config or ttnn.DRAM_MEMORY_CONFIG
    )


def compute_config(fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
    )


def tolerance(out_dtype, fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True):
    table = TOLERANCES if fidelity == ttnn.MathFidelity.HiFi4 else LOW_FIDELITY_TOLERANCES
    return table[(out_dtype, fp32_dest_acc_en)]


def make_operands(a_shape, b_shape, weight_dtype, seed=42):
    torch.manual_seed(seed)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(b_shape[-2])
    return A, B, quantize(A, ttnn.bfloat16), quantize(B, weight_dtype)


def concat_weight(w, k_prefix, k_suffix):
    """B for A = [prefix, suffix]: each segment's rows zero-padded to whole tiles (tt_dit layout)."""
    wp, ws = w[..., :k_prefix, :], w[..., k_prefix:, :]
    zp = torch.zeros(*wp.shape[:-2], pad32(k_prefix) - k_prefix, w.shape[-1])
    zs = torch.zeros(*ws.shape[:-2], pad32(k_suffix) - k_suffix, w.shape[-1])
    return torch.cat([wp, zp, ws, zs], dim=-2)


# ---------------------------------------------------------------------------
# Plain matmul
# ---------------------------------------------------------------------------

SHAPES = [
    ((32, 32), (32, 32)),  # single tile, rank 2
    ((1, 512, 2048), (2048, 1024)),  # 2-D grid, multi-K-block walk (R1a)
    ((1, 200, 512), (512, 384)),  # non-square, M non-aligned
    ((2, 3, 64, 256), (256, 512)),  # leading dims folded into M
    ((3, 100, 256), (1, 1, 256, 192)),  # folded, each slice's M padded on its own; B with leading 1s
    ((1, 32, 4096), (4096, 2048)),  # one tile row, wide N (R1b / R1b-bank)
    ((1, 4096, 128), (128, 64)),  # tall and narrow (R1e)
    ((1, 64, 8192), (8192, 256)),  # deep K
]
SHAPE_IDS = [f"A{'x'.join(map(str, a))}_B{'x'.join(map(str, b))}" for a, b in SHAPES]


@pytest.mark.parametrize("a_shape,b_shape", SHAPES, ids=SHAPE_IDS)
def test_matmul_bf16(device, a_shape, b_shape):
    A, B, A_q, B_q = make_operands(a_shape, b_shape, ttnn.bfloat16)
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16), to_device(B, device, ttnn.bfloat16), compute_kernel_config=compute_config()
    )
    expected = reference(A_q, B_q)
    check_output(
        out,
        expected,
        shape=list(a_shape[:-1]) + [b_shape[-1]],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16),
    )


@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat8_b, ttnn.bfloat4_b], ids=["bfp8", "bfp4"])
@pytest.mark.parametrize(
    "a_shape,b_shape", [SHAPES[1], SHAPES[2], SHAPES[5], SHAPES[6]], ids=[SHAPE_IDS[i] for i in (1, 2, 5, 6)]
)
def test_matmul_block_float_weight(device, a_shape, b_shape, weight_dtype):
    A, B, A_q, B_q = make_operands(a_shape, b_shape, weight_dtype)
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16), to_device(B, device, weight_dtype), compute_kernel_config=compute_config()
    )
    check_output(
        out,
        reference(A_q, B_q),
        shape=list(a_shape[:-1]) + [b_shape[-1]],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16),
    )


def test_matmul_lofi_bfp4_model_config(device):
    """The Qwen3.8 prefill call pattern: bfp4 B, LoFi, fp32 DEST, memory_config=DRAM, dtype=bf16, a config hint."""
    a_shape, b_shape = (1, 512, 1536), (1536, 1024)
    A, B, A_q, B_q = make_operands(a_shape, b_shape, ttnn.bfloat4_b)
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16),
        to_device(B, device, ttnn.bfloat4_b),
        compute_kernel_config=compute_config(ttnn.MathFidelity.LoFi),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        dtype=ttnn.bfloat16,
        config=ttnn.MinimalMatmulConfig(
            M_block_size=8,
            K_block_size=8,
            N_block_size=8,
            subblock_h=2,
            subblock_w=2,
            compute_with_storage_grid_size=ttnn.CoreCoord(8, 8),
        ),
    )
    check_output(
        out,
        reference(A_q, B_q),
        shape=[1, 512, 1024],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16, ttnn.MathFidelity.LoFi),
    )


# ---------------------------------------------------------------------------
# SwiGLU over (gate, up) tile pairs
# ---------------------------------------------------------------------------

SWIGLU_SHAPES = [
    ((1, 256, 512), (512, 1024)),
    ((1, 32, 1024), (1024, 2048)),  # one tile row: R1b / R1b-bank partner exchange
    ((2, 64, 256), (256, 512)),  # folded leading dims
    ((1, 200, 256), (256, 512)),  # M non-aligned
]


@pytest.mark.parametrize("weight_dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bf16", "bfp8"])
@pytest.mark.parametrize(
    "a_shape,b_shape",
    SWIGLU_SHAPES,
    ids=[f"A{'x'.join(map(str, a))}_B{'x'.join(map(str, b))}" for a, b in SWIGLU_SHAPES],
)
def test_swiglu(device, a_shape, b_shape, weight_dtype):
    A, B, A_q, B_q = make_operands(a_shape, b_shape, weight_dtype)
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16),
        to_device(B, device, weight_dtype),
        fuse_swiglu=True,
        compute_kernel_config=compute_config(),
    )
    check_output(
        out,
        reference(A_q, B_q, swiglu=True),
        shape=list(a_shape[:-1]) + [b_shape[-1] // 2],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16),
    )


# ---------------------------------------------------------------------------
# A = [prefix, suffix], read in place along K
# ---------------------------------------------------------------------------

CONCAT_CASES = [
    ((1, 256, 256), (1, 256, 512), 512, False),
    ((2, 64, 128), (2, 64, 96), 256, False),  # folded leading dims
    ((1, 100, 64), (1, 100, 160), 256, False),  # M non-aligned
    ((1, 1, 64, 1024), (1, 1, 64, 2048), 384, False),  # seam inside a multi-K-block walk
    ((1, 128, 256), (1, 128, 256), 512, True),  # with SwiGLU
]


@pytest.mark.parametrize(
    "prefix_shape,suffix_shape,n,swiglu",
    CONCAT_CASES,
    ids=[f"P{'x'.join(map(str, p))}_S{s[-1]}_N{n}{'_swiglu' if w else ''}" for p, s, n, w in CONCAT_CASES],
)
def test_concat_k(device, prefix_shape, suffix_shape, n, swiglu):
    torch.manual_seed(42)
    kp, ks = prefix_shape[-1], suffix_shape[-1]
    P, S = torch.randn(prefix_shape), torch.randn(suffix_shape)
    W = torch.randn(kp + ks, n) / math.sqrt(kp + ks)
    B = concat_weight(W, kp, ks)
    A_q = torch.cat([quantize(P, ttnn.bfloat16), quantize(S, ttnn.bfloat16)], dim=-1)
    expected = reference(A_q, quantize(W, ttnn.bfloat16), swiglu=swiglu)
    out = g1_minimal_matmul(
        [to_device(P, device, ttnn.bfloat16), to_device(S, device, ttnn.bfloat16)],
        to_device(B, device, ttnn.bfloat16),
        fuse_swiglu=swiglu,
        compute_kernel_config=compute_config(),
    )
    check_output(
        out,
        expected,
        shape=list(prefix_shape[:-1]) + [n // 2 if swiglu else n],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16),
    )


# ---------------------------------------------------------------------------
# Stock-API behaviour: defaults, placement, dtype override, the config hint
# ---------------------------------------------------------------------------


def test_default_compute_kernel_config_factory():
    cfg = default_compute_kernel_config()
    assert cfg.math_fidelity == ttnn.MathFidelity.HiFi2
    assert bool(cfg.fp32_dest_acc_en) is True
    assert bool(cfg.math_approx_mode) is False


def test_default_compute_config_call(device):
    """compute_kernel_config=None runs the op's default (HiFi2, fp32 DEST)."""
    a_shape, b_shape = (1, 384, 1536), (1536, 1024)
    A, B, A_q, B_q = make_operands(a_shape, b_shape, ttnn.bfloat16, seed=7)
    out = g1_minimal_matmul(to_device(A, device, ttnn.bfloat16), to_device(B, device, ttnn.bfloat16))
    check_output(
        out,
        reference(A_q, B_q),
        shape=[1, 384, 1024],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16, ttnn.MathFidelity.HiFi2),
    )


@pytest.mark.parametrize(
    "a_buffer,memory_config,expected_buffer",
    [
        ("l1", None, ttnn.BufferType.L1),  # memory_config=None -> A's memory config
        ("dram", None, ttnn.BufferType.DRAM),
        ("l1", ttnn.DRAM_MEMORY_CONFIG, ttnn.BufferType.DRAM),  # an explicit memory_config wins
        ("dram", ttnn.L1_MEMORY_CONFIG, ttnn.BufferType.L1),
    ],
    ids=["a_l1_default", "a_dram_default", "a_l1_out_dram", "a_dram_out_l1"],
)
def test_output_memory_config(device, a_buffer, memory_config, expected_buffer):
    a_shape, b_shape = (1, 256, 1024), (1024, 512)
    A, B, A_q, B_q = make_operands(a_shape, b_shape, ttnn.bfloat16)
    a_mc = ttnn.L1_MEMORY_CONFIG if a_buffer == "l1" else ttnn.DRAM_MEMORY_CONFIG
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16, a_mc),
        to_device(B, device, ttnn.bfloat16),
        memory_config=memory_config,
        compute_kernel_config=compute_config(),
    )
    mc = out.memory_config()
    assert mc.buffer_type == expected_buffer, f"output in {mc.buffer_type}, expected {expected_buffer}"
    assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    check_output(
        out,
        reference(A_q, B_q),
        shape=[1, 256, 512],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16),
    )


@pytest.mark.parametrize("swiglu", [False, True], ids=["plain", "swiglu"])
def test_output_dtype_override(device, swiglu):
    a_shape, b_shape = (1, 256, 512), (512, 1024)
    A, B, A_q, B_q = make_operands(a_shape, b_shape, ttnn.bfloat16)
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16),
        to_device(B, device, ttnn.bfloat16),
        dtype=ttnn.bfloat8_b,
        fuse_swiglu=swiglu,
        compute_kernel_config=compute_config(),
    )
    check_output(
        out,
        reference(A_q, B_q, swiglu=swiglu),
        shape=[1, 256, 512 if swiglu else 1024],
        dtype=ttnn.bfloat8_b,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat8_b),
    )


def test_config_hint_does_not_change_result(device):
    """config is a performance hint: the result must not depend on it."""
    a_shape, b_shape = (1, 512, 1024), (1024, 768)
    A, B, _, _ = make_operands(a_shape, b_shape, ttnn.bfloat16)
    a, b = to_device(A, device, ttnn.bfloat16), to_device(B, device, ttnn.bfloat16)
    base = ttnn.to_torch(g1_minimal_matmul(a, b, compute_kernel_config=compute_config()))
    hint = ttnn.MinimalMatmulConfig(
        M_block_size=4,
        K_block_size=4,
        N_block_size=4,
        subblock_h=1,
        subblock_w=4,
        compute_with_storage_grid_size=ttnn.CoreCoord(4, 4),
    )
    hinted = ttnn.to_torch(g1_minimal_matmul(a, b, config=hint, compute_kernel_config=compute_config()))
    assert torch.equal(base, hinted)


def test_fused_activation_forms_none(device):
    """fused_activation=None with fuse_swiglu=False is the identity epilogue (explicit keywords)."""
    a_shape, b_shape = (1, 128, 256), (256, 256)
    A, B, A_q, B_q = make_operands(a_shape, b_shape, ttnn.bfloat16)
    out = g1_minimal_matmul(
        to_device(A, device, ttnn.bfloat16),
        to_device(B, device, ttnn.bfloat16),
        None,
        fused_activation=None,
        fuse_swiglu=False,
        compute_kernel_config=compute_config(),
    )
    check_output(
        out,
        reference(A_q, B_q),
        shape=[1, 128, 256],
        dtype=ttnn.bfloat16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(ttnn.bfloat16),
    )


# ---------------------------------------------------------------------------
# Contract violations: ValueError before any device work
# ---------------------------------------------------------------------------


def _t(device, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return to_device(torch.randn(shape), device, dtype, layout=layout)


def test_contract_errors(device, expect_error):
    a = _t(device, (64, 64))
    b = _t(device, (64, 128))

    with expect_error(ValueError, "g1_minimal_matmul"):  # A rank < 2
        g1_minimal_matmul(_t(device, (64,), layout=ttnn.ROW_MAJOR_LAYOUT), b)
    with expect_error(ValueError, "g1_minimal_matmul"):  # B rank < 2
        g1_minimal_matmul(a, _t(device, (64,), layout=ttnn.ROW_MAJOR_LAYOUT))
    with expect_error(ValueError, "g1_minimal_matmul"):  # A[-1] != B[-2]
        g1_minimal_matmul(a, _t(device, (96, 128)))
    with expect_error(ValueError, "g1_minimal_matmul"):  # batched weight
        g1_minimal_matmul(_t(device, (2, 64, 64)), _t(device, (2, 64, 128)))
    with expect_error(ValueError, "g1_minimal_matmul"):  # bias last dim != N
        g1_minimal_matmul(a, b, _t(device, (1, 64)))
    with expect_error(ValueError, "g1_minimal_matmul"):  # bias leading dim != 1
        g1_minimal_matmul(a, b, bias_tensor=_t(device, (2, 128)))
    with expect_error(ValueError, "g1_minimal_matmul"):  # SwiGLU needs N % 64 == 0
        g1_minimal_matmul(a, _t(device, (64, 96)), fuse_swiglu=True)
    with expect_error(ValueError, "g1_minimal_matmul"):  # SwiGLU is not combined with a fused activation
        g1_minimal_matmul(a, b, fuse_swiglu=True, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU))


def test_concat_contract_errors(device, expect_error):
    p = _t(device, (1, 64, 64))
    s = _t(device, (1, 64, 64))
    b = _t(device, (128, 64))

    with expect_error(ValueError, "g1_minimal_matmul"):  # not exactly two tensors
        g1_minimal_matmul([p, s, s], _t(device, (192, 64)))
    with expect_error(ValueError, "g1_minimal_matmul"):
        g1_minimal_matmul([p], _t(device, (64, 64)))
    with expect_error(ValueError, "g1_minimal_matmul"):  # dtypes differ
        g1_minimal_matmul([p, _t(device, (1, 64, 64), dtype=ttnn.bfloat8_b)], b)
    with expect_error(ValueError, "g1_minimal_matmul"):  # logical rows differ even though both pad to 256
        g1_minimal_matmul([_t(device, (1, 255, 64)), _t(device, (1, 225, 64))], b)
    with expect_error(ValueError, "g1_minimal_matmul"):  # leading dims differ
        g1_minimal_matmul([_t(device, (2, 64, 64)), s], b)
    with expect_error(ValueError, "g1_minimal_matmul"):  # ranks differ
        g1_minimal_matmul([_t(device, (64, 64)), s], b)
    with expect_error(ValueError, "g1_minimal_matmul"):  # B[-2] != pad32(K_prefix) + pad32(K_suffix) (96 + 32 = 128)
        g1_minimal_matmul([_t(device, (1, 64, 94)), _t(device, (1, 64, 20))], _t(device, (114, 64)))


# ---------------------------------------------------------------------------
# Permanent refusals (outside TARGET / outside this op): NotImplementedError subclasses
# ---------------------------------------------------------------------------


def test_refusals(device, expect_error):
    a = _t(device, (64, 64))
    b = _t(device, (64, 128))

    with expect_error(NotImplementedError, "g1_minimal_matmul"):  # an activation outside TARGET
        g1_minimal_matmul(a, b, fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU))
    with expect_error(NotImplementedError, "g1_minimal_matmul"):  # approximate GELU (non-zero param)
        g1_minimal_matmul(a, b, fused_activation=(ttnn.UnaryOpType.GELU, 1.0))
    with expect_error(NotImplementedError, "g1_minimal_matmul"):  # ROW_MAJOR A
        g1_minimal_matmul(_t(device, (64, 64), layout=ttnn.ROW_MAJOR_LAYOUT), b)
    with expect_error(NotImplementedError, "g1_minimal_matmul"):  # a sharded output placement
        g1_minimal_matmul(a, b, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
