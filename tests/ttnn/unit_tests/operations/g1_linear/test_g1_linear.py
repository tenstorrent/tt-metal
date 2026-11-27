# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g1_linear (op_design.md). Immutable: the implementer does not edit this file.

    out = activation(A' @ B' + bias)

Every numeric check gates on PCC and relative RMS together, with the golden suite's limits
(eval/golden_tests/g1_linear/helpers.py: TOLERANCES at HiFi4, LOW_FIDELITY_TOLERANCES at HiFi2 / LoFi),
against an fp32 torch reference built from the operands as the device stores them.

Cells the op may not support yet (activations, transposes: TARGET values that later refinements unlock) are
checked support-or-refuse: when the cell is inside the op's SUPPORTED (and no EXCLUSION matches) the output
must be correct, otherwise the call must raise a support refusal (NotImplementedError). Contract violations
must raise ValueError regardless of support.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_linear.helpers import LOW_FIDELITY_TOLERANCES, TOLERANCES
from eval.metrics import check_output
from ttnn.operations.g1_linear import (
    EXCLUSIONS,
    INPUT_TAGGERS,
    SUPPORTED,
    default_compute_kernel_config,
    g1_linear,
)

TILE = 32
BF16, BFP8, BFP4, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
HIFI4, HIFI2, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
_ML = ttnn.TensorMemoryLayout


# ---------------------------------------------------------------------------
# Reference + helpers
# ---------------------------------------------------------------------------


def quantize(t, dtype):
    """The values a `dtype` TILE tensor stores for `t`."""
    if dtype in (BFP8, BFP4):
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()
    if dtype == FP32:
        return t.float()
    return t.to(torch.bfloat16).float()


def canonical_activation(activation):
    if activation is None:
        return "none"
    if isinstance(activation, str):
        return activation.lower()
    name = activation.op_type.name.upper()
    if name in ("RELU", "SILU"):
        return name.lower()
    if name == "GELU":
        params = list(getattr(activation, "params", []) or [])
        return "gelu" if params and float(params[0]) == 0.0 else "gelu_approx"
    return name.lower()


_TORCH_ACT = {
    "none": lambda y: y,
    "relu": torch.relu,
    "silu": torch.nn.functional.silu,
    "gelu": torch.nn.functional.gelu,  # exact erf GELU
}


def torch_linear(a, b, *, bias=None, activation="none", transpose_a=False, transpose_b=False):
    a = a.transpose(-1, -2) if transpose_a else a
    b = b.transpose(-1, -2) if transpose_b else b
    y = torch.matmul(a.float(), b.float())
    if bias is not None:
        y = y + bias.float()
    return _TORCH_ACT[activation](y)


def expected_shape(a_shape, b_shape, transpose, bias_shape):
    a_log = list(a_shape)
    if "a" in transpose:
        a_log[-1], a_log[-2] = a_log[-2], a_log[-1]
    n = b_shape[-2] if "b" in transpose else b_shape[-1]
    out = tuple(a_log[:-1]) + (n,)
    if bias_shape is not None:
        out = tuple(torch.broadcast_shapes(out, tuple(bias_shape)))
    return list(out)


def tolerance(out_dtype, fp32_dest_acc_en, fidelity):
    table = TOLERANCES if fidelity == HIFI4 else LOW_FIDELITY_TOLERANCES
    return table[(out_dtype, fp32_dest_acc_en)]


def cell_axes(*, a_dtype, b_dtype, fp32_dest_acc_en, placement, bias, activation, a_shape, b_shape, transpose):
    axes = {
        "dtype": a_dtype,
        "weight_dtype": b_dtype,
        "layout": ttnn.TILE_LAYOUT,
        "fp32_dest_acc_en": fp32_dest_acc_en,
        "placement": placement,
        "bias": bias,
        "activation": activation,
    }
    inputs = (list(a_shape), list(b_shape), transpose)
    for name, tagger in INPUT_TAGGERS.items():
        axes[name] = tagger(inputs, axes)
    return axes


def is_supported(axes):
    for axis, allowed in SUPPORTED.items():
        if axis in axes and axes[axis] not in allowed:
            return False
    return not any(all(axes.get(k) == v for k, v in exc.items()) for exc in EXCLUSIONS)


def to_device(t, device, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    x = ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if memory_config != ttnn.DRAM_MEMORY_CONFIG:
        x = ttnn.to_memory_config(x, memory_config)
    return x


def compute_config(fidelity=HIFI4, fp32_dest_acc_en=True):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
    )


def bias_dtype_for(b_dtype):
    return BFP8 if b_dtype == BFP4 else b_dtype


def run_interleaved(
    device,
    expect_error,
    a_shape,
    b_shape,
    *,
    a_dtype=BF16,
    b_dtype=BF16,
    out_dtype=None,
    fp32_dest_acc_en=True,
    fidelity=HIFI4,
    bias_shape=None,
    activation=None,
    transpose="none",
    a_mem=ttnn.DRAM_MEMORY_CONFIG,
    b_mem=ttnn.DRAM_MEMORY_CONFIG,
    out_mem=None,
    program_config=None,
    core_grid=None,
):
    """Build A, B (and bias), call g1_linear, and check it (or check the support refusal)."""
    torch.manual_seed(42)
    transpose_a, transpose_b = "a" in transpose, "b" in transpose
    k = a_shape[-2] if transpose_a else a_shape[-1]
    act_name = canonical_activation(
        activation if activation is not None else getattr(program_config, "fused_activation", None)
    )

    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(k)
    tt_a = to_device(A, device, a_dtype, a_mem)
    tt_b = to_device(B, device, b_dtype, b_mem)
    kwargs = {}
    ref_bias = None
    if bias_shape is not None:
        bd = bias_dtype_for(b_dtype)
        torch_bias = torch.randn(bias_shape) * 0.5
        kwargs["bias"] = to_device(torch_bias, device, bd)
        ref_bias = quantize(torch_bias, bd)
    if transpose_a:
        kwargs["transpose_a"] = True
    if transpose_b:
        kwargs["transpose_b"] = True
    if activation is not None:
        kwargs["activation"] = activation
    if out_dtype is not None:
        kwargs["dtype"] = out_dtype
    if out_mem is not None:
        kwargs["memory_config"] = out_mem
    if program_config is not None:
        kwargs["program_config"] = program_config
    if core_grid is not None:
        kwargs["core_grid"] = core_grid
    cfg = compute_config(fidelity, fp32_dest_acc_en)

    axes = cell_axes(
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        fp32_dest_acc_en=fp32_dest_acc_en,
        placement="interleaved",
        bias="none" if bias_shape is None else "row",
        activation=act_name,
        a_shape=a_shape,
        b_shape=b_shape,
        transpose=transpose,
    )
    if not is_supported(axes):
        with expect_error(NotImplementedError, ""):
            g1_linear(tt_a, tt_b, compute_kernel_config=cfg, **kwargs)
        return None

    out = g1_linear(tt_a, tt_b, compute_kernel_config=cfg, **kwargs)
    expected = torch_linear(
        quantize(A, a_dtype),
        quantize(B, b_dtype),
        bias=ref_bias,
        activation=act_name,
        transpose_a=transpose_a,
        transpose_b=transpose_b,
    )
    shape = expected_shape(a_shape, b_shape, transpose, bias_shape)
    expected = expected.reshape(shape)
    o_dtype = out_dtype if out_dtype is not None else a_dtype
    check_output(
        out,
        expected,
        shape=shape,
        dtype=o_dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(o_dtype, fp32_dest_acc_en, fidelity),
    )
    want_mem = out_mem if out_mem is not None else ttnn.DRAM_MEMORY_CONFIG
    mc = out.memory_config()
    assert mc.memory_layout == _ML.INTERLEAVED and mc.buffer_type == want_mem.buffer_type
    return out


# ---------------------------------------------------------------------------
# Interleaved placement: shapes x dtypes (Phase 0 core)
# ---------------------------------------------------------------------------

# (A stored, B stored) and the regime each shape is meant to exercise on a grid >= 8x8.
SHAPES = [
    pytest.param((1, 1, 32, 32), (32, 32), id="single_tile"),
    pytest.param((1, 1, 256, 512), (512, 384), id="multi_tile_non_square"),
    pytest.param((2, 3, 64, 128), (128, 96), id="multi_batch_shared_b"),
    pytest.param((1, 2048), (2048, 1536), id="m1_rank2_stream"),  # 1-D N split + A broadcast
    pytest.param((1, 47, 256), (256, 256), id="m_non_aligned"),
    pytest.param((1, 1024, 1024), (1024, 1024), id="2d_mcast"),  # 2-D split, row / column multicast
    pytest.param((1, 1, 32, 8192), (8192, 256), id="deep_k_multi_kblock"),  # K-walk with partials
    pytest.param((1, 4096, 256), (256, 128), id="tall_narrow"),  # M-only split, B multicast
]

DTYPES = [
    pytest.param(BF16, BF16, None, True, id="bf16xbf16"),
    pytest.param(BFP8, BFP4, BF16, True, id="bf8bxbf4b_to_bf16"),
    pytest.param(FP32, BF16, None, True, id="fp32xbf16"),
    pytest.param(BF16, BFP8, None, False, id="bf16xbf8b_dest16"),
]


@pytest.mark.parametrize("a_dtype,b_dtype,out_dtype,fp32_dest_acc_en", DTYPES)
@pytest.mark.parametrize("a_shape,b_shape", SHAPES)
def test_interleaved(device, a_shape, b_shape, a_dtype, b_dtype, out_dtype, fp32_dest_acc_en, expect_error):
    run_interleaved(
        device,
        expect_error,
        a_shape,
        b_shape,
        a_dtype=a_dtype,
        b_dtype=b_dtype,
        out_dtype=out_dtype,
        fp32_dest_acc_en=fp32_dest_acc_en,
    )


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        pytest.param((1, 4, 64, 128), (1, 4, 128, 256), id="batched_rank4"),
        pytest.param((2, 64, 256), (2, 256, 128), id="batched_rank3"),
        pytest.param((3, 96, 64), (3, 64, 160), id="batched_m_ragged_split"),
    ],
)
def test_batched_weight(device, a_shape, b_shape, expect_error):
    run_interleaved(device, expect_error, a_shape, b_shape)


@pytest.mark.parametrize(
    "a_shape,b_shape,a_buf,out_buf",
    [
        # Qwen3.8 prefill M = 128 regime (bank-local weight stream): A in L1, bf4b weight, LoFi.
        pytest.param((1, 128, 1536), (1536, 1024), "l1", "dram", id="prefill128_a_l1"),
        pytest.param((1, 128, 1536), (1536, 1024), "dram", "l1", id="prefill128_out_l1"),
        pytest.param((1, 1, 32, 1024), (1024, 2048), "l1", "l1", id="decode32_all_l1"),
    ],
)
def test_interleaved_l1_operands(device, a_shape, b_shape, a_buf, out_buf, expect_error):
    mem = {"l1": ttnn.L1_MEMORY_CONFIG, "dram": ttnn.DRAM_MEMORY_CONFIG}
    run_interleaved(
        device,
        expect_error,
        a_shape,
        b_shape,
        b_dtype=BFP4,
        out_dtype=BF16,
        fidelity=LOFI,
        a_mem=mem[a_buf],
        out_mem=mem[out_buf],
    )


def test_weight_in_l1(device, expect_error):
    """B interleaved in L1: the bank-local split is inexpressible, so the flat stream / R1 path serves it."""
    run_interleaved(device, expect_error, (1, 1, 32, 512), (512, 1024), b_mem=ttnn.L1_MEMORY_CONFIG)


def test_fp32_hifi2_flux_mlp(device, expect_error):
    """FLUX.2 timestep linear_1 shape: fp32 A x bf16 weight -> fp32, HiFi2."""
    run_interleaved(device, expect_error, (1, 256), (256, 6144), a_dtype=FP32, b_dtype=BF16, fidelity=HIFI2)


# ---------------------------------------------------------------------------
# Bias (row) and output-rank broadcast
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a_shape,bias_shape",
    [
        pytest.param((1, 1, 64, 256), (384,), id="rank1_bias"),
        pytest.param((1, 1, 64, 256), (1, 384), id="rank2_bias"),
        pytest.param((1, 64, 256), (1, 1, 384), id="rank3_bias"),
        pytest.param((1, 1, 64, 256), (1, 1, 1, 384), id="rank4_bias"),
        pytest.param((64, 256), (1, 1, 1, 384), id="bias_rank_above_output"),  # output gains leading 1s
        pytest.param((2, 47, 256), (1, 384), id="bias_m_non_aligned_batched_a"),
    ],
)
@pytest.mark.parametrize(
    "b_dtype,fidelity",
    [pytest.param(BF16, HIFI4, id="bf16"), pytest.param(BFP4, LOFI, id="bf4b_lofi")],
)
def test_bias_row(device, a_shape, bias_shape, b_dtype, fidelity, expect_error):
    run_interleaved(
        device,
        expect_error,
        a_shape,
        (256, 384),
        b_dtype=b_dtype,
        out_dtype=BF16,
        fidelity=fidelity,
        bias_shape=bias_shape,
    )


def test_bias_deep_k(device, expect_error):
    """Bias epilogue after a multi-K-block walk (Interm partials)."""
    run_interleaved(device, expect_error, (1, 1, 64, 4096), (4096, 512), bias_shape=(1, 512))


# ---------------------------------------------------------------------------
# Activations (TARGET; support-or-refuse)
# ---------------------------------------------------------------------------

ACTIVATIONS = [
    pytest.param("relu", id="relu"),
    pytest.param("silu", id="silu"),
    pytest.param("gelu", id="gelu"),
    pytest.param(ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU), id="uwp_relu"),
    pytest.param(ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU), id="uwp_silu"),
    pytest.param(ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU, 0.0), id="uwp_gelu_exact"),
]


@pytest.mark.parametrize("with_bias", [False, True], ids=["no_bias", "bias"])
@pytest.mark.parametrize("activation", ACTIVATIONS)
def test_activation(device, activation, with_bias, expect_error):
    run_interleaved(
        device,
        expect_error,
        (1, 1, 128, 512),
        (512, 256),
        bias_shape=(1, 256) if with_bias else None,
        activation=activation,
    )


@pytest.mark.parametrize("activation", ["relu", "silu", "gelu"])
def test_activation_multi_kblock_bf8b_out(device, activation, expect_error):
    """The activation applies to the K-summed result, never to a partial (deep K, bf8b output)."""
    run_interleaved(device, expect_error, (1, 64, 4096), (4096, 256), out_dtype=BFP8, activation=activation)


@pytest.mark.parametrize("activation", ["relu", "gelu"])
def test_fused_activation_from_program_config(device, activation, expect_error):
    """program_config.fused_activation is the activation, exactly as if passed as activation=."""
    grid = device.compute_with_storage_grid_size()
    op_type = {"relu": ttnn.UnaryOpType.RELU, "gelu": ttnn.UnaryOpType.GELU}[activation]
    fused = ttnn.UnaryWithParam(op_type) if activation == "relu" else ttnn.UnaryWithParam(op_type, 0.0)
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=4,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=fused,
        mcast_in0=True,
    )
    run_interleaved(device, expect_error, (1, 1, 128, 256), (256, 512), program_config=pc)


@pytest.mark.parametrize(
    "activation",
    ["gelu_approx", ttnn.UnaryWithParam(ttnn.UnaryOpType.GELU), ttnn.UnaryWithParam(ttnn.UnaryOpType.SIGMOID)],
    ids=["gelu_approx_str", "uwp_gelu_no_param", "uwp_sigmoid"],
)
def test_activation_outside_target_is_refused(device, activation, expect_error):
    a = to_device(torch.randn(1, 1, 32, 64), device, BF16)
    b = to_device(torch.randn(64, 64), device, BF16)
    with expect_error(NotImplementedError, ""):
        g1_linear(a, b, activation=activation)


# ---------------------------------------------------------------------------
# Transposes (TARGET; support-or-refuse)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "a_shape,b_shape,transpose",
    [
        pytest.param((2, 256, 384), (1152, 384), "b", id="tb_nn_linear_layout"),
        pytest.param((1, 1, 64, 512), (256, 512), "b", id="tb_rank4"),
        pytest.param((1, 1024), (2048, 1024), "b", id="tb_m1_stream"),
        pytest.param((1, 256, 64), (256, 512), "a", id="ta_rank3"),
        pytest.param((2, 1, 128, 96), (128, 256), "a", id="ta_batched_a"),
        pytest.param((1, 4, 128, 64), (1, 4, 192, 64), "b", id="tb_batched_weight"),  # B stored (N, K) per batch
    ],
)
@pytest.mark.parametrize("a_dtype,b_dtype", [pytest.param(BF16, BF16, id="bf16"), pytest.param(BFP8, BFP8, id="bf8b")])
def test_transpose(device, a_shape, b_shape, transpose, a_dtype, b_dtype, expect_error):
    run_interleaved(device, expect_error, a_shape, b_shape, a_dtype=a_dtype, b_dtype=b_dtype, transpose=transpose)


# Refinement 1: one transposed case per interleaved regime / walk (test_g1_linear_regimes.py pins the regimes):
# R1a (2-D multicast), R1b-bank (transpose_a only: a stored (N, K) B has no bank runs) and the flat R1b, R1e (tall
# M-only split + B multicast), R1 deep-K walks (raw K-walk + NONE_RAW_WALK under transpose_b, the helper walk under
# transpose_a), the bias epilogue (raw Interm walk / helper Interm walk), R1d (batched B), m_non_aligned, fp32 A
# (Float32 cb_act_transposed) and 16-bit DEST.
TRANSPOSE_REGIME_CASES = [
    pytest.param((1, 1024, 1024), (1024, 1024), "a", BF16, BF16, {}, id="ta_r1a_2d_mcast"),
    pytest.param((1, 1024, 1024), (1024, 1024), "b", BF16, BF16, {}, id="tb_r1a_2d_mcast"),
    pytest.param(
        (1, 1536, 128),
        (1536, 1024),
        "a",
        BF16,
        BFP4,
        {"fidelity": LOFI, "a_mem": ttnn.L1_MEMORY_CONFIG},
        id="ta_r1b_bank_prefill128",
    ),
    pytest.param((1, 1, 32, 1024), (2048, 1024), "b", BF16, BFP4, {"fidelity": LOFI}, id="tb_r1b_flat_decode32"),
    pytest.param((1, 256, 1), (256, 6144), "a", BF16, BF16, {"fidelity": HIFI2}, id="ta_r1b_m1_guidance"),
    pytest.param((1, 256, 4096), (256, 128), "a", BF16, BF16, {}, id="ta_r1e_tall_narrow"),
    pytest.param((1, 4096, 256), (128, 256), "b", BF16, BF16, {}, id="tb_r1e_tall_narrow"),
    pytest.param((1, 1, 8192, 32), (8192, 256), "a", BF16, BF16, {}, id="ta_deep_k"),
    pytest.param((1, 1, 32, 8192), (256, 8192), "b", BF16, BF16, {}, id="tb_deep_k"),
    pytest.param((1, 1, 8192, 32), (8192, 256), "a", BF16, BF16, {"bias_shape": (256,)}, id="ta_deep_k_bias"),
    pytest.param((1, 1, 32, 8192), (256, 8192), "b", BF16, BF16, {"bias_shape": (256,)}, id="tb_deep_k_bias"),
    pytest.param((2, 384, 256), (384, 512), "a", BFP8, BFP8, {"bias_shape": (512,)}, id="ta_bias_bf8b"),
    pytest.param((1, 4, 128, 64), (1, 4, 128, 256), "a", BF16, BF16, {}, id="ta_r1d_batched"),
    pytest.param((1, 256, 47), (256, 256), "a", BF16, BF16, {}, id="ta_m_non_aligned"),
    pytest.param((2, 3, 64, 40), (64, 96), "a", BF16, BF16, {}, id="ta_m_non_aligned_folded_batches"),
    pytest.param((1, 256, 64), (256, 512), "a", FP32, BF16, {}, id="ta_fp32"),
    pytest.param((2, 256, 384), (1152, 384), "b", FP32, BF16, {}, id="tb_fp32"),
    pytest.param((1, 512, 256), (512, 384), "a", BF16, BFP8, {"fp32_dest_acc_en": False}, id="ta_dest16"),
    pytest.param((1, 256, 512), (384, 512), "b", BF16, BFP8, {"fp32_dest_acc_en": False}, id="tb_dest16"),
]


@pytest.mark.parametrize("a_shape,b_shape,transpose,a_dtype,b_dtype,extra", TRANSPOSE_REGIME_CASES)
def test_transpose_regimes(device, a_shape, b_shape, transpose, a_dtype, b_dtype, extra, expect_error):
    run_interleaved(
        device, expect_error, a_shape, b_shape, a_dtype=a_dtype, b_dtype=b_dtype, transpose=transpose, **extra
    )


def test_transpose_b_with_bias_and_activation(device, expect_error):
    run_interleaved(
        device, expect_error, (1, 1, 96, 256), (384, 256), transpose="b", bias_shape=(384,), activation="silu"
    )


# ---------------------------------------------------------------------------
# dram_sharded placement (Qwen3.8 decode)
# ---------------------------------------------------------------------------


def _a_width_shard(device, m_rows, k, cores):
    """A L1 width-sharded over K: `cores` an int (row-major count) or an (x, y) rectangle from (0, 0)."""
    grid = device.compute_with_storage_grid_size()
    if isinstance(cores, int):
        crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
        n = cores
    else:
        x, y = cores
        crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(x - 1, y - 1))})
        n = x * y
    assert k % (n * TILE) == 0
    spec = ttnn.ShardSpec(crs, [m_rows, k // n], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(_ML.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def _b_dram_shard(device, k, n):
    banks = device.dram_grid_size().x
    width = -(-n // (TILE * banks)) * TILE
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    return ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED, ttnn.BufferType.DRAM, ttnn.ShardSpec(grid, [k, width], ttnn.ShardOrientation.ROW_MAJOR)
    )


def run_dram_sharded(
    device,
    m,
    k,
    n,
    a_cores,
    *,
    b_dtype=BFP4,
    fidelity=LOFI,
    fp32_dest_acc_en=True,
    with_bias=False,
    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
    program_config=None,
):
    torch.manual_seed(42)
    grid = device.compute_with_storage_grid_size()
    ncores = a_cores if isinstance(a_cores, int) else a_cores[0] * a_cores[1]
    if (isinstance(a_cores, int) and ncores > grid.x * grid.y) or (
        not isinstance(a_cores, int) and (a_cores[0] > grid.x or a_cores[1] > grid.y)
    ):
        pytest.skip(f"A shard grid {a_cores} does not fit the device grid {grid}")
    a_shape, b_shape = (1, 1, m, k), (k, n)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(k)
    tt_a = to_device(A, device, BF16, _a_width_shard(device, -(-m // TILE) * TILE, k, a_cores))
    tt_b = to_device(B, device, b_dtype, _b_dram_shard(device, k, n))
    kwargs = {"dtype": BF16, "memory_config": memory_config}
    ref_bias = None
    if with_bias:
        bd = bias_dtype_for(b_dtype)
        torch_bias = torch.randn(1, n) * 0.5
        kwargs["bias"] = to_device(torch_bias, device, bd)
        ref_bias = quantize(torch_bias, bd)
    if program_config is not None:
        kwargs["program_config"] = program_config
    cfg = compute_config(fidelity, fp32_dest_acc_en)

    out = g1_linear(tt_a, tt_b, compute_kernel_config=cfg, **kwargs)
    expected = torch_linear(quantize(A, BF16), quantize(B, b_dtype), bias=ref_bias)
    check_output(
        out,
        expected,
        shape=[1, 1, m, n],
        dtype=BF16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(BF16, fp32_dest_acc_en, fidelity),
    )
    mc = out.memory_config()
    assert mc.memory_layout == _ML.WIDTH_SHARDED and mc.buffer_type == ttnn.BufferType.L1
    if memory_config is not None and memory_config.shard_spec is not None:
        got, want = mc.shard_spec, memory_config.shard_spec
        assert list(got.shape) == list(want.shape) and got.grid == want.grid
    return out


@pytest.mark.parametrize(
    "m,k,n,a_cores",
    [
        pytest.param(1, 1024, 2048, 8, id="m1_8cores"),
        pytest.param(32, 1024, 2048, 8, id="m32_8cores"),
        pytest.param(16, 1536, 1280, 8, id="m16_out_proj_like"),
        pytest.param(1, 2560, 4608, 10, id="m1_10cores"),
        pytest.param(1, 4096, 3584, (8, 4), id="m1_rect_8x4"),
    ],
)
def test_dram_sharded(device, m, k, n, a_cores):
    run_dram_sharded(device, m, k, n, a_cores)


@pytest.mark.parametrize(
    "b_dtype,fidelity", [pytest.param(BFP8, HIFI4, id="bf8b_hifi4"), pytest.param(BF16, HIFI2, id="bf16_hifi2")]
)
def test_dram_sharded_dtypes_and_bias(device, b_dtype, fidelity):
    run_dram_sharded(device, 32, 1024, 2048, 8, b_dtype=b_dtype, fidelity=fidelity, with_bias=True)


# Refinement 1: dram_sharded with a batched weight. A's width shards hold every batch's rows (batch-major), B's bank
# shards every batch's K rows of their column slice; R4 walks the batches (per-batch row blocks, B + batch stride).
@pytest.mark.parametrize(
    "lead,m,k,n,a_cores,b_dtype,fidelity,with_bias",
    [
        pytest.param((1, 4), 64, 128, 256, 4, BF16, HIFI4, False, id="golden_shape_4x64x128x256"),
        pytest.param((2,), 32, 1024, 2048, 8, BFP4, LOFI, False, id="b2_m32_8cores"),
        pytest.param((3,), 1, 1024, 2048, 8, BFP8, HIFI4, True, id="b3_m1_bias"),
        pytest.param((2,), 96, 512, 1280, 4, BF16, HIFI2, False, id="b2_m96_c_gt1"),
    ],
)
def test_dram_sharded_batched_weight(device, lead, m, k, n, a_cores, b_dtype, fidelity, with_bias):
    torch.manual_seed(42)
    batches = math.prod(lead)
    m_pad = -(-m // TILE) * TILE
    a_shape, b_shape = (*lead, m, k), (*lead, k, n)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(k)
    tt_a = to_device(A, device, BF16, _a_width_shard(device, batches * m_pad, k, a_cores))
    banks = device.dram_grid_size().x
    width = -(-n // (TILE * banks)) * TILE
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    b_mc = ttnn.MemoryConfig(
        _ML.WIDTH_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(grid, [batches * k, width], ttnn.ShardOrientation.ROW_MAJOR),
    )
    tt_b = to_device(B, device, b_dtype, b_mc)
    kwargs = {"dtype": BF16, "memory_config": ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG}
    ref_bias = None
    if with_bias:
        bd = bias_dtype_for(b_dtype)
        torch_bias = torch.randn(1, n) * 0.5
        kwargs["bias"] = to_device(torch_bias, device, bd)
        ref_bias = quantize(torch_bias, bd)
    out = g1_linear(tt_a, tt_b, compute_kernel_config=compute_config(fidelity, True), **kwargs)
    expected = torch_linear(quantize(A, BF16), quantize(B, b_dtype), bias=ref_bias)
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=BF16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=tolerance(BF16, True, fidelity),
    )
    mc = out.memory_config()
    assert mc.memory_layout == _ML.WIDTH_SHARDED and mc.buffer_type == ttnn.BufferType.L1


# Refinement 4: the K tail split (GM_K_TAIL) + raw bias-free walk + deeper A ring of a tail-bound R4 walk. The
# DS_TAIL_MIN_CYCLES gate is lowered to 0 so these small shapes take it; every R4 variant the split touches: the
# cores_per_bank split (accessor output), C = 1 in place, a bias, the padded last bank, a batched weight, a requested
# output spec, and a non-worker A sender (10 A cores).
@pytest.mark.parametrize("k_tail", [2, 3])
@pytest.mark.parametrize(
    "case",
    ["m1", "m32_bias_bf8b", "c1_in_place", "padded_last_bank", "requested_spec", "m1_10cores", "batched_bias"],
)
def test_dram_sharded_k_tail(device, monkeypatch, case, k_tail):
    from ttnn.operations.g1_linear import g1_linear_program_descriptor as pd

    monkeypatch.setattr(pd, "DS_TAIL_MIN_CYCLES", 0)
    monkeypatch.setattr(pd, "DS_K_TAIL", k_tail)
    if case == "m1":
        run_dram_sharded(device, 1, 2048, 2048, 8)
    elif case == "m32_bias_bf8b":
        run_dram_sharded(device, 32, 2048, 2048, 8, b_dtype=BFP8, fidelity=HIFI4, with_bias=True)
    elif case == "c1_in_place":
        monkeypatch.setattr(pd, "DS_CORES_PER_BANK", 1)
        run_dram_sharded(device, 1, 2048, 2048, 8)
    elif case == "padded_last_bank":
        run_dram_sharded(device, 1, 2048, 1056, 8)
    elif case == "requested_spec":
        grid = device.compute_with_storage_grid_size()
        spec = ttnn.ShardSpec(
            ttnn.num_cores_to_corerangeset(8, grid, True), [TILE, 2048 // 8], ttnn.ShardOrientation.ROW_MAJOR
        )
        requested = ttnn.MemoryConfig(_ML.WIDTH_SHARDED, ttnn.BufferType.L1, spec)
        run_dram_sharded(device, 1, 2048, 2048, 8, memory_config=requested)
    elif case == "m1_10cores":
        run_dram_sharded(device, 1, 2560, 4608, 10)
    else:
        test_dram_sharded_batched_weight(device, (3,), 1, 1024, 2048, 8, BFP8, HIFI4, True)


def test_dram_sharded_padded_last_bank(device):
    """N not a multiple of banks x 32: the last bank's shard is partly padding."""
    run_dram_sharded(device, 1, 1024, 1056, 8)


def test_dram_sharded_requested_output_spec(device):
    """A memory_config that carries a shard spec is honored exactly."""
    grid = device.compute_with_storage_grid_size()
    n, cores = 2048, 8
    crs = ttnn.num_cores_to_corerangeset(cores, grid, True)
    spec = ttnn.ShardSpec(crs, [TILE, n // cores], ttnn.ShardOrientation.ROW_MAJOR)
    requested = ttnn.MemoryConfig(_ML.WIDTH_SHARDED, ttnn.BufferType.L1, spec)
    run_dram_sharded(device, 32, 1024, n, 8, memory_config=requested)


def test_dram_sharded_ignores_program_config(device):
    pc = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=4, per_core_M=1, per_core_N=8, fused_activation=None
    )
    ref = run_dram_sharded(device, 1, 1024, 2048, 8)
    out = run_dram_sharded(device, 1, 1024, 2048, 8, program_config=pc)
    assert torch.equal(ttnn.to_torch(ref), ttnn.to_torch(out))


# ---------------------------------------------------------------------------
# Hints ignored, determinism, default config
# ---------------------------------------------------------------------------


def test_program_config_and_core_grid_ignored(device, expect_error):
    grid = device.compute_with_storage_grid_size()
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=8,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=4,
        per_core_N=1,
        fuse_batch=False,
        fused_activation=None,
        mcast_in0=True,
    )
    args = dict(b_dtype=BFP4, out_dtype=BF16, fidelity=LOFI, a_mem=ttnn.L1_MEMORY_CONFIG)
    ref = run_interleaved(device, expect_error, (1, 128, 1536), (1536, 1024), **args)
    out = run_interleaved(
        device, expect_error, (1, 128, 1536), (1536, 1024), program_config=pc, core_grid=ttnn.CoreGrid(y=2, x=2), **args
    )
    assert torch.equal(ttnn.to_torch(ref), ttnn.to_torch(out))


@pytest.mark.parametrize(
    "a_shape,b_shape",
    [
        pytest.param((1, 128, 2048), (2048, 2048), id="prefill_like"),
        pytest.param((1, 1, 32, 16384), (16384, 128), id="deep_k_few_outputs"),
    ],
)
def test_repeat_calls_bit_identical(device, a_shape, b_shape):
    torch.manual_seed(42)
    a = to_device(torch.randn(a_shape), device, BF16)
    b = to_device(torch.randn(b_shape) / math.sqrt(a_shape[-1]), device, BFP8)
    first = ttnn.to_torch(g1_linear(a, b))
    for _ in range(3):
        assert torch.equal(first, ttnn.to_torch(g1_linear(a, b)))


def test_default_compute_kernel_config():
    cfg = default_compute_kernel_config()
    assert cfg.math_fidelity == HIFI4
    assert bool(cfg.fp32_dest_acc_en) is True
    assert bool(cfg.math_approx_mode) is False


# ---------------------------------------------------------------------------
# Contract (ValueError) and support refusals (NotImplementedError)
# ---------------------------------------------------------------------------


def _t(device, shape, dtype=BF16):
    return to_device(torch.randn(shape), device, dtype)


def test_contract_rank_below_two(device, expect_error):
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (64,)), _t(device, (64, 64)))
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (32, 64)), _t(device, (64,)))


def test_contract_k_mismatch(device, expect_error):
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (1, 1, 32, 64)), _t(device, (96, 64)))


def test_contract_k_mismatch_after_transpose(device, expect_error):
    # B (64, 128) with transpose_b is (128, 64): K = 128 != A's 64.
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (32, 64)), _t(device, (64, 128)), transpose_b=True)
    # A (32, 64) with transpose_a is (64, 32): K = 32 != B's 64.
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (32, 64)), _t(device, (64, 128)), transpose_a=True)


def test_contract_batch_mismatch(device, expect_error):
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (1, 2, 32, 64)), _t(device, (1, 3, 64, 32)))


def test_contract_bias_width(device, expect_error):
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (1, 1, 32, 64)), _t(device, (64, 64)), bias=_t(device, (1, 96)))


def test_contract_activation_twice(device, expect_error):
    grid = device.compute_with_storage_grid_size()
    pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=grid,
        in0_block_w=2,
        out_subblock_h=1,
        out_subblock_w=1,
        per_core_M=1,
        per_core_N=1,
        fuse_batch=True,
        fused_activation=ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU),
        mcast_in0=True,
    )
    with expect_error(ValueError, ""):
        g1_linear(_t(device, (1, 1, 32, 64)), _t(device, (64, 64)), activation="relu", program_config=pc)


def test_refusal_non_row_bias(device, expect_error):
    # A (2, N) bias is a contract-valid width but not a row: bias axis "other", a support refusal.
    with expect_error(NotImplementedError, ""):
        g1_linear(_t(device, (1, 1, 32, 64)), _t(device, (64, 64)), bias=_t(device, (2, 64)))


def test_refusal_bfp4_activation(device, expect_error):
    with expect_error(NotImplementedError, ""):
        g1_linear(_t(device, (1, 1, 32, 64), BFP4), _t(device, (64, 64)))


def test_refusal_k_non_aligned(device, expect_error):
    with expect_error(NotImplementedError, ""):
        g1_linear(_t(device, (1, 1, 32, 48)), _t(device, (48, 64)))
