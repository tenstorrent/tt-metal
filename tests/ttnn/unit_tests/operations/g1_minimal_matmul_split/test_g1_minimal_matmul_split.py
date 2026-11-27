# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Acceptance test for g1_minimal_matmul_split (immutable spec; see op_design.md).

outputs = chunk(epilogue(A @ B (+ bias)), chunks, dim=-1), returned as a list of `chunks` TILE tensors written by
one program. Every case stays inside Phase 0 SUPPORTED (dtype bf16 / bfp8_b / fp32, weight bf16 / bfp8_b,
activation none / swiglu, bias without swiglu, tile-aligned or M-non-aligned shapes); the refusal tests cover only
permanent refusals (precision EXCLUSIONS and values outside TARGET), so a refinement never breaks this file.

Accuracy gates are the golden suite's: helpers.TOLERANCES at HiFi4, helpers.LOW_FIDELITY_TOLERANCES below it,
keyed by (output dtype, fp32_dest_acc_en), PCC and relative RMS together, per chunk.

Shape classes (one per regime of op_design.md, grid-independent on any grid >= 8 x 8):
  2-D split with line multicast (R1a), small-M weight streaming from DRAM bank runs (R1b-bank), M = 1 with 17 chunks
  (the time_mod form), tall and narrow (R1e), deep K (multi-K-block walk), one-tile and odd-tile chunks, folded
  leading dims with ragged M.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.metrics import check_output
from ttnn.operations._op_contract import ExcludedCell, UnsupportedAxisValue
from ttnn.operations.g1_minimal_matmul_split import default_compute_kernel_config, g1_minimal_matmul_split

from eval.golden_tests.g1_minimal_matmul_split.helpers import LOW_FIDELITY_TOLERANCES, TOLERANCES

TILE = 32
_BF16, _BFP8, _FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32
_HIFI4, _HIFI2 = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2

# (id, A shape, B shape, chunks)
SHAPES = {
    "single_tile": ((32, 32), (32, 96), 3),  # one-tile chunks: every block row straddles chunks
    "multi_tile_2d": ((1, 512, 1024), (1024, 1536), 3),  # 16 x 48 output tiles: 2-D split (R1a)
    "small_m_stream": ((1, 256, 1536), (1536, 3072), 3),  # 8 tile rows: weight streaming (R1b-bank)
    "m1_17chunks": ((1, 1, 2048), (2048, 2176), 17),  # time_mod form: M = 1, 17 chunks of 4 tiles
    "tall_narrow": ((1, 1, 4096, 256), (256, 384), 3),  # VAE QKV form: tall, narrow (R1e)
    "multi_batch_ragged_m": ((2, 3, 100, 256), (256, 384), 2),  # rank 4, leading dims fold into M, M % 32 != 0
    "deep_k_single_chunk": ((1, 64, 8192), (8192, 256), 1),  # 256 K tiles: multi-K-block walk; chunks = 1
    "odd_chunk_tiles": ((1, 96, 512), (512, 288), 3),  # 3-tile chunks (odd)
    "wide_n": ((1, 1, 128, 256), (256, 8192), 4),  # 4 chunks of 64 tiles
}


def _case(name):
    return pytest.param(*SHAPES[name], id=name)


def _compute_config(fidelity=_HIFI4, fp32_dest_acc_en=True):
    return ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=False
    )


def _tolerance(out_dtype, fp32_dest_acc_en, fidelity):
    table = TOLERANCES if fidelity == _HIFI4 else LOW_FIDELITY_TOLERANCES
    return table[(out_dtype, fp32_dest_acc_en)]


def _quantize(t, dtype):
    """The values a `dtype` TILE tensor stores for `t` (host round trip for block-float formats)."""
    if dtype == _BFP8:
        return ttnn.to_torch(ttnn.from_torch(t.float(), dtype=dtype, layout=ttnn.TILE_LAYOUT)).float()
    if dtype == _BF16:
        return t.to(torch.bfloat16).float()
    return t.float()


def _swiglu_pairs(y):
    """silu(gate) * up over (gate, up) tile pairs: gate = y[..., 64j:64j+32], up = y[..., 64j+32:64j+64]."""
    *lead, n = y.shape
    t = y.reshape(*lead, n // (2 * TILE), 2, TILE)
    return (torch.nn.functional.silu(t[..., 0, :]) * t[..., 1, :]).reshape(*lead, n // 2)


def torch_reference(A, B, chunks, bias=None, activation=None):
    """chunk(act(A @ B + bias), chunks, dim=-1) in fp32, as a list."""
    y = torch.matmul(A.float(), B.float().reshape(B.shape[-2], B.shape[-1]))
    if bias is not None:
        y = y + bias.float().reshape(-1)
    if activation == "swiglu":
        y = _swiglu_pairs(y)
    return [c.contiguous() for c in torch.chunk(y, chunks, dim=-1)]


def _to_device(t, device, dtype, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _make_operands(a_shape, b_shape, *, bias=False, seed=42):
    torch.manual_seed(seed)
    A = torch.randn(a_shape)
    B = torch.randn(b_shape) / math.sqrt(b_shape[-2])
    bias_row = torch.randn(1, b_shape[-1]) * 0.5 if bias else None
    return A, B, bias_row


def run_case(
    device,
    a_shape,
    b_shape,
    chunks,
    *,
    dtype=_BF16,
    weight_dtype=_BF16,
    fp32_dest_acc_en=True,
    fidelity=_HIFI4,
    bias=False,
    swiglu=False,
    out_dtype=None,
    act_mc=ttnn.DRAM_MEMORY_CONFIG,
    weight_mc=ttnn.DRAM_MEMORY_CONFIG,
    memory_config=None,
    compute_kernel_config="explicit",
):
    """Build the operands, dispatch the op, gate every chunk on shape / dtype / layout / placement / PCC / RMS."""
    A, B, bias_row = _make_operands(a_shape, b_shape, bias=bias)
    tt_a = _to_device(A, device, dtype, act_mc)
    tt_b = _to_device(B, device, weight_dtype, weight_mc)
    kwargs = {"chunks": chunks}
    ref_bias = None
    if bias:
        # The bias lives with the weight (dtype and buffer), as the models keep it.
        kwargs["bias_tensor"] = _to_device(bias_row, device, weight_dtype, weight_mc)
        ref_bias = _quantize(bias_row, weight_dtype)
    if swiglu:
        kwargs["fuse_swiglu"] = True
    if out_dtype is not None:
        kwargs["dtype"] = out_dtype
    if memory_config is not None:
        kwargs["memory_config"] = memory_config
    if compute_kernel_config == "explicit":
        kwargs["compute_kernel_config"] = _compute_config(fidelity, fp32_dest_acc_en)

    outputs = g1_minimal_matmul_split(tt_a, tt_b, **kwargs)

    expected = torch_reference(
        _quantize(A, dtype), _quantize(B, weight_dtype), chunks, bias=ref_bias, activation="swiglu" if swiglu else None
    )
    assert isinstance(outputs, list), f"expected a list, got {type(outputs).__name__}"
    assert len(outputs) == chunks, f"expected {chunks} outputs, got {len(outputs)}"
    resolved_out_dtype = out_dtype if out_dtype is not None else dtype
    requested_mc = memory_config if memory_config is not None else act_mc
    width = b_shape[-1] // chunks // (2 if swiglu else 1)
    out_shape = list(a_shape[:-1]) + [width]
    tolerance = _tolerance(resolved_out_dtype, fp32_dest_acc_en, fidelity)
    for i, (out, exp) in enumerate(zip(outputs, expected)):
        mc = out.memory_config()
        assert mc.buffer_type == requested_mc.buffer_type, f"output {i}: buffer {mc.buffer_type}"
        assert mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED, f"output {i}: layout {mc.memory_layout}"
        check_output(
            out, exp, shape=out_shape, dtype=resolved_out_dtype, expected_layout=ttnn.TILE_LAYOUT, tolerance=tolerance
        )
    return outputs


# ---------------------------------------------------------------------------
# Correctness across the shape classes (bf16 x bf16, fp32 DEST, HiFi4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("a_shape, b_shape, chunks", [_case(n) for n in SHAPES])
def test_split_matmul(device, a_shape, b_shape, chunks):
    run_case(device, a_shape, b_shape, chunks)


@pytest.mark.parametrize(
    "a_shape, b_shape, chunks",
    [_case("multi_tile_2d"), _case("m1_17chunks"), _case("multi_batch_ragged_m"), _case("small_m_stream")],
)
@pytest.mark.parametrize(
    "dtype, weight_dtype, fp32_dest_acc_en",
    [
        (_BF16, _BFP8, True),
        (_BFP8, _BF16, True),
        (_FP32, _BF16, True),
        (_BF16, _BF16, False),
        (_BFP8, _BFP8, False),
    ],
    ids=["bf16_bfp8w", "bfp8_bf16w", "fp32_bf16w", "bf16_dest16", "bfp8_bfp8w_dest16"],
)
def test_dtypes(device, a_shape, b_shape, chunks, dtype, weight_dtype, fp32_dest_acc_en):
    run_case(
        device, a_shape, b_shape, chunks, dtype=dtype, weight_dtype=weight_dtype, fp32_dest_acc_en=fp32_dest_acc_en
    )


@pytest.mark.parametrize(
    "a_shape, b_shape, chunks",
    [_case("single_tile"), _case("multi_tile_2d"), _case("tall_narrow"), _case("odd_chunk_tiles")],
)
def test_bias(device, a_shape, b_shape, chunks):
    run_case(device, a_shape, b_shape, chunks, bias=True)


def test_bias_time_mod_dtypes(device):
    """time_mod's mix at a small size: fp32 A, bf16 B and bias, 17 bf16 outputs, HiFi2, fp32 DEST."""
    run_case(
        device, *SHAPES["m1_17chunks"], dtype=_FP32, weight_dtype=_BF16, bias=True, out_dtype=_BF16, fidelity=_HIFI2
    )


@pytest.mark.parametrize(
    "a_shape, b_shape, chunks",
    [
        _case("multi_tile_2d"),
        _case("small_m_stream"),
        _case("m1_17chunks"),
        _case("multi_batch_ragged_m"),
        _case("wide_n"),
    ],
)
@pytest.mark.parametrize("fp32_dest_acc_en", [True, False], ids=["dest32", "dest16"])
def test_swiglu(device, a_shape, b_shape, chunks, fp32_dest_acc_en):
    run_case(device, a_shape, b_shape, chunks, swiglu=True, fp32_dest_acc_en=fp32_dest_acc_en)


@pytest.mark.parametrize("out_dtype", [_FP32, _BFP8, _BF16], ids=["out_fp32", "out_bfp8", "out_bf16"])
def test_output_dtype(device, out_dtype):
    run_case(device, *SHAPES["multi_tile_2d"], out_dtype=out_dtype, bias=out_dtype == _BFP8)


# ---------------------------------------------------------------------------
# Placement: memory_config None follows A; explicit memory_config is honored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "act_mc, weight_mc, memory_config",
    [
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, None),  # outputs inherit A's L1
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG),
        (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG),
        (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG, None),  # B and bias in L1
    ],
    ids=["act_l1", "out_l1", "act_l1_out_dram", "weight_l1"],
)
def test_placement(device, act_mc, weight_mc, memory_config):
    run_case(
        device,
        (1, 64, 256),
        (256, 768),
        3,
        bias=True,
        act_mc=act_mc,
        weight_mc=weight_mc,
        memory_config=memory_config,
    )


# ---------------------------------------------------------------------------
# API behaviour
# ---------------------------------------------------------------------------


def test_default_compute_config(device):
    cfg = default_compute_kernel_config()
    assert cfg.math_fidelity == _HIFI2
    assert bool(cfg.fp32_dest_acc_en) is True
    assert bool(cfg.math_approx_mode) is False
    run_case(device, *SHAPES["multi_tile_2d"], fidelity=_HIFI2, compute_kernel_config=None)


def test_single_chunk_returns_list(device):
    outputs = run_case(device, *SHAPES["deep_k_single_chunk"])
    assert len(outputs) == 1


def _dispatch_bits(device, a_shape, b_shape, chunks, **kwargs):
    A, B, _ = _make_operands(a_shape, b_shape)
    tt_a, tt_b = _to_device(A, device, _BF16), _to_device(B, device, _BF16)
    outs = g1_minimal_matmul_split(tt_a, tt_b, chunks=chunks, compute_kernel_config=_compute_config(), **kwargs)
    return [ttnn.to_torch(o) for o in outs]


def test_config_is_only_a_hint(device):
    """Any MinimalMatmulConfig is accepted and does not change the result (bit-identical)."""
    a_shape, b_shape, chunks = SHAPES["multi_tile_2d"]
    base = _dispatch_bits(device, a_shape, b_shape, chunks)
    hint = ttnn.MinimalMatmulConfig(
        M_block_size=2,
        K_block_size=2,
        N_block_size=2,
        subblock_h=1,
        subblock_w=1,
        compute_with_storage_grid_size=ttnn.CoreCoord(4, 4),
    )
    hinted = _dispatch_bits(device, a_shape, b_shape, chunks, config=hint)
    for i, (x, y) in enumerate(zip(base, hinted)):
        assert torch.equal(x, y), f"chunk {i} differs when a config hint is passed"


@pytest.mark.parametrize("a_shape, b_shape, chunks", [_case("multi_tile_2d"), _case("deep_k_single_chunk")])
def test_deterministic(device, a_shape, b_shape, chunks):
    first = _dispatch_bits(device, a_shape, b_shape, chunks)
    second = _dispatch_bits(device, a_shape, b_shape, chunks)
    for i, (x, y) in enumerate(zip(first, second)):
        assert torch.equal(x, y), f"chunk {i} differs between two identical calls"


# ---------------------------------------------------------------------------
# Contract (ValueError, checked in order, before the support gate)
# ---------------------------------------------------------------------------


def _small(device, a_shape=(64, 64), b_shape=(64, 192), dtype=_BF16, b_dtype=_BF16):
    torch.manual_seed(42)
    return _to_device(torch.randn(a_shape), device, dtype), _to_device(torch.randn(b_shape), device, b_dtype)


@pytest.mark.parametrize(
    "kwargs, b_shape, match",
    [
        ({"chunks": 0}, (64, 192), "minimal_matmul_split requires chunks >= 1"),
        ({"chunks": 0, "dim": 0}, (64, 192), "minimal_matmul_split requires chunks >= 1"),  # chunks checked first
        ({"chunks": True}, (64, 192), "minimal_matmul_split requires chunks >= 1"),
        ({"chunks": 3, "dim": 0}, (64, 192), "minimal_matmul_split currently only supports dim=-1"),
        ({"chunks": 5, "dim": 0}, (64, 192), "minimal_matmul_split currently only supports dim=-1"),  # dim before N
        ({"chunks": 5}, (64, 192), "must be divisible by chunks"),
        ({"chunks": 4}, (64, 192), "must be a multiple of TILE_WIDTH"),  # 192 / 4 = 48
    ],
    ids=["chunks0", "chunks_before_dim", "chunks_bool", "dim0", "dim_before_n", "n_not_divisible", "chunk_not_tile"],
)
def test_contract_split_args(device, kwargs, b_shape, match, expect_error):
    tt_a, tt_b = _small(device, b_shape=b_shape)
    with expect_error((ValueError, RuntimeError), match):
        g1_minimal_matmul_split(tt_a, tt_b, **kwargs)


def test_contract_shapes(device, expect_error):
    tt_a, tt_b = _small(device, a_shape=(64, 64), b_shape=(96, 192))
    with expect_error(ValueError, ""):  # A[-1] != B[-2]
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3)
    tt_a, _ = _small(device)
    tt_b2 = _to_device(torch.randn(2, 64, 192), device, _BF16)
    with expect_error(ValueError, ""):  # B with a leading dim != 1
        g1_minimal_matmul_split(tt_a, tt_b2, chunks=3)
    tt_a, tt_b = _small(device)
    bad_bias = _to_device(torch.randn(1, 96), device, _BF16)
    with expect_error(ValueError, ""):  # bias last dim != N
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, bias_tensor=bad_bias)
    bad_bias = _to_device(torch.randn(2, 192), device, _BF16)
    with expect_error(ValueError, ""):  # bias with a non-1 leading dim
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, bias_tensor=bad_bias)


def test_contract_swiglu(device, expect_error):
    tt_a, tt_b = _small(device, b_shape=(64, 192))
    with expect_error(ValueError, ""):  # fuse_swiglu together with a fused_activation
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, fuse_swiglu=True, fused_activation=(ttnn.UnaryOpType.GELU, False))
    tt_a, tt_b = _small(device, b_shape=(64, 96))
    with expect_error(ValueError, ""):  # N / chunks = 32: no whole (gate, up) pair
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, fuse_swiglu=True)


# ---------------------------------------------------------------------------
# Permanent refusals (NotImplementedError subclasses from _op_contract)
# ---------------------------------------------------------------------------


def test_fp32_needs_fp32_dest(device, expect_error):
    tt_a, tt_b = _small(device, dtype=_FP32)
    with expect_error(ExcludedCell, ""):
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, compute_kernel_config=_compute_config(_HIFI4, False))


@pytest.mark.parametrize(
    "fused_activation",
    [ttnn.UnaryOpType.GELU, (ttnn.UnaryOpType.GELU, True), (ttnn.UnaryOpType.RELU, False)],
    ids=["bare_gelu_approx", "gelu_approx", "relu"],
)
def test_activation_outside_target(device, fused_activation, expect_error):
    tt_a, tt_b = _small(device)
    with expect_error(UnsupportedAxisValue, ""):
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, fused_activation=fused_activation)


def test_sharded_output_outside_target(device, expect_error):
    tt_a, tt_b = _small(device)
    with expect_error(UnsupportedAxisValue, ""):
        g1_minimal_matmul_split(tt_a, tt_b, chunks=3, memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG)
