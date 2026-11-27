# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Acceptance test for g1_matmul (op_design.md). Immutable: the implementer does not edit this file.

    out = activation(op_a(A) @ op_b(B))      op_x = transpose of the last two dims when transpose_x

Two tiers:
- PHASE 0 tests (`_run(..., phase0=True)`) cover the Phase 0 SUPPORTED cells: dtype bf16 / bf8b / fp32,
  weight bf16 / bf8b / bf4b, both DEST widths, placements interleaved / height / block / dram sharded, single and
  batched B, tile-aligned and M-non-aligned shapes, the output dtype kwarg, the PDL model calls, the contract
  checks and determinism. A support refusal there is a FAILURE.
- TARGET tests cover the rest of the API: transposes, activations, batched_shared_a, non-aligned K / N (with
  poisoned tile padding), a float32 B, width_sharded A, and output placements that do not follow A. A support
  refusal (NotImplementedError: UnsupportedAxisValue / ExcludedCell) xfails them. Once a refinement supports the
  cell, the test runs and must pass.

Reference: fp32 torch on the operands as the device stores them (block-float quantization of the STORED tensor,
before any transpose). Gates: the golden suite's helpers.TOLERANCES (HiFi4) / LOW_FIDELITY_TOLERANCES (LoFi,
HiFi2), keyed by (output dtype, fp32_dest_acc_en): PCC and relative RMS together.
"""

from __future__ import annotations

import math

import pytest
import torch
import ttnn

from eval.golden_tests.g1_matmul.helpers import (
    LOW_FIDELITY_TOLERANCES,
    TOLERANCES,
    activation_memory_config,
    check_output,
    check_placement,
    create_ttnn_input_tensor,
    output_memory_config,
    quantize,
    stored_shape,
    weight_memory_config,
)
from ttnn.operations.g1_matmul import g1_matmul

BF16, BF8, BF4, FP32 = ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b, ttnn.float32
HIFI4, HIFI2, LOFI = ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.LoFi
TILE = 32

_ACT = {
    None: lambda y: y,
    "relu": torch.relu,
    "silu": torch.nn.functional.silu,
    "gelu": torch.nn.functional.gelu,  # exact (erf) GELU
}


def torch_reference(a_stored, b_stored, *, transpose_a=False, transpose_b=False, activation=None):
    """activation(op_a(A) @ op_b(B)) in fp32; torch.matmul broadcasting covers single / batched / shared-A B."""
    a = a_stored.float().transpose(-1, -2) if transpose_a else a_stored.float()
    b = b_stored.float().transpose(-1, -2) if transpose_b else b_stored.float()
    return _ACT[activation](torch.matmul(a, b))


def _tolerance(out_dtype, fp32_dest_acc_en, fidelity):
    table = TOLERANCES if fidelity == HIFI4 else LOW_FIDELITY_TOLERANCES
    return table[(out_dtype, fp32_dest_acc_en)]


def _id(shapes):
    a, b = shapes
    return f"A{'x'.join(map(str, a))}_B{'x'.join(map(str, b))}"


def _run(
    device,
    a_logical,
    b_logical,
    *,
    dtype=BF16,
    weight_dtype=BF16,
    fp32_dest_acc_en=True,
    fidelity=HIFI4,
    math_approx_mode=False,
    transpose_a=False,
    transpose_b=False,
    activation=None,
    out_dtype=None,
    placement="interleaved",
    extras=None,
    phase0=True,
    poison_padding=False,
):
    """Build A / B as stored, call g1_matmul, check placement and accuracy. Returns the output tensor."""
    extras = dict(extras or {})
    torch.manual_seed(42)
    a_stored = stored_shape(list(a_logical), transpose_a)
    b_stored = stored_shape(list(b_logical), transpose_b)
    k = a_logical[-1]
    A = torch.randn(a_stored)
    B = torch.randn(b_stored) / math.sqrt(k)
    act_mc = activation_memory_config(placement, a_stored, dtype, device, extras)
    w_mc = weight_memory_config(placement, b_stored, device, extras)
    ttnn_A = create_ttnn_input_tensor(A, device, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=act_mc)
    ttnn_B = create_ttnn_input_tensor(B, device, dtype=weight_dtype, layout=ttnn.TILE_LAYOUT, memory_config=w_mc)
    if poison_padding:
        # Tile padding may hold anything; it must never reach the output (stock fills it with -42).
        ttnn_A = ttnn.fill_implicit_tile_padding(ttnn_A, -42.0)
        ttnn_B = ttnn.fill_implicit_tile_padding(ttnn_B, -42.0)
        expected = torch_reference(
            ttnn.to_torch(ttnn_A).float(),
            ttnn.to_torch(ttnn_B).float(),
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            activation=activation,
        )
    else:
        expected = torch_reference(
            quantize(A, dtype),
            quantize(B, weight_dtype),
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            activation=activation,
        )
    final_dtype = out_dtype if out_dtype is not None else dtype
    out_mc, want_mc = output_memory_config(placement, act_mc, list(expected.shape), final_dtype, device, extras)
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity, fp32_dest_acc_en=fp32_dest_acc_en, math_approx_mode=math_approx_mode
    )
    try:
        out = g1_matmul(
            ttnn_A,
            ttnn_B,
            transpose_a=transpose_a,
            transpose_b=transpose_b,
            memory_config=out_mc,
            dtype=out_dtype,
            activation=activation,
            compute_kernel_config=cfg,
        )
    except NotImplementedError as exc:
        if phase0:
            raise AssertionError(f"Phase 0 SUPPORTED cell refused: {exc}") from exc
        pytest.xfail(f"outside g1_matmul's current SUPPORTED: {exc}")
    check_placement(out, want_mc)
    check_output(
        out,
        expected,
        shape=list(expected.shape),
        dtype=final_dtype,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=_tolerance(final_dtype, fp32_dest_acc_en, fidelity),
    )
    return out


# ---------------------------------------------------------------------------------------------------------------
# Phase 0: interleaved shapes x precision cells (regime-pinned shapes hold on any grid >= 4x4)
# ---------------------------------------------------------------------------------------------------------------

INTERLEAVED_SHAPES = [
    ((1, 32, 32), (32, 32)),  # single tile
    ((1, 1, 512, 1024), (1024, 1024)),  # multi-tile, 2-D grid (grid_m' > 1, grid_n' > 1)
    ((32, 2048), (2048, 1536)),  # M = 32: 1-D N split (grid_m' = 1), rank 2
    ((1, 64, 8192), (8192, 256)),  # deep K: multi-K-block walk, ragged last K-block under 16-bit DEST
    ((2, 3, 64, 128), (128, 96)),  # multi-batch A, single 2-D B (batch folds into M), non-square
    ((4, 64, 128), (4, 128, 64)),  # batched B (R1d)
    ((3, 50, 128), (128, 256)),  # m_non_aligned: each image tile-padded on its own
]

PRECISION_CELLS = [
    # (A dtype, B dtype, fp32_dest_acc_en)
    (BF16, BF16, True),
    (BF8, BF8, False),
    (FP32, BF16, True),
    (BF16, BF4, True),
]


@pytest.mark.parametrize("cell", PRECISION_CELLS, ids=lambda c: f"{c[0]}-{c[1]}-acc{int(c[2])}")
@pytest.mark.parametrize("shapes", INTERLEAVED_SHAPES, ids=_id)
def test_interleaved(device, shapes, cell):
    dtype, weight_dtype, acc = cell
    _run(device, *shapes, dtype=dtype, weight_dtype=weight_dtype, fp32_dest_acc_en=acc)


@pytest.mark.parametrize(
    "buffers", [("l1", None, None), (None, "l1", None), (None, None, "l1")], ids=["A_L1", "B_L1", "out_L1"]
)
def test_interleaved_l1_buffers(device, buffers):
    """Interleaved tensors may live in L1; the address generators handle both buffers."""
    act, weight, out = buffers
    extras = {"act_buffer": act, "weight_buffer": weight, "out_buffer": out}
    _run(device, (1, 256, 512), (512, 384), extras=extras)


@pytest.mark.parametrize("out_dtype", [BF16, BF8, FP32], ids=["bf16", "bf8b", "fp32"])
@pytest.mark.parametrize("dtype", [BF16, BF8], ids=["A_bf16", "A_bf8b"])
def test_output_dtype(device, dtype, out_dtype):
    _run(device, (1, 128, 512), (512, 256), dtype=dtype, weight_dtype=dtype, out_dtype=out_dtype)


SHARDED_CASES = [
    ("height_sharded", ((1, 1, 2048, 256), (256, 512))),
    ("height_sharded", ((3, 16, 128, 64), (3, 16, 64, 64))),  # batched B on a height-sharded A
    ("block_sharded", ((1, 1, 2048, 256), (256, 512))),
    ("block_sharded", ((1, 384, 1536), (1536, 1024))),
    ("dram_sharded", ((1, 2048), (2048, 1536))),  # decode-like
    ("dram_sharded", ((1, 1, 32, 512), (512, 4096))),
]


@pytest.mark.parametrize("cell", [(BF16, BF16, True), (BF8, BF8, False)], ids=["bf16", "bf8b"])
@pytest.mark.parametrize("placement,shapes", SHARDED_CASES, ids=[f"{p}-{_id(s)}" for p, s in SHARDED_CASES])
def test_sharded_follows_a(device, placement, shapes, cell):
    """The output follows A's placement (height / block sharded: A's cores, A's shard height; dram_sharded:
    L1 width-sharded with no shard spec, the op picks it)."""
    dtype, weight_dtype, acc = cell
    _run(device, *shapes, dtype=dtype, weight_dtype=weight_dtype, fp32_dest_acc_en=acc, placement=placement)


def test_bf4b_weight_dram_sharded(device):
    _run(device, (1, 1, 32, 1024), (1024, 2048), dtype=BF16, weight_dtype=BF4, placement="dram_sharded")


# ---------------------------------------------------------------------------------------------------------------
# Phase 0: the Panoptic-DeepLab model calls (bilinear upsample x4), at the model's own config
# ---------------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,shapes,dtype,fidelity,extras",
    [
        # W pass: img (1, 32, 128, 256) @ Mw (1, 1, 256, 1024): single B, A and the output in L1.
        ("w_pass", ((1, 32, 128, 256), (1, 1, 256, 1024)), BF8, LOFI, {"act_buffer": "l1", "out_buffer": "l1"}),
        # H pass: MhT (1, 32, 512, 128) @ Y_width (1, 32, 128, 1024): batched B in L1, A and output in DRAM.
        ("h_pass", ((1, 32, 512, 128), (1, 32, 128, 1024)), BF8, LOFI, {"weight_buffer": "l1"}),
        # test_tt_upsample.py variants: bf16 at HiFi2; 19 channels.
        ("w_pass_bf16", ((1, 32, 128, 256), (1, 1, 256, 1024)), BF16, HIFI2, {}),
        ("h_pass_19ch", ((1, 19, 512, 128), (1, 19, 128, 1024)), BF8, LOFI, {}),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_pdl_upsample(device, name, shapes, dtype, fidelity, extras):
    _run(
        device,
        *shapes,
        dtype=dtype,
        weight_dtype=dtype,
        fp32_dest_acc_en=False,
        fidelity=fidelity,
        math_approx_mode=True,
        extras=extras,
    )


def test_repeated_calls_bit_identical(device):
    """No timing-dependent accumulation: repeated calls give bit-identical output."""
    torch.manual_seed(42)
    A = torch.randn(1, 64, 8192)
    B = torch.randn(8192, 256) / math.sqrt(8192)
    ttnn_A = create_ttnn_input_tensor(A, device, dtype=BF16, layout=ttnn.TILE_LAYOUT)
    ttnn_B = create_ttnn_input_tensor(B, device, dtype=BF16, layout=ttnn.TILE_LAYOUT)
    first = ttnn.to_torch(g1_matmul(ttnn_A, ttnn_B))
    for i in range(5):
        assert torch.equal(ttnn.to_torch(g1_matmul(ttnn_A, ttnn_B)), first), f"call {i + 1} differs"


# ---------------------------------------------------------------------------------------------------------------
# Phase 0: contract checks (ValueError) and support refusals (NotImplementedError)
# ---------------------------------------------------------------------------------------------------------------


def _dev(t, device, dtype=BF16, layout=ttnn.TILE_LAYOUT):
    return create_ttnn_input_tensor(t, device, dtype=dtype, layout=layout)


def test_contract_k_mismatch(device, expect_error):
    a, b = _dev(torch.randn(1, 64, 128), device), _dev(torch.randn(96, 64), device)
    with expect_error(ValueError, ".*"):
        g1_matmul(a, b)
    # K is checked after the transposes: op_b(B) = (64, 96)^T has K = 96 != 128.
    with expect_error(ValueError, ".*"):
        g1_matmul(a, _dev(torch.randn(64, 96), device), transpose_b=True)


def test_contract_batch_rule(device, expect_error):
    # Leading dims fit none of single / batched / batched_shared_a.
    a, b = _dev(torch.randn(2, 64, 128), device), _dev(torch.randn(3, 128, 64), device)
    with expect_error(ValueError, ".*"):
        g1_matmul(a, b)


def test_contract_fused_activation_program_config(device, expect_error):
    class _ProgramConfig:  # stands in for a stock program config whose fused_activation is set
        fused_activation = "relu"

    a, b = _dev(torch.randn(1, 64, 128), device), _dev(torch.randn(128, 64), device)
    with expect_error(ValueError, ".*"):
        g1_matmul(a, b, program_config=_ProgramConfig())


def test_contract_activation_type(device, expect_error):
    a, b = _dev(torch.randn(1, 64, 128), device), _dev(torch.randn(128, 64), device)
    with expect_error(ValueError, ".*"):
        g1_matmul(a, b, activation=1)


def test_contract_rank0(device, expect_error):
    try:
        scalar = ttnn.from_torch(torch.tensor(1.0), dtype=BF16)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"ttnn cannot build a rank-0 tensor here: {exc}")
    b = _dev(torch.randn(32, 32), device)
    with expect_error(ValueError, ".*"):
        g1_matmul(scalar, b)


def test_refusal_vector_operand(device, expect_error):
    """Stock's 1-D vector forms are outside TARGET: a support refusal, not a contract error."""
    b = _dev(torch.randn(64, 32), device)
    try:
        vec = _dev(torch.randn(64), device)
    except Exception:  # noqa: BLE001
        vec = _dev(torch.randn(64), device, layout=ttnn.ROW_MAJOR_LAYOUT)
    with expect_error(NotImplementedError, ".*"):
        g1_matmul(vec, b)


def test_refusal_row_major(device, expect_error):
    a = _dev(torch.randn(1, 64, 128), device, layout=ttnn.ROW_MAJOR_LAYOUT)
    b = _dev(torch.randn(128, 64), device)
    with expect_error(NotImplementedError, ".*"):
        g1_matmul(a, b)


def test_refusal_activation_outside_target(device, expect_error):
    a, b = _dev(torch.randn(1, 64, 128), device), _dev(torch.randn(128, 64), device)
    with expect_error(NotImplementedError, ".*"):
        g1_matmul(a, b, activation="relu6")


def test_accepts_ignored_kwargs(device):
    """program_config without a fused activation and core_grid are accepted and never read."""

    class _ProgramConfig:
        fused_activation = None

    torch.manual_seed(42)
    A, B = torch.randn(1, 64, 128), torch.randn(128, 64) / math.sqrt(128)
    out = g1_matmul(
        _dev(A, device), _dev(B, device), program_config=_ProgramConfig(), core_grid=ttnn.CoreGrid(y=1, x=1)
    )
    check_output(
        out,
        torch_reference(quantize(A, BF16), quantize(B, BF16)),
        shape=[1, 64, 64],
        dtype=BF16,
        expected_layout=ttnn.TILE_LAYOUT,
        tolerance=_tolerance(BF16, True, HIFI4),
    )
    assert out.memory_config().buffer_type == ttnn.BufferType.DRAM  # memory_config None: DRAM interleaved


# ---------------------------------------------------------------------------------------------------------------
# TARGET (refinements): xfail while refused, must pass once supported
# ---------------------------------------------------------------------------------------------------------------

TRANSPOSE_CASES = [
    (((1, 256, 512), (512, 384)), True, False),
    (((1, 256, 512), (512, 384)), False, True),
    (((2, 4, 64, 128), (2, 4, 128, 96)), True, True),  # batched B, both transposed
    (((1, 50, 96), (96, 70)), False, True),  # m and n non-aligned under transpose_b
]


@pytest.mark.parametrize("cell", [(BF16, BF16, True), (BF8, BF8, False)], ids=["bf16", "bf8b"])
@pytest.mark.parametrize(
    "shapes,ta,tb", TRANSPOSE_CASES, ids=[f"{_id(s)}-ta{int(a)}-tb{int(b)}" for s, a, b in TRANSPOSE_CASES]
)
def test_transposes(device, shapes, ta, tb, cell):
    dtype, weight_dtype, acc = cell
    _run(
        device,
        *shapes,
        dtype=dtype,
        weight_dtype=weight_dtype,
        fp32_dest_acc_en=acc,
        transpose_a=ta,
        transpose_b=tb,
        phase0=False,
    )


@pytest.mark.parametrize("placement", ["interleaved", "height_sharded"])
@pytest.mark.parametrize("activation", ["relu", "silu", "gelu"])
def test_activation(device, activation, placement):
    _run(device, (1, 1, 256, 512), (512, 512), activation=activation, placement=placement, phase0=False)


def test_activation_bf8b_output(device):
    """`dtype` sets the packed format of the activated result (call pattern from the API)."""
    _run(device, (1, 128, 256), (256, 256), activation="gelu", out_dtype=BF8, phase0=False)


SHARED_A_CASES = [
    ((1, 1, 256, 512), (1, 3, 512, 64)),
    ((1, 1, 64, 128), (1, 4, 128, 256)),
    ((1, 64, 96), (5, 96, 128)),  # rank 3
]


@pytest.mark.parametrize("shapes", SHARED_A_CASES, ids=_id)
def test_batched_shared_a(device, shapes):
    """A's leading dims all 1, B batched: one A for every batch of B; the output takes B's leading dims."""
    _run(device, *shapes, phase0=False)


NON_ALIGNED_CASES = [
    (((1, 64, 100), (100, 128)), False, False),  # k_non_aligned: 4 valid K lanes in the last tile
    (((1, 64, 100), (100, 64)), True, False),  # K padding in the last tile's ROWS (transpose_a)
    (((1, 128, 256), (256, 100)), False, False),  # n_non_aligned
    (((2, 50, 70), (70, 90)), False, False),  # every dim ragged
]


@pytest.mark.parametrize("dtype", [BF16, BF8], ids=["bf16", "bf8b"])
@pytest.mark.parametrize(
    "shapes,ta,tb", NON_ALIGNED_CASES, ids=[f"{_id(s)}-ta{int(a)}-tb{int(b)}" for s, a, b in NON_ALIGNED_CASES]
)
def test_non_aligned_poisoned_padding(device, shapes, ta, tb, dtype):
    """Tile padding filled with -42 must not reach the output."""
    _run(
        device,
        *shapes,
        dtype=dtype,
        weight_dtype=dtype,
        transpose_a=ta,
        transpose_b=tb,
        phase0=False,
        poison_padding=True,
    )


@pytest.mark.parametrize("dtype", [BF16, FP32], ids=["A_bf16", "A_fp32"])
def test_weight_float32(device, dtype):
    _run(device, (1, 128, 512), (512, 256), dtype=dtype, weight_dtype=FP32, phase0=False)


WIDTH_SHARDED_CASES = [
    ((1, 1, 64, 1024), (1024, 512)),
    ((1, 1, 2048, 256), (256, 512)),  # tall M
    ((3, 16, 128, 64), (3, 16, 64, 64)),  # batched B
]


@pytest.mark.parametrize("shapes", WIDTH_SHARDED_CASES, ids=_id)
def test_width_sharded(device, shapes):
    """A L1 width-sharded (K over cores), B interleaved, output L1 width-sharded on a spec the op picks."""
    _run(device, *shapes, placement="width_sharded", phase0=False)


OUTPUT_PLACEMENT_CASES = [
    # (placement, shapes, out_memory, activation): see feature_spec.FEATURE_CASES for the meaning of out_memory.
    ("height_sharded", ((1, 1, 2048, 256), (256, 512)), "default", None),  # sharded A, None -> DRAM interleaved
    ("block_sharded", ((1, 1, 2048, 256), (256, 512)), "l1", None),  # sharded A -> L1 interleaved
    ("dram_sharded", ((1, 2048), (2048, 1536)), "default", None),  # dram_sharded, None -> DRAM interleaved
    ("interleaved", ((32, 1024), (1024, 1024)), ("width_sharded", None, None), "silu"),  # op picks the spec
    ("interleaved", ((1, 1, 256, 32), (1, 1, 32, 32)), ("height_sharded", [32, 32], (8, 1)), None),
    ("interleaved", ((1, 128, 32), (1, 32, 128)), ("block_sharded", [128, 128], (1, 1)), None),
    ("interleaved", ((1, 1, 32, 32), (1, 1, 32, 256)), ("width_sharded", [32, 32], (8, 1)), None),
    ("interleaved", ((1, 1, 512, 256), (256, 512)), ("height_sharded", None, None), None),  # op picks the spec
    # Refinement 2: explicit specs that differ from the regime's own -> the routed sink through the sharded accessor.
    ("dram_sharded", ((1, 2048), (2048, 1536)), ("width_sharded", [32, 192], (8, 1)), None),  # not R4's bank spec
    ("height_sharded", ((1, 1, 2048, 256), (256, 512)), ("height_sharded", [256, 512], (8, 1)), None),  # not A's grid
]


@pytest.mark.parametrize(
    "placement,shapes,out_memory,activation",
    OUTPUT_PLACEMENT_CASES,
    ids=[
        f"{p}-{_id(s)}-{o if isinstance(o, str) else o[0] + ('_spec' if o[1] else '')}"
        for p, s, o, _ in OUTPUT_PLACEMENT_CASES
    ],
)
def test_output_placement(device, placement, shapes, out_memory, activation):
    """memory_config decides the output placement exactly, whatever A's placement."""
    _run(device, *shapes, placement=placement, activation=activation, extras={"out_memory": out_memory}, phase0=False)
