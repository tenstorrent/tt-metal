# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""One a for a batch of b and torch's two-sided broadcast, row-major operands, and the activation gelu_tanh.

- broadcast: the reader's per-dimension image map (`image_map`) on every pattern (a's stride 0, both operands
  broadcasting along different dimensions, dimensions that merge), also beside a transposed operand, a K split
  and several NEOs;
- row-major operands: tiles gathered from the operands' rows on aligned and ragged M, K and N, a batch, a
  broadcast, float32, the transposes, several NEOs, rounds and K-chunks; the result row-major; a block-format
  result refused, operands in two layouts refused;
- gelu_tanh: computed by the op itself, at the activation's PCC limit, with both accumulators, on a range of
  values reaching the function's tails;
- the row-major path in one device session after another program and before one of tt-metal's own.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    ACTIVATIONS,
    HIFI4,
    HIFI4_FP32,
    TORCH_DTYPE,
    allocate,
    check,
    put,
    read,
    reference,
    run_program,
)
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import (
    STAGE_NONE,
    STAGE_TILIZE,
    STAGE_TRANSPOSE,
    blocking,
    image_map,
)


def _operands(device, a_shape, b_shape, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, seed=0, scale=1.0):
    """Two standard-normal operands drawn in float32 (a scaled by `scale`) and rounded to `dtype`, in `layout`."""
    torch.manual_seed(seed)
    ta = (torch.randn(a_shape) * scale).to(TORCH_DTYPE[dtype])
    tb = torch.randn(b_shape).to(TORCH_DTYPE[dtype])
    return ta, tb, put(ta, device, dtype, layout=layout), put(tb, device, dtype, layout=layout)


# --- the image map ----------------------------------------------------------------------------------------------


def test_image_map():
    assert image_map((2, 4), (2, 4)) == [(8, 1, 1)]  # a batch of pairs: one dimension
    assert image_map((1, 1), (2, 4)) == [(8, 0, 1)]  # one a for a batch of b
    assert image_map((2, 1), (1, 3)) == [(3, 0, 1), (2, 1, 0)]  # two-sided
    assert image_map((2, 1, 1), (3, 1)) == [(3, 0, 1), (2, 1, 0)]  # ranks differ, ones dropped
    assert image_map((1, 1, 1), (2, 3, 4)) == [(24, 0, 1)]
    assert image_map((2, 3, 1), (1, 3, 5)) == [(5, 0, 1), (3, 1, 5), (2, 3, 0)]


# --- broadcast ----------------------------------------------------------------------------------------------------

BROADCASTS = {
    "a_one_matrix_rank5": ((1, 1, 1, 128, 512), (2, 3, 4, 512, 64)),
    "a_rank6": ((1, 1, 1, 1, 64, 512), (2, 3, 4, 5, 512, 128)),
    "a_rank4": ((1, 1, 256, 512), (1, 3, 512, 64)),
    "a_rank3": ((1, 64, 768), (5, 768, 192)),
    "a_matrix_b_batch": ((32, 64), (2, 4, 64, 32)),
    "both": ((2, 1, 32, 64), (1, 3, 64, 32)),
    "both_ragged": ((4, 1, 17, 64), (1, 2, 64, 50)),
    "both_rank5": ((2, 1, 1, 32, 64), (3, 1, 64, 32)),
    "both_three_dims": ((2, 3, 1, 32, 64), (1, 3, 5, 64, 32)),
}


@pytest.mark.parametrize("case", sorted(BROADCASTS))
def test_broadcast(device, case):
    a_shape, b_shape = BROADCASTS[case]
    ta, tb, a, b = _operands(device, a_shape, b_shape)
    got = read(matmul(a, b, compute_kernel_config=HIFI4))
    check(got, reference(ta, tb))


@pytest.mark.parametrize("transpose_a,transpose_b", [(True, False), (False, True), (True, True)])
def test_broadcast_transposed(device, transpose_a, transpose_b):
    a_shape = (2, 1, 32, 64) if transpose_a else (2, 1, 64, 32)  # M 64, K 32
    b_shape = (1, 3, 96, 32) if transpose_b else (1, 3, 32, 96)  # N 96
    ta, tb, a, b = _operands(device, a_shape, b_shape)
    got = read(matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b, compute_kernel_config=HIFI4))
    check(got, reference(ta, tb, transpose_a, transpose_b))


@pytest.mark.parametrize(
    "knobs",
    [dict(threads=(2, 2, 2), sub_block=(1, 1)), dict(k_split=2, sub_block=(1, 1)), dict(shared=True)],
    ids=["neos", "k_split", "shared"],
)
def test_broadcast_paths(device, knobs):
    ta, tb, a, b = _operands(device, (1, 1, 64, 256), (2, 3, 256, 64))
    out = allocate(device, [2, 3, 64, 64])
    got = read(run_program(a, b, out, **knobs))
    check(got, reference(ta, tb))


# --- row-major operands -----------------------------------------------------------------------------------------

LAYOUT_SHAPES = {
    "32x64x32": ((1, 1, 32, 64), (1, 1, 64, 32)),
    "k50": ((1, 1, 32, 50), (1, 1, 50, 64)),
    "m17": ((1, 1, 17, 64), (1, 1, 64, 32)),
    "mkn_ragged": ((1, 1, 48, 48), (1, 1, 48, 80)),
    "batched": ((2, 4, 32, 64), (2, 4, 64, 32)),
    "broadcast_b": ((4, 1, 64, 128), (1, 1, 128, 64)),
    "rank3_broadcast_b": ((4, 32, 64), (1, 64, 32)),
    "rank2": ((128, 512), (512, 128)),
    "k17_rank2": ((32, 17), (17, 64)),
    "broadcast_both": ((2, 1, 17, 64), (1, 3, 64, 50)),
}


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("case", sorted(LAYOUT_SHAPES))
def test_matmul_layout_matrix(device, case, dtype):
    """Row-major operands give a row-major result; tile-layout ones a tile-layout result."""
    a_shape, b_shape = LAYOUT_SHAPES[case]
    config = HIFI4_FP32 if dtype == ttnn.float32 else HIFI4
    for layout in (ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT):
        ta, tb, a, b = _operands(device, a_shape, b_shape, layout=layout, dtype=dtype)
        out = matmul(a, b, compute_kernel_config=config)
        assert out.layout == layout
        check(read(out), reference(ta, tb), 0.999 if dtype == ttnn.float32 else 0.998)


@pytest.mark.parametrize("transpose_a,transpose_b", [(True, False), (False, True)])
def test_row_major_transposed(device, transpose_a, transpose_b):
    a_shape = (1, 1, 50, 17) if transpose_a else (1, 1, 17, 50)
    b_shape = (1, 1, 47, 50) if transpose_b else (1, 1, 50, 47)
    ta, tb, a, b = _operands(device, a_shape, b_shape, layout=ttnn.ROW_MAJOR_LAYOUT)
    out = matmul(a, b, transpose_a=transpose_a, transpose_b=transpose_b, compute_kernel_config=HIFI4)
    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    check(read(out), reference(ta, tb, transpose_a, transpose_b))


@pytest.mark.parametrize(
    "knobs",
    [
        dict(threads=(4, 4, 2), sub_block=(1, 2), k_block_tiles=2),
        dict(threads=(2, 2, 2), sub_block=(2, 1), k_block_tiles=4, max_clusters=1),
        dict(threads=(1, 1, 1), sub_block=(2, 2), k_block_tiles=1, max_clusters=2),
        dict(threads=(1, 1, 1), sub_block=(1, 2), k_split=2),
        dict(threads=(4, 4, 2), sub_block=(1, 1), k_split=4, k_block_tiles=1),
    ],
    ids=["4neos", "2neos_rounds", "1neo_chunks", "ksplit2", "ksplit4_4neos"],
)
@pytest.mark.parametrize("tilize", [True, False], ids=["tilized", "gathered"])
def test_row_major_paths(device, knobs, tilize):
    """Both row-major paths on ragged M, K and N: rows tilized on the NEOs (the default) and the reader's face-row
    gather (the path of a transposed operand)."""
    ta, tb, a, b = _operands(device, (1, 1, 100, 250), (1, 1, 250, 120), layout=ttnn.ROW_MAJOR_LAYOUT)
    out = allocate(device, [1, 1, 100, 120], layout=ttnn.ROW_MAJOR_LAYOUT)
    if "k_split" in knobs and not tilize:
        pytest.skip("a K split is built on the tilized row path, not on the gather")
    got = read(run_program(a, b, out, row_major_tilize=tilize, **knobs))
    check(got, reference(ta, tb))


@pytest.mark.parametrize(
    "transpose_a,transpose_b,expected",
    [
        (False, False, (STAGE_TILIZE, STAGE_TILIZE)),
        (True, False, (STAGE_TRANSPOSE, STAGE_TILIZE)),
        (False, True, (STAGE_TILIZE, STAGE_NONE)),
    ],
    ids=["as_stored", "transpose_a", "transpose_b"],
)
def test_row_major_stage_modes(device, transpose_a, transpose_b, expected):
    """Which ring the NEO tilizes: a row-major operand of a matrix product read as stored; a transposed one keeps
    the reader's gather (and transpose_a its staged transpose)."""
    _, _, a, b = _operands(device, (1, 1, 64, 96), (1, 1, 96, 64), layout=ttnn.ROW_MAJOR_LAYOUT)
    out = allocate(device, [1, 1, 64, 64], layout=ttnn.ROW_MAJOR_LAYOUT)
    k = blocking(a, b, out, False, transpose_a=transpose_a, transpose_b=transpose_b)
    assert (k["stage_in0"], k["stage_in1"]) == expected
    assert blocking(a, b, out, False, row_major_tilize=False)["stage_in0"] == STAGE_NONE


def test_row_major_rejections(device, expect_error):
    _, _, a, b = _operands(device, (1, 1, 32, 64), (1, 1, 64, 128), layout=ttnn.ROW_MAJOR_LAYOUT)
    # A row-major result cannot be a block format.
    with expect_error(ValueError, "row-major operands give a row-major result, which cannot be"):
        matmul(a, b, dtype=ttnn.mxint8)
    # One operand row-major, the other in tile layout.
    _, _, _, b_tile = _operands(device, (1, 1, 32, 64), (1, 1, 64, 128))
    with expect_error(ValueError, "operands in two layouts"):
        matmul(a, b_tile)


def test_row_major_shares_a_device_session(device):
    """After another program (a tiled product) and before one of tt-metal's own (to_layout of the result)."""
    ta, tb, a, b = _operands(device, (1, 1, 64, 64), (1, 1, 64, 128), layout=ttnn.ROW_MAJOR_LAYOUT)
    expected = reference(ta, tb)
    tiled_a, tiled_b = ttnn.to_layout(a, ttnn.TILE_LAYOUT), ttnn.to_layout(b, ttnn.TILE_LAYOUT)
    check(read(matmul(tiled_a, tiled_b, compute_kernel_config=HIFI4)), expected)
    out = matmul(a, b, compute_kernel_config=HIFI4)
    check(read(ttnn.to_layout(out, ttnn.TILE_LAYOUT)), expected)
    check(read(matmul(tiled_a, tiled_b, compute_kernel_config=HIFI4)), expected)


# --- gelu_tanh ----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("config", [HIFI4, HIFI4_FP32], ids=["dest16", "dest32"])
@pytest.mark.parametrize("scale", [1.0, 0.1], ids=["wide", "near_zero"])
def test_gelu_tanh(device, config, scale):
    ta, tb, a, b = _operands(device, (1, 1, 64, 64), (1, 1, 64, 128), scale=scale)
    got = read(matmul(a, b, activation="gelu_tanh", compute_kernel_config=config))
    function, pcc = ACTIVATIONS["gelu_tanh"]
    check(got, reference(ta, tb, activation="gelu_tanh"), pcc)
    # The function itself, not only its correlation: on the device's own product (the sum DEST holds, rounded once),
    # within a bfloat16 rounding of torch's gelu_tanh of it, tails included.
    product = ttnn.to_torch(matmul(a, b, compute_kernel_config=config)).double()
    own = function(product).float()
    assert torch.allclose(got, own, rtol=1e-2, atol=1e-3), (got - own).abs().max()
