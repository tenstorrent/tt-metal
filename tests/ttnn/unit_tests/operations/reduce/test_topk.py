# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from tt_py_test_utils_common.topk_test_utils import TEST_PADDING_VALUE, UINT16_MAX, run_topk_test

import math

import pytest

pytestmark = pytest.mark.use_module_device

import torch
import ttnn
from tests.ttnn.utils_for_testing import assert_equal, assert_numeric_metrics, merge_gate_subset

# Smallest tile-aligned width whose indices need 32 bits: 65536 still fits (largest index 65535).
W_NEEDS_UINT32 = UINT16_MAX + 1 + 32


@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat16,
        ttnn.bfloat8_b,
        ttnn.float32,
    ),
    ids=[
        "BFLOAT16_B",
        "BFLOAT8_B",
        "FLOAT32",
    ],
)
@pytest.mark.parametrize(
    "N, C, H, W, dim, k",
    (
        (1, 1, 32, 8192, 3, 50),
        (1, 1, 64, 64, 2, 32),
        (1, 1, 32, 32 * 512, 3, 32),
        (1, 1, 64, 64, 2, 64),
        (1, 2048, 1, 64, 1, 32),
        (1, 1, 32, 64, 3, 2),
        (1, 1, 32, 64, 3, 4),
        (1, 1, 32, 8192, 3, 6),
        (1, 2048, 1, 64, 1, 8),
        # Kt = 94 output tiles, Wt = 97: fills the whole insertion cascade, then merges the last
        # three tiles in steady state. The wide k=3000 shapes are in the reduction nightly.
        (1, 1, 32, 3100, 3, 3000),
        (1, 1, 32, 18992, 3, 32),
        (1, 1, 32, 10000, 3, 32),
        (1, 1, 32, 64128, 3, 32),
        (1, 1, 65 * 32, 32 * 3, 3, 32),
        (1, 10, 32, 512, 2, 32),
        (5, 9, 96, 1024, 2, 32),
        (5, 9, 1024, 96, 3, 32),
        (3, 2, 160, 960, 2, 32),
        (8, 16, 18, 20, 3, 18),
    ),
)
@pytest.mark.parametrize(
    "sorted",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "largest",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "sub_core_grids",
    [
        None,
    ],
)
def test_topk(N, C, H, W, dim, k, dtype, sorted, largest, device, sub_core_grids):
    run_topk_test(N, C, H, W, k, dtype, dim, sorted, largest, device, sub_core_grids)


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat16,),
    ids=[
        "BFLOAT16_B",
    ],
)
@pytest.mark.parametrize(
    "N, C, H, W, dim, k",
    ((1, 1, 32, 16 * 1024, 3, 32), (8, 16, 18, 22, 3, 22)),
)
@pytest.mark.parametrize(
    "sorted",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "largest",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "pass_indices_tensor",
    [
        True,
    ],
)
@pytest.mark.parametrize(
    "sub_core_grids",
    [
        ttnn.CoreRangeSet(
            [
                ttnn.CoreRange(
                    ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 7)
                ),  # Note: for TG llama we use 1,0 to 3,9 but this requires TGs (non-harvested) and "dispatch_core_axis": ttnn.DispatchCoreAxis.COL
            ]
        ),
    ],
)
def test_topk_sub_core_grids(N, C, H, W, dim, k, dtype, sorted, largest, device, sub_core_grids, pass_indices_tensor):
    if dim == 0 or dim == 1:
        # As of now, when we try to get top-k for dim = 0 or 1, we get following error from transpose_op.cpp's validate():
        # input_tensor.get_dtype() == DataType::BFLOAT16 || input_tensor.get_dtype() == DataType::FLOAT32
        # this is because, transpose.cpp always typecasts bf8 to bf16
        # and when dim = 0 or 1, transpose converts it into TransposeOpDim::HC & this dim doesnt support bf16 or fp32
        pytest.skip()
    run_topk_test(N, C, H, W, k, dtype, dim, sorted, largest, device, sub_core_grids, pass_indices_tensor)


# W=20 and W=32 also get a whole pad tile appended by the reader.
@pytest.mark.parametrize("W", [20, 32, 40, 1000])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_topk_padded_width_sentinel_ties(W, largest, dtype, device):
    """Rows with fewer than k values beyond the pad sentinel must not return indices into the padding."""
    k = min(32, W)
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    torch.manual_seed(0)
    torch_input = torch.full((1, 1, 32, W), float("-inf") if largest else float("inf"), dtype=torch_dtype)
    torch_input[..., :10] = torch.randn((1, 1, 32, 10), dtype=torch_dtype)
    ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True)
    values = ttnn.to_torch(ttnn_values)
    indices = ttnn.to_torch(ttnn_indices).to(torch.int64)
    assert bool((indices < W).all()), "index points into the padding"
    assert_equal(torch.topk(torch_input, k, dim=-1, largest=largest, sorted=True).values, values)
    assert_equal(values, torch.gather(torch_input, -1, indices))


# Reader padding: W <= 32 adds a pad tile, W % 32 != 0 fills the last tile, W = 64 needs neither.
@pytest.mark.parametrize(
    "shape, dim",
    [((1, 1, 32, W), -1) for W in (1, 31, 32, 33, 63, 64, 65)] + [((40, 64), 0), ((2, 40, 64), 1)],
    ids=["w1", "w31", "w32", "w33", "w63", "w64", "w65", "rank2_dim0", "rank3_dim1"],
)
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
def test_topk_reader_width_padding(shape, dim, largest, dtype, device):
    """Padding is pre-filled with a winning value, so an unfilled pad slot shows up; outputs must be k wide."""
    torch.manual_seed(0)
    k = min(5, shape[dim])
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    torch_input = torch.randn(shape, dtype=torch_dtype)
    ttnn_input = ttnn.from_torch(torch_input, dtype, layout=ttnn.Layout.TILE, device=device)
    ttnn_input = ttnn.fill_implicit_tile_padding(ttnn_input, 42 if largest else -42)

    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=dim, largest=largest, sorted=True)
    values = ttnn.to_torch(ttnn_values)
    indices = ttnn.to_torch(ttnn_indices).to(torch.int64)

    torch_values = torch.topk(torch_input, k, dim=dim, largest=largest, sorted=True).values
    assert list(values.shape) == list(torch_values.shape)
    assert list(indices.shape) == list(torch_values.shape)
    assert_equal(torch_values, values)
    assert_equal(values, torch.gather(torch_input, dim, indices))


def test_topk_new_k_on_cached_shape(device):
    """A new k on a cached shape returns exactly k columns, and repeating k=5 hits the program cache."""
    shape = [1, 1, 32, 100]

    def run(k, seed):
        torch.manual_seed(seed)
        torch_input = torch.randn(shape, dtype=torch.bfloat16)
        ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
        ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=True, sorted=True)
        values = ttnn.to_torch(ttnn_values)
        indices = ttnn.to_torch(ttnn_indices).to(torch.int64)
        assert list(values.shape) == shape[:-1] + [k]
        assert_equal(torch.topk(torch_input, k, dim=-1, largest=True, sorted=True).values, values)
        assert_equal(values, torch.gather(torch_input, -1, indices))

    run(k=5, seed=0)
    run(k=7, seed=1)
    entries = device.num_program_cache_entries()
    run(k=5, seed=2)
    assert device.num_program_cache_entries() == entries, "repeating k=5 on the same shape must hit the program cache"


@pytest.mark.parametrize(
    "dtype",
    (ttnn.bfloat16,),
    ids=[
        "BFLOAT16_B",
    ],
)
@pytest.mark.parametrize(
    "N, C, H, W, dim, k",
    (
        # Narrowest width needing 32-bit indices; the 151936 / 128256 vocab widths are in the reduction nightly.
        (1, 1, 32, W_NEEDS_UINT32, 3, 50),
        (1, 1, 16, 20, 3, 16),
    ),
)
@pytest.mark.parametrize(
    "sorted",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "largest",
    [
        True,
        False,
    ],
)
@pytest.mark.parametrize(
    "sub_core_grids",
    [
        None,
    ],
)
@pytest.mark.parametrize(
    "pass_indices_tensor",
    [
        True,
        False,
    ],
)
def test_topk_large_2d_shapes(N, C, H, W, dim, k, dtype, sorted, largest, device, sub_core_grids, pass_indices_tensor):
    if dim == 0 or dim == 1:
        pytest.skip()
    run_topk_test(N, C, H, W, k, dtype, dim, sorted, largest, device, sub_core_grids, pass_indices_tensor)


def run_topk_bfloat8_inf_test(N, C, H, W, k, dim, sub_core_grids, device):
    assert W % 32 == 0, "W must be a multiple of 32 to avoid the pad path"
    assert H >= 2, "H must be >= 2 to have both finite and all-inf rows"

    torch.manual_seed(2005)
    shape = [N, C, H, W]
    input_torch = torch.randn(shape, dtype=torch.bfloat16) * 0.9
    # Set all rows except the first to +inf to trigger the shared-exponent bug
    # on the intermediate transposed tiles.
    input_torch[:, :, 1:, :] = float("inf")

    pyt_values, _ = torch.topk(input_torch, k, dim=dim, largest=True, sorted=True)

    ttnn_input = ttnn.from_torch(input_torch, ttnn.bfloat8_b, layout=ttnn.Layout.TILE, device=device)
    ttnn_input = ttnn.fill_implicit_tile_padding(ttnn_input, TEST_PADDING_VALUE)
    ttnn_values, ttnn_indices = ttnn.topk(
        ttnn_input, k, dim=dim, largest=True, sorted=True, sub_core_grids=sub_core_grids
    )

    desired_shape = list(shape)
    desired_shape[dim] = k
    assert list(ttnn_values.shape) == desired_shape
    assert list(ttnn_indices.shape) == desired_shape

    ttnn_values_torch = ttnn.to_torch(ttnn_values)
    ttnn_indices_torch = ttnn.to_torch(ttnn_indices).to(torch.int64)

    # Only compare the finite (H=0) rows; the all-inf rows are uninteresting and
    # their exact ordering is undefined when all values are equal (+inf).
    pyt_values_finite = pyt_values[:, :, :1, :]
    ttnn_values_finite = ttnn_values_torch[:, :, :1, :]
    ttnn_gather_finite = torch.gather(input_torch, dim, ttnn_indices_torch)[:, :, :1, :]

    cosine = torch.nn.CosineSimilarity(dim=dim)
    cosine_sim = torch.mean(cosine(pyt_values_finite, ttnn_gather_finite))
    assert cosine_sim > 0.99, (
        f"Cosine similarity between bfloat8_b topk values and gather-from-indices "
        f"is {cosine_sim:.4f} (expected > 0.99).  "
        f"This is the bfp8 shared-exponent/inf regression."
    )

    # bfloat8_b has 2 mantissa bits, so the maximum relative quantization error per
    # value is 2^-2 = 25%.  Two quantization steps occur (input bf16→bfp8 and output
    # bf16→bfp8), but they are correlated so the combined worst-case stays near 25%.
    # rtol=0.1 is therefore stricter than the format's theoretical maximum, meaning it
    # catches genuine corruption (e.g. values becoming 0 due to the inf/shared-exponent
    # bug) while tolerating legitimate bfp8 rounding.
    # Cast to float32 first: pyt_values_finite is bfloat16 while ttnn_values_finite is
    # float32 (ttnn.to_torch upcasts bfloat8_b), and torch.allclose raises on dtype mismatch.
    assert torch.allclose(pyt_values_finite.float(), ttnn_values_finite.float(), rtol=0.1, atol=0.1), (
        f"bfloat8_b TopK values exceed 10 % relative error vs PyTorch reference:\n"
        f"  PyTorch:  {pyt_values_finite}\n"
        f"  TTNN:     {ttnn_values_finite}"
    )


@pytest.mark.parametrize(
    "N, C, H, W, dim, k, sub_core_grids",
    [
        (1, 1, 32, 256, 3, 32, None),
        (
            1,
            1,
            32,
            16 * 1024,
            3,
            32,
            ttnn.CoreRangeSet(
                [
                    ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 7)),
                ]
            ),
        ),
    ],
    ids=["single_core_bfp8_inf", "multi_core_bfp8_inf"],
)
def test_topk_bfloat8_with_inf(N, C, H, W, dim, k, sub_core_grids, device):
    """bfloat8_b TopK correctness when an entire H-row contains +inf values."""
    if dim == 0 or dim == 1:
        pytest.skip("dim=0/1 not supported for bfloat8_b (transpose path requires bfloat16 or float32)")
    run_topk_bfloat8_inf_test(N, C, H, W, k, dim, sub_core_grids, device)


@pytest.mark.parametrize(
    "torch_input_tensor_dtype, ttnn_input_tensor_dtype",
    [
        (torch.uint32, ttnn.uint32),
        (torch.int32, ttnn.int32),
    ],
)
def test_topk_input_dtypes_raise(torch_input_tensor_dtype, ttnn_input_tensor_dtype, device, expect_error):
    torch.manual_seed(0)
    shape = [1, 1, 32, 64]

    input_torch = torch.randint(0, 100, shape, dtype=torch_input_tensor_dtype)

    ttnn_input = ttnn.from_torch(input_torch, ttnn_input_tensor_dtype, layout=ttnn.Layout.TILE, device=device)

    with expect_error(RuntimeError, "Input tensor must be BFLOAT16, BFLOAT8_B, or FLOAT32"):
        ttnn.topk(ttnn_input, k=32, dim=-1, largest=True, sorted=True)


@pytest.mark.parametrize(
    "value_dtype, index_dtype",
    [
        (ttnn.float32, ttnn.uint16),
        (ttnn.uint32, ttnn.uint16),
        (ttnn.int32, ttnn.uint16),
        (ttnn.bfloat16, ttnn.float32),
        (ttnn.bfloat16, ttnn.bfloat16),
    ],
)
def test_topk_preallocated_dtype_raise(value_dtype, index_dtype, device, expect_error):
    torch.manual_seed(0)
    k = 32
    shape = [1, 1, 32, 64]
    output_shape = [1, 1, 32, k]

    input_torch = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(input_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Preallocated outputs must carry the topk output shape ([..., k]); allocating at the input shape would
    # trip the shape check in topk() before dtype validation is reached and defeat the purpose of this test.
    output_torch = torch.zeros(output_shape, dtype=torch.bfloat16)
    value_tensor = ttnn.from_torch(output_torch, value_dtype, layout=ttnn.Layout.TILE, device=device)
    index_tensor = ttnn.from_torch(output_torch, index_dtype, layout=ttnn.Layout.TILE, device=device)

    with expect_error(RuntimeError, "Preallocated"):
        ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, output_tensor=(value_tensor, index_tensor))


@pytest.mark.parametrize(
    "W, input_dtype, index_dtype, raises",
    [
        (64, ttnn.bfloat16, ttnn.uint16, False),
        (64, ttnn.bfloat16, ttnn.uint32, False),
        (UINT16_MAX + 1, ttnn.bfloat16, ttnn.uint32, False),
        (UINT16_MAX + 1, ttnn.bfloat16, ttnn.uint16, False),
        (W_NEEDS_UINT32, ttnn.bfloat16, ttnn.uint32, False),
        (W_NEEDS_UINT32, ttnn.bfloat16, ttnn.uint16, True),
        (64, ttnn.float32, ttnn.uint16, True),
    ],
    ids=["w64_u16", "w64_u32", "w65536_u32", "w65536_u16", "w65568_u32", "w65568_u16_raises", "fp32_u16_raises"],
)
def test_topk_preallocated_indices_width(W, input_dtype, index_dtype, raises, device, expect_error):
    # index_dtype is the preallocated output indices tensor. A 16-bit one on an input that needs
    # 32 bits is rejected; wider than needed is legal. fp32 needs 32 bits at any width.
    torch.manual_seed(0)
    k = 32
    shape = [1, 1, 32, W]
    torch_dtype = torch.float32 if input_dtype == ttnn.float32 else torch.bfloat16

    torch_input = torch.randn(shape, dtype=torch_dtype)
    ttnn_input = ttnn.from_torch(torch_input, input_dtype, layout=ttnn.Layout.TILE, device=device)
    value_tensor = ttnn.from_torch(
        torch.zeros([1, 1, 32, k], dtype=torch_dtype), input_dtype, layout=ttnn.Layout.TILE, device=device
    )
    index_tensor = ttnn.from_torch(
        torch.zeros([1, 1, 32, k], dtype=torch.int32), index_dtype, layout=ttnn.Layout.TILE, device=device
    )

    if raises:
        with expect_error(RuntimeError, "must be 32-bit"):
            ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, output_tensor=(value_tensor, index_tensor))
        return

    values, indices = ttnn.topk(
        ttnn_input, k=k, dim=-1, largest=True, sorted=True, output_tensor=(value_tensor, index_tensor)
    )

    assert indices.dtype == index_dtype
    gathered = torch.gather(torch_input, -1, ttnn.to_torch(indices).to(torch.int64))
    assert_equal(gathered, ttnn.to_torch(values))


def test_topk_fp32_input_with_uint16_indices_tensor_raise(device, expect_error):
    # fp32 input forces UINT32 index CBs; a UINT16 indices_tensor would silently produce wrong indices.
    torch.manual_seed(0)
    k = 32
    shape = [1, 1, 32, 8192]

    input_torch = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(input_torch, ttnn.float32, layout=ttnn.Layout.TILE, device=device)

    # Warm the cache with UINT32 indices first: the UINT16 call must still miss it (dtype is hashed) and raise.
    uint32_indices = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.int32), ttnn.uint32, layout=ttnn.Layout.TILE, device=device
    )
    ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, indices_tensor=uint32_indices)

    indices_torch = torch.zeros(shape, dtype=torch.uint16)
    indices_tensor = ttnn.from_torch(indices_torch, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    with expect_error(RuntimeError, "Optional indices tensor must be UINT32 when input tensor is FLOAT32"):
        ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, indices_tensor=indices_tensor)


def test_topk_stable_with_indices_tensor_raise(device, expect_error):
    # Stable tie-breaking against caller-supplied labels has no defined contract (the engines
    # disagree when labels are not monotonic in position); the prim rejects the combination.
    torch.manual_seed(0)
    k = 32
    shape = [1, 1, 32, 64]

    input_torch = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(input_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    indices_torch = torch.zeros(shape, dtype=torch.uint16)
    indices_tensor = ttnn.from_torch(indices_torch, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    with expect_error(RuntimeError, "does not support a custom indices_tensor"):
        ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, stable=True, indices_tensor=indices_tensor)


def test_topk_narrower_indices_tensor_raise(device, expect_error):
    # The indices are streamed with the input's page stride, so a narrower indices tensor is read at
    # the wrong pages and produces wrong indices rather than an error.
    torch.manual_seed(0)
    k = 32
    shape = [1, 1, 32, 8192]

    input_torch = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(input_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    indices_torch = torch.zeros([1, 1, 32, shape[3] // 2], dtype=torch.uint16)
    indices_tensor = ttnn.from_torch(indices_torch, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    with expect_error(RuntimeError, "Indices tensor has incorrect shape"):
        ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, indices_tensor=indices_tensor)


def test_topk_indices_tensor_on_non_last_dim_raise(device, expect_error):
    # The front end transposes the reduced dim to last and leaves the indices tensor alone, so the
    # indices are paged in the input's post-transpose layout and come back rounded to a tile.
    torch.manual_seed(0)
    k = 32
    shape = [1, 1, 8192, 32]

    input_torch = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(input_torch, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    indices_torch = torch.zeros(shape, dtype=torch.uint16)
    for i in range(shape[2]):
        indices_torch[:, :, i, :] = i
    indices_tensor = ttnn.from_torch(indices_torch, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    with expect_error(RuntimeError, "only supported for a reduction on the last dimension"):
        ttnn.topk(ttnn_input, k=k, dim=2, largest=True, sorted=True, indices_tensor=indices_tensor)


@pytest.mark.parametrize("W", (64, 16384), ids=["single_core", "multi_core"])
def test_topk_indices_tensor_payload_is_used(W, device):
    # Column i is labelled i + label_offset. A label below the offset means the payload was ignored;
    # subtracting it recovers the column, so a wrong column is caught too.
    # W=64 takes the single-core factory, W=16384 the multi-core one.
    torch.manual_seed(0)
    k = 32
    label_offset = 20000
    shape = [1, 1, 32, W]

    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    labels = (torch.arange(W, dtype=torch.int32) + label_offset).expand(shape)

    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    indices_tensor = ttnn.from_torch(labels, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=True, sorted=True, indices_tensor=indices_tensor)

    returned = ttnn.to_torch(ttnn_indices, dtype=torch.uint16).to(torch.int64)
    assert torch.all(returned >= label_offset), "indices_tensor was ignored; the op generated its own iota"
    # Each label must name the column whose value was selected.
    assert_equal(torch.gather(torch_input, -1, returned - label_offset), ttnn.to_torch(values))


@pytest.mark.parametrize("W", (64, 16384), ids=["single_core", "multi_core"])
@pytest.mark.parametrize("index_dtype", (ttnn.uint16, ttnn.uint32, ttnn.int32), ids=["uint16", "uint32", "int32"])
def test_topk_indices_tensor_dtype(W, index_dtype, device):
    torch.manual_seed(0)

    k = 32
    shape = [1, 1, 32, W]

    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    iota = torch.arange(W, dtype=torch.int32).expand(shape)

    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    indices_tensor = ttnn.from_torch(iota, index_dtype, layout=ttnn.Layout.TILE, device=device)

    values, indices = ttnn.topk(ttnn_input, k, dim=-1, indices_tensor=indices_tensor)

    assert indices.dtype == index_dtype
    indices = ttnn.to_torch(indices).to(torch.int64)

    # Indices are the iota, so gathering from the input must reproduce the returned values.
    assert_equal(torch.gather(torch_input, -1, indices), ttnn.to_torch(values))


def test_topk_indices_tensor_labels_above_uint16_max(device):
    k, W = 32, 16384
    offset = 100_000
    shape = [1, 1, 32, W]

    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    labels = (torch.arange(W, dtype=torch.int64) + offset).expand(shape)

    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    indices_tensor = ttnn.from_torch(labels, ttnn.uint32, layout=ttnn.Layout.TILE, device=device)

    values, indices = ttnn.topk(ttnn_input, k, dim=-1, indices_tensor=indices_tensor)
    indices = ttnn.to_torch(indices).to(torch.int64)

    assert torch.all(indices > UINT16_MAX), "labels were truncated to 16 bits"
    assert_equal(torch.gather(torch_input, -1, indices - offset), ttnn.to_torch(values))


@pytest.mark.parametrize("with_indices_tensor", (False, True), ids=("auto_indices", "uint16_indices_tensor"))
@pytest.mark.parametrize("placement", ("end", "spread"))
def test_topk_w65536_uint16_indices_are_exact(placement, with_indices_tensor, device):
    """A 65536-wide row has indices 0..65535, which fit 16 bits exactly, so the op returns UINT16
    indices and accepts a UINT16 indices_tensor. The top-k is planted at known columns -- the very
    last ones (index 65535 first) or spread across the row including 0 and 65535 -- and every
    returned index must be that column."""
    W, k = UINT16_MAX + 1, 32
    columns = (
        list(range(W - 1, W - 1 - k, -1))
        if placement == "end"
        else ([65535, 0, 32767, 65504, 1, 40000, 65534, 12345] + list(range(50000, 50024)))
    )
    torch.manual_seed(0)
    torch_input = torch.rand(1, 1, 32, W) * 0.5  # background in [0, 0.5)
    planted = torch.linspace(10.0, 1.0, k)  # distinct, descending, far above the background
    torch_input[..., columns] = planted
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    kwargs = {}
    if with_indices_tensor:
        kwargs["indices_tensor"] = ttnn.from_torch(
            torch.arange(W, dtype=torch.int32).repeat(1, 1, 32, 1), ttnn.uint16, layout=ttnn.Layout.TILE, device=device
        )
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k=k, dim=-1, largest=True, sorted=True, **kwargs)

    assert ttnn_indices.dtype == ttnn.uint16
    indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64) & 0xFFFF
    assert_equal(torch.tensor(columns).repeat(1, 1, 32, 1), indices)
    assert_equal(planted.to(torch.bfloat16).repeat(1, 1, 32, 1), ttnn.to_torch(ttnn_values))


@pytest.mark.parametrize("largest", (True, False))
@pytest.mark.parametrize("k", (32, 64))
@pytest.mark.parametrize("pattern", ("tie_saturation", "cascade_displacement"))
def test_topk_stable_w65536_uint16_ties(pattern, k, largest, device):
    """stable=True at W=65536: the indices fit 16 bits (largest 65535), so this width runs the
    comparator-stable UINT16 path rather than the rank-stamped 32-bit engine (W_NEEDS_UINT32 and
    above). Tie-heavy rows -- bulk +-0.5 with the k cut inside the dominant tie group, plus extreme
    spikes that include the last column, index 65535 -- must break ties by ascending original index
    exactly as torch-stable does, all the way to the maximum 16-bit index."""
    torch.manual_seed(11)
    W = UINT16_MAX + 1
    shape = [1, 1, 32, W]
    levels = torch.tensor([-0.5, 0.5], dtype=torch.bfloat16)
    input = levels[torch.randint(0, 2, shape)]
    if pattern == "tie_saturation":
        # 48 strided columns across the row, the first at index 0 and the last at index 65535.
        extreme_cols = torch.cat([torch.arange(47) * 1291, torch.tensor([W - 1])])
    else:
        # 48 strided columns clustered at the top of the row, starting at index 65535.
        extreme_cols = W - 1 - torch.arange(48) * 157
    input[..., extreme_cols[0::4]] = 2.0
    input[..., extreme_cols[1::4]] = 1.0
    input[..., extreme_cols[2::4]] = -2.0
    input[..., extreme_cols[3::4]] = -1.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)

    assert ttnn_indices.dtype == ttnn.uint16
    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64) & 0xFFFF)


def test_topk_indices_tensor_too_narrow_raises(device, expect_error):
    # W is past 65536, so the op resolves the index dtype to UINT32 and sizes the index CB 32-bit,
    # but the payload here is UINT16. Reject rather than read a 16-bit tensor at a 32-bit stride.
    k = 32
    W = W_NEEDS_UINT32  # smallest tile-aligned width that forces UINT32
    shape = [1, 1, 32, W]

    ttnn_input = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    indices_tensor = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.int32), ttnn.uint16, layout=ttnn.Layout.TILE, device=device
    )

    with expect_error(RuntimeError, "must be the same width as the output indices dtype"):
        ttnn.topk(ttnn_input, k, dim=-1, indices_tensor=indices_tensor)


@pytest.mark.parametrize("tensor_under_test", ("indices_tensor", "output_tensor"))
def test_topk_row_major_tensor_raises(tensor_under_test, device, expect_error):
    # topk is tile-only: the compute kernel sorts tiles and compute_output_specs hardcodes TILE.
    k = 32
    W = 64
    shape = [1, 1, 32, W]

    ttnn_input = ttnn.from_torch(
        torch.randn(shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )

    if tensor_under_test == "indices_tensor":
        kwargs = {
            "indices_tensor": ttnn.from_torch(
                torch.arange(W, dtype=torch.int32).expand(shape),
                ttnn.uint16,
                layout=ttnn.Layout.ROW_MAJOR,
                device=device,
            )
        }
    else:
        kwargs = {
            "output_tensor": (
                ttnn.from_torch(
                    torch.zeros([1, 1, 32, k], dtype=torch.bfloat16),
                    ttnn.bfloat16,
                    layout=ttnn.Layout.ROW_MAJOR,
                    device=device,
                ),
                ttnn.from_torch(
                    torch.zeros([1, 1, 32, k], dtype=torch.int32),
                    ttnn.uint16,
                    layout=ttnn.Layout.ROW_MAJOR,
                    device=device,
                ),
            )
        }

    with expect_error(RuntimeError, "must be in tiled format"):
        ttnn.topk(ttnn_input, k, dim=-1, **kwargs)


@pytest.mark.parametrize("largest", [True, False])
def test_topk_multicore_local_write_correctness(largest, device):
    """
    Correctness guard for the multi-core topk local-writer path: an input width >= multi_core_min_width
    (8192) routes to TopKMultiCoreProgramFactory + writer_local_topk, which NoC-writes each local-topk
    tile from its CB slot to the final core and then cb_pop_front releases the slot back to the compute
    producer. Correct aggregation at the final core relies on each write being drained before its slot is
    reused; a regression there -- e.g. a WAR hazard where the producer's next pack_tile overwrites the
    slot while the NoC write's source-read is still in flight -- would corrupt the landed values and make
    this check fail.

    This is a value-correctness guard, not a deterministic race reproducer: such a WAR is latent (masked
    by compute-pack latency), so it would not necessarily surface on every run.
    """
    torch.manual_seed(2005)
    W, k = 8192, 32  # W >= 8192 -> multi-core path; k=32 -> Kt=1
    t = torch.randn((1, 1, 32, W), dtype=torch.bfloat16)
    x = ttnn.from_torch(t, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    v, i = ttnn.topk(x, k, dim=-1, largest=largest, sorted=True)
    ttnn.synchronize_device(device)

    got = ttnn.to_torch(v).float()
    ref, _ = torch.topk(t.float(), k, dim=-1, largest=largest, sorted=True)
    # Compare the (order-insensitive) set of top-k values per row.
    got_s = got.sort(dim=-1, descending=True).values
    ref_s = ref.sort(dim=-1, descending=True).values
    assert torch.allclose(
        got_s, ref_s, atol=1e-2
    ), f"multi-core topk values mismatch (WAR regression?): max_diff={(got_s - ref_s).abs().max():.4f}"


@pytest.mark.parametrize(
    "H, W, k",
    (
        (32, 1024, 32),  # smallest newly-eligible width; crashed pre-fix on grids with lp2(cores) > W/32
        (32, 1024, 64),
        (32, 2048, 32),  # the measured ~4x cell class
        (32, 2048, 64),
        (32, 4096, 32),  # composite-routed by default on BH; sub_core_grids pins the stock path here
        (64, 4096, 64),  # two tile rows: upper edge of the Ht-aware gate
    ),
)
@pytest.mark.parametrize("largest", (True, False))
def test_topk_low_tile_row_multicore(H, W, k, largest, device):
    """
    Device coverage for the Ht-aware multi-core eligibility domain: pow2 widths in
    [multi_core_low_ht_min_width=1024, multi_core_min_width=8192) with <= 2 tile rows route to
    TopKMultiCoreProgramFactory (select_program_factory requirement #1's low-tile-row arm). Before
    the eligibility change these shapes ran single-core; W=1024 additionally used to crash inside
    find_topk_core_config on grids where largest_power_of_two(max_cores) > W/32 truncated the
    starting split size to zero (e.g. Blackhole 13x10). Checks both the top-k value set per row and
    that the returned indices really address the returned values in the input.

    sub_core_grids (the device's full compute grid, so the device op sees the same grid as the
    default) is passed to decline the Blackhole composite router: at pow2 W in [4096, 8192) with
    largest=True the router otherwise takes the cell (the composite measured faster there — see
    should_route_to_topk_large_indices in topk.cpp), and this test targets the stock
    multi-core factory specifically.
    """
    torch.manual_seed(2005)
    grid = device.compute_with_storage_grid_size()
    full_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))])
    t = torch.randn((1, 1, H, W), dtype=torch.bfloat16)
    x = ttnn.from_torch(t, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    v, i = ttnn.topk(x, k, dim=-1, largest=largest, sorted=True, sub_core_grids=full_grid)
    ttnn.synchronize_device(device)

    got_v = ttnn.to_torch(v).float()
    got_i = ttnn.to_torch(i, dtype=torch.int64)
    ref_v, _ = torch.topk(t.float(), k, dim=-1, largest=largest, sorted=True)

    # Order-insensitive top-k value set per row (bf16 ties may be permuted).
    got_s = got_v.sort(dim=-1, descending=True).values
    ref_s = ref_v.sort(dim=-1, descending=True).values
    assert torch.allclose(
        got_s, ref_s, atol=1e-2
    ), f"low-Ht multicore topk values mismatch: max_diff={(got_s - ref_s).abs().max():.4f}"

    # Indices must address the returned values exactly (both come from the input untouched).
    gathered = torch.gather(t.float(), -1, got_i)
    assert torch.equal(gathered, got_v), "low-Ht multicore topk indices do not point at returned values"


@pytest.mark.parametrize(
    "H, W, k",
    (
        (32, 4096, 32),  # 1 tile row
        (64, 4096, 64),  # 2 tile rows
    ),
)
def test_topk_w4096_low_ht_default_routes_to_composite(H, W, k, device):
    """
    Correctness lock for the pow2 [small_k_route_min_padded_width=4096, multi_core_min_width=8192)
    low-tile-row cell with DEFAULT args on Blackhole: the composite router takes it (measured faster
    than the stock multi-core bitonic — see should_route_to_topk_large_indices in topk.cpp), even
    though the cell is structurally eligible for stock multi-core since the Ht-aware gate. On
    non-Blackhole archs the same call exercises the stock multi-core path instead; the assertions
    hold either way.
    """
    torch.manual_seed(2005)
    t = torch.randn((1, 1, H, W), dtype=torch.bfloat16)
    x = ttnn.from_torch(t, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    v, i = ttnn.topk(x, k, dim=-1, largest=True, sorted=True)
    ttnn.synchronize_device(device)

    got_v = ttnn.to_torch(v).float()
    got_i = ttnn.to_torch(i, dtype=torch.int64)
    ref_v, _ = torch.topk(t.float(), k, dim=-1, largest=True, sorted=True)

    # Order-insensitive top-k value set per row (bf16 ties may be permuted).
    got_s = got_v.sort(dim=-1, descending=True).values
    ref_s = ref_v.sort(dim=-1, descending=True).values
    assert torch.allclose(
        got_s, ref_s, atol=1e-2
    ), f"routed W=4096 low-Ht topk values mismatch: max_diff={(got_s - ref_s).abs().max():.4f}"

    # Indices must address the returned values exactly.
    gathered = torch.gather(t.float(), -1, got_i)
    assert torch.equal(gathered, got_v), "routed W=4096 low-Ht topk indices do not point at returned values"


@pytest.mark.parametrize(
    *merge_gate_subset(
        {
            "largest": (True, False),
            "index_dtype": (ttnn.int32, ttnn.uint32),
            "N, C, H, W, dim, k": (
                (1, 1, 32, 64, 3, 32),  # small dim -> single-core path
                (1, 1, 32, 4224, 3, 32),  # larger dim, non-pow2 -> genuinely single-core
                (1, 1, 32, 4096, 3, 32),  # pow2 low-tile-row dim -> multi-core path (Ht-aware gate)
                (1, 1, 32, 8192, 3, 50),  # power-of-2 dim, k<=64 -> multi-core path (32-bit indices)
            ),
        },
        keep=lambda largest, index_dtype, W, k, **_: (largest and W == 4224)
        or (not largest and index_dtype == ttnn.int32 and W == 8192 and k == 50),
    )
)
def test_topk_int32_indices(N, C, H, W, dim, k, index_dtype, largest, device):
    # Exercises 32-bit (UINT32/INT32) index outputs on both the single-core and multi-core paths.
    torch.manual_seed(2005)
    shape = [N, C, H, W]

    input = torch.randn(shape, dtype=torch.bfloat16) * 0.9
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    pyt_topk_values, _ = torch.topk(input, k, dim=dim, largest=largest, sorted=True)

    # Preallocate the value and (int32/uint32) index output tensors.
    out_shape = shape.copy()
    out_shape[dim] = k
    value_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    index_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.int32), index_dtype, layout=ttnn.Layout.TILE, device=device
    )

    ttnn_values, ttnn_indices = ttnn.topk(
        ttnn_input,
        k,
        dim=dim,
        largest=largest,
        sorted=True,
        output_tensor=(value_tensor, index_tensor),
    )

    assert ttnn_indices.dtype == index_dtype

    # The index dtype does not change which elements are selected; validate that the returned
    # indices point at the correct top-k values (gather + cosine similarity, as in run_topk_test).
    ttnn_torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32)
    ttnn_torch_gather_from_indices = torch.gather(input, dim, ttnn_torch_indices.to(torch.int64))
    cosine = torch.nn.CosineSimilarity(dim=dim)
    ttnn_torch_cosine = torch.mean(cosine(pyt_topk_values, ttnn_torch_gather_from_indices))
    assert ttnn_torch_cosine > 0.99, "Cosine similarity between topk values and gather from indices is less than 0.99"


@pytest.mark.parametrize("num_rows", [64, 96])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_multicore_values_beyond_first_tile_row(num_rows, largest, device):
    """
    Regression test for the multi-core final-gather values corruption: topk_final.cpp's values gather
    ran without re-establishing datacopy unpack state at ht >= 1, so the state left by the previous
    iteration's index transpose (TRANSPOSE mode, UInt16/UInt32 SRCA format) made the bare copy_tile
    unpack the bf16 gathered values as garbage. Observable as fabricated ~1e38 values in EVERY row past
    the first 32 flattened rows (indices unaffected) on any multi-core call with > 32 flattened rows.
    """
    torch.manual_seed(2006)
    W, k = 8192, 32  # multi-core path; > 32 flattened rows => ht >= 1 iterations in the final gather
    t = torch.randn((1, 1, num_rows, W), dtype=torch.bfloat16)
    x = ttnn.from_torch(t, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    v, i = ttnn.topk(x, k, dim=-1, largest=largest, sorted=True)
    ttnn.synchronize_device(device)

    got = ttnn.to_torch(v).float()
    ref, _ = torch.topk(t.float(), k, dim=-1, largest=largest, sorted=True)
    got_s = got.sort(dim=-1, descending=True).values
    ref_s = ref.sort(dim=-1, descending=True).values
    # Pre-fix this fails catastrophically (~1e38 magnitudes), not marginally.
    assert torch.allclose(
        got_s, ref_s, atol=1e-2
    ), f"values fabricated past first tile row: max_diff={(got_s - ref_s).abs().max():.4f}"


# ---------------------------------------------------------------------------
# Large-k Blackhole routing: ttnn.topk with bf16, any dim, largest=True,
# stable=False and 64 < k <= 2048 is routed at the composite level through
# ttnn.experimental.topk_large_indices (fused untilize+clamp to lowest-finite
# bf16 — the private topk_route_prep device op, exercised by EVERY routed
# call below -> op -> fused gather of the ORIGINAL values straight from the
# TILE source + TILE assembly of both outputs + index dtype emit — the
# private topk_route_finish device op, also exercised by EVERY routed call;
# a slice pair only when k is not a multiple of 16), bypassing the
# single-core cliff (the device op's own multi-core path is gated at
# k <= 64 + pow2 width + width < 65536).
#
# Tie semantics on the routed path: the returned index SET is a correct top-k
# set with deterministic-but-unspecified tie order, so these tests assert
# value-exactness (both sides sorted descending) and index validity
# (input[index] == value, in-range, unique), never index-order equality.
# ---------------------------------------------------------------------------

from tt_py_test_utils_common.utility_functions import is_blackhole


def run_topk_large_k_routed_test(N, C, H, W, k, device, dim=-1):
    torch.manual_seed(2005)
    shape = [N, C, H, W]
    reduced = shape[dim]
    torch_input = torch.randn(shape, dtype=torch.bfloat16) * 0.9
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    pyt_values, _ = torch.topk(torch_input, k, dim=dim, largest=True, sorted=True)

    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=dim, largest=True, sorted=True)

    # Index dtype contract must match the stock device op: UINT16 iff the
    # tile-padded width fits 16 bits -- every width up to and including 65536,
    # whose largest index is 65535 -- else UINT32.
    padded_w = 32 * ((reduced + 31) // 32)
    uint16_expected = padded_w <= UINT16_MAX + 1
    assert ttnn_indices.dtype == (ttnn.uint16 if uint16_expected else ttnn.uint32)

    desired_shape = list(shape)
    desired_shape[dim] = k
    assert list(ttnn_values.shape) == desired_shape
    assert list(ttnn_indices.shape) == desired_shape

    torch_values = ttnn.to_torch(ttnn_values)
    torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.uint16 if uint16_expected else torch.uint32).to(torch.int64)

    # Values: exact, order included -- both sides are sorted descending, so
    # this holds even under ties.
    assert_equal(torch_values, pyt_values)

    # Indices: value-based validation (tie order is unspecified).
    assert torch_indices.min() >= 0
    assert torch_indices.max() < reduced
    gathered = torch.gather(torch_input, dim, torch_indices)
    assert_equal(gathered, torch_values)
    for row_indices in torch_indices.movedim(dim, -1).reshape(-1, k):
        assert row_indices.unique().numel() == k


def ran_large_indices(captured) -> bool:
    # The device op surfaces as TopkLargeIndices*/topk_large_indices
    # depending on node type; normalize before matching.
    return "largeindices" in str(captured).lower().replace("_", "")


@pytest.mark.skipif(not is_blackhole(), reason="routing predicate is Blackhole-only")
@pytest.mark.parametrize(
    "shape, dim, k, routed",
    (
        ((1, 1, 25281, 1), 2, 50, True),  # OFT heatmap column, 25281 - non-pow2
        ((1, 1, 25281, 1), 2, 1, True),  # k=1
        ((1, 1, 25281, 1), 2, 500, True),  # k > 64
        ((1, 1, 25281, 64), -2, 50, True),  # 64 columns, negative dim
        ((1, 25281, 1, 32), 1, 50, True),  # dim 1
        ((25281, 1, 1, 32), 0, 50, True),  # dim 0
        ((1, 1, 4096, 1), 2, 50, True),  # 4096 - pow2, 1 tile row: routed like dim=-1
        ((1, 1, 4096, 64), 2, 64, True),  # 4096 - pow2, 2 tile rows
        ((1, 1, 4096, 1), 2, 100, True),  # 100 - non-multiple of 16: slice before the transpose back
        ((1, 1, 1024, 1), 2, 100, True),  # k > 64 below the 4096 floor
        ((1, 1, 65536, 1), 2, 100, True),  # 65536 - last UINT16 index width
        ((1, 1, 524288, 1), 2, 200, True),  # PDL heatmap column, 2^19 - UINT32 indices
        ((1, 1, 3000, 1), 2, 50, False),  # 3000 - below the 4096 floor
        ((1, 1, 2048, 1), 2, 50, False),  # 2048 - below the floor
        ((1, 1, 8192, 1), 2, 50, False),  # 8192 - pow2, stock multi-core
        ((1, 1, 8192, 32), 2, 32, False),  # 8192 - pow2, 32 columns
    ),
)
def test_topk_non_last_dim(shape, dim, k, routed, device):
    # A non-last dim is transposed to last and routed by the same rules as dim=-1 (#34962).
    run_topk_large_k_routed_test(*shape, k, device, dim=dim)

    torch_input = torch.randn(shape, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn.graph.begin_graph_capture()
    ttnn.topk(ttnn_input, k, dim=dim, largest=True, sorted=True)
    assert ran_large_indices(ttnn.graph.end_graph_capture()) == routed


@pytest.mark.skipif(not is_blackhole(), reason="routing predicate is Blackhole-only")
@pytest.mark.parametrize(
    "input_memory_config, memory_config",
    ((ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG), (ttnn.L1_MEMORY_CONFIG, ttnn.DRAM_MEMORY_CONFIG)),
    ids=("dram_to_l1", "l1_to_dram"),
)
def test_topk_non_last_dim_memory_config(input_memory_config, memory_config, device):
    # A routed non-last-dim call places both outputs in memory_config, as a dim=-1 call does.
    torch.manual_seed(0)
    torch_input = torch.randn(1, 1, 25281, 1, dtype=torch.bfloat16)  # OFT heatmap column
    ttnn_input = ttnn.from_torch(
        torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device, memory_config=input_memory_config
    )
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, 50, dim=2, largest=True, sorted=True, memory_config=memory_config)
    assert ttnn_values.memory_config().buffer_type == memory_config.buffer_type
    assert ttnn_indices.memory_config().buffer_type == memory_config.buffer_type
    assert_equal(torch.topk(torch_input, 50, dim=2, largest=True, sorted=True).values, ttnn.to_torch(ttnn_values))


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
@pytest.mark.parametrize("k", [96, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("W", [8192, 32768, 65536, 131072])
def test_topk_large_k_routed(k, W, device):
    # All combos take the routed (topk_large_indices) path: bf16, dim=-1,
    # largest=True, stable=False, 64 < k <= 2048, W <= 2^19.
    run_topk_large_k_routed_test(1, 1, 32, W, k, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
@pytest.mark.parametrize("k", [512, 2048])
def test_topk_large_k_routed_non_pow2_width(k, device):
    # W=100000: neither a power of two nor 16-bit -- the old multi-core gates
    # excluded it entirely; the routed path supports it natively.
    run_topk_large_k_routed_test(1, 1, 32, 100000, k, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
@pytest.mark.parametrize("W", [262144, 524288])
@pytest.mark.parametrize("k", [1536, 2048])
def test_topk_large_k_routed_wide(k, W, device):
    # The routed envelope extends to 2^19 — kept from the gather-era L1
    # constraint as the silicon-validated ceiling even though the fused
    # topk_route_finish tail no longer stages full rows (see
    # large_k_route_max_width in topk.cpp). Fewer rows keep host-side
    # reference cost and transfer size sane at these widths.
    run_topk_large_k_routed_test(1, 1, 8, W, k, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
def test_topk_large_k_routed_ragged_shape(device):
    # H=30 and W=4999, neither a multiple of 32: the fused topk_route_prep
    # writer must emit ONLY the logical sticks/columns (tile padding dropped
    # on both axes), and W=4999 -> 157 width-tiles (prime) forces its
    # bw_last=5 remainder blocks on every tile-row. Every other routed cell
    # is 32-aligned, so this is the lone cover for both clamps.
    run_topk_large_k_routed_test(1, 1, 30, 4999, 96, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
def test_topk_large_k_routed_ragged_tall(device):
    # TALL ragged: enough tile-rows that cores own MULTIPLE prep blocks
    # crossing tile-row boundaries (nblocks = 7 * ceil(157/8) = 140 > grid),
    # which desynchronizes the prep input-CB read pointer on the bw_last
    # remainder blocks -- the wrap hazard the flat 30-row ragged cell is
    # structurally blind to (1 block/core there).
    run_topk_large_k_routed_test(1, 1, 224, 4999, 96, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
def test_topk_large_k_routed_single_row(device):
    # A single logical row engages topk_large_indices' column-parallel
    # (intra-row multi-core) factory underneath the routed composite.
    run_topk_large_k_routed_test(1, 1, 1, 65536, 2048, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
@pytest.mark.parametrize(
    "shape, dim",
    (
        ((1, 1, 32, UINT16_MAX + 1), -1),
        ((1, 1, 32, W_NEEDS_UINT32), -1),
        ((1, 1, UINT16_MAX + 2, 3), 2),  # 65537 rows on dim 2: UINT32 indices, 31 -inf pad rows
        ((1, 1, 4096, 1), 2),  # 4096 rows on dim 2, the PR #70028 review's column
    ),
    ids=("w65536_u16", "w65568_u32", "h65537_dim2", "h4096_dim2"),
)
def test_topk_large_k_routed_neginf_lanes(shape, dim, device):
    # Rows whose top-k contains exact -inf: the routed path halves the op's
    # input and floors it at the lowest finite bf16 (the op then sees no -inf
    # and stamps a REAL source position for every lane — its 0xFFFFFFFF
    # sentinel never fires) and gathers values from the ORIGINAL tensor, so
    # -inf values are bit-exact and -inf lanes carry real positions
    # (stock/torch parity). Every returned index must be a real in-range
    # position, never a pad slot.
    torch.manual_seed(2005)
    # At W=65536 the indices are UINT16 and the largest real index is 65535, so no lane may come
    # back as a 16-bit sentinel; W=65568 covers the 32-bit path.
    W = shape[dim]
    k, finite_count = 512, 100
    torch_input = torch.full(shape, -float("inf"), dtype=torch.bfloat16)
    finite = torch_input.narrow(dim, 0, finite_count)
    finite.copy_((torch.randn(finite.shape) * 0.9).to(torch.bfloat16))
    # The lowest finite bf16, among the -inf lanes, must still rank above all of them.
    for position in (W // 2, W - 1):
        torch_input.narrow(dim, position, 1).fill_(torch.finfo(torch.bfloat16).min)

    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=dim, largest=True, sorted=True)
    assert ttnn_indices.dtype == (ttnn.uint16 if W <= UINT16_MAX + 1 else ttnn.uint32)

    torch_values = ttnn.to_torch(ttnn_values)
    torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64) & (
        0xFFFF if W <= UINT16_MAX + 1 else 0xFFFFFFFF
    )
    pyt_values, _ = torch.topk(torch_input, k, dim=dim, largest=True, sorted=True)

    # Values match torch exactly, including the -inf tail.
    assert_equal(torch_values, pyt_values)

    # ALL lanes (finite and -inf alike) carry real, in-range, unique,
    # self-consistent indices -- no sentinel anywhere.
    assert torch_indices.min() >= 0
    assert torch_indices.max() < W
    gathered = torch.gather(torch_input, dim, torch_indices)
    assert_equal(gathered, torch_values)
    for row_indices in torch_indices.movedim(dim, -1).reshape(-1, k):
        assert row_indices.unique().numel() == k
    # The finite lanes must point into the finite prefix, then at the two lowest finite values.
    assert torch_indices.narrow(dim, 0, finite_count).max() < finite_count
    assert torch_indices.narrow(dim, finite_count, 2).unique().tolist() == [W // 2, W - 1]


@pytest.mark.skipif(not is_blackhole(), reason="fallback-path guards mirror the Blackhole routing predicate")
def test_topk_large_k_routing_fallbacks(device):
    # Shapes/args just OUTSIDE the routing predicate must keep the stock
    # (device-op) path and stay correct. Kept at W=8192 so the stock
    # single-core runs are fast.
    W = 8192

    # k=2049 exceeds the topk_large_indices ceiling (2048) -> stock path.
    run_topk_test(1, 1, 32, W, 2049, ttnn.bfloat16, 3, True, True, device)

    # largest=False is not supported by topk_large_indices -> stock path.
    run_topk_test(1, 1, 32, W, 512, ttnn.bfloat16, 3, True, False, device)

    # stable=True promises lowest-index tie-breaking -> stock path. A
    # constant row makes this a real guard: stable top-96 of an all-equal
    # row MUST return indices 0..95 in order, which the routed (non-stable)
    # engine does not promise -- so this asserts INDICES, not just values.
    # (Value-only asserts pass on either engine and would not catch the
    # stable guard being deleted from the routing predicate.)
    torch_input = torch.ones(1, 1, 32, W, dtype=torch.bfloat16)
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, 96, dim=-1, largest=True, sorted=True, stable=True)
    assert_equal(ttnn.to_torch(ttnn_values), torch.ones(1, 1, 32, 96, dtype=torch.bfloat16))
    expected_indices = torch.arange(96, dtype=torch.int64).expand(1, 1, 32, 96)
    assert_equal(ttnn.to_torch(ttnn_indices).to(torch.int64), expected_indices)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
def test_topk_routed_k_not_multiple_of_16(device):
    # k=100 exercises the routed k % 16 != 0 tail: topk_large_indices
    # requires a multiple of 16, so the op runs at k_rounded=112 and
    # post_topk_transform slices back down to 100. k_rounded=112 is also the
    # suite's only k_rounded % 32 == 16 cell: topk_route_finish's last output
    # tile is half k-padding (its right face pair must stay zero-filled).
    run_topk_large_k_routed_test(1, 1, 32, 8192, 100, device)


@pytest.mark.skipif(
    not is_blackhole(), reason="large-k routing is Blackhole-only; stock single-core takes minutes at these shapes"
)
def test_topk_large_k_routed_multi_tile_rows(device):
    # H=96 (3 row-tiles) x C=2 batches: topk_route_finish decomposes its work
    # units over GLOBAL tile rows (batch * R_p/32 + rt) and pages the source
    # gather at row_tile * width_tiles + idx/32 — every other routed cell has
    # H <= 32 and a single batch (row_tile == 0, batch == 0 throughout), which
    # would leave that decomposition entirely uncovered.
    run_topk_large_k_routed_test(1, 2, 96, 8192, 96, device)


@pytest.mark.skipif(not is_blackhole(), reason="routing predicate is Blackhole-only")
def test_topk_large_k_routing_engages(device):
    # Guards the routing predicate itself: outputs alone are also satisfied
    # by the stock path, so a silently narrowed predicate would demote the
    # whole routed suite to stock with everything still green. Graph capture
    # shows which ops actually ran.
    torch.manual_seed(2005)
    torch_input = torch.randn(1, 1, 32, 8192, dtype=torch.bfloat16) * 0.9
    ttnn_input = ttnn.from_torch(torch_input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    # Routed shape (k=96 > 64): topk_large_indices must appear in the trace.
    ttnn.graph.begin_graph_capture()
    ttnn.topk(ttnn_input, 96, dim=-1, largest=True, sorted=True)
    assert ran_large_indices(ttnn.graph.end_graph_capture())

    # Stock shape (k=32, pow2 width >= 8192 -> multi-core bitonic eligible):
    # the routed op must NOT appear.
    ttnn.graph.begin_graph_capture()
    ttnn.topk(ttnn_input, 32, dim=-1, largest=True, sorted=True)
    assert not ran_large_indices(ttnn.graph.end_graph_capture())


@pytest.mark.parametrize(
    "W, k",
    (
        (64, 4),
        (64, 8),
        pytest.param(64, 16, marks=pytest.mark.merge_gate),
        (64, 32),
        (64, 64),
        (8192, 32),  # W >= 8192 -> multi-core path
        pytest.param(8192, 64, marks=pytest.mark.merge_gate),
    ),
)
@pytest.mark.parametrize("largest", [True, False])
def test_topk_stable_index_parity(W, k, largest, device):
    """stable=True must break exact-value ties by lowest original index, matching torch's
    stable ordering bit-exactly for both values and indices (no tie tolerance)."""
    torch.manual_seed(0)
    shape = [1, 1, 32, W]
    # Only 8 distinct values across W elements per row -> many exact ties in every row.
    input = torch.randint(0, 8, shape).to(torch.bfloat16)

    # torch.topk is NOT stable, so derive the golden from a stable argsort instead.
    order = torch.argsort(input, dim=-1, descending=largest, stable=True)[..., :k]
    golden_values = torch.gather(input, -1, order)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    # k < 32 is padded up to a tile-aligned k internally and sliced back to k on output.
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)

    ttnn_torch_values = ttnn.to_torch(ttnn_values)
    ttnn_torch_indices = ttnn.to_torch(ttnn_indices).to(torch.int64)

    assert_equal(golden_values, ttnn_torch_values)
    assert_equal(order, ttnn_torch_indices)


def _stable_topk_golden(input, k, largest):
    # torch.topk is NOT stable, so derive the golden from a stable argsort instead.
    order = torch.argsort(input, dim=-1, descending=largest, stable=True)[..., :k]
    values = torch.gather(input, -1, order)
    return values, order


@pytest.mark.parametrize("logit_scale", (1.0, 4.0, 8.0))
def test_topk_stable_single_row_sigmoid_ties(logit_scale, device):
    """Single-row, non-pow2 W, k > 64: the PanSegformerHead box selection (300 queries x 3 classes)."""
    torch.manual_seed(0)
    # bf16 sigmoid saturates near 1.0, so the top 100 holds long runs of exact ties.
    input = torch.sigmoid(torch.randn(1, 900) * logit_scale).to(torch.bfloat16)
    golden_values, order = _stable_topk_golden(input, 100, largest=True)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, 100, dim=-1, largest=True, sorted=True, stable=True)

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices).to(torch.int64))


@pytest.mark.parametrize("W, k", ((8192, 32),))  # multi-core band, 32-bit index CBs
@pytest.mark.parametrize("index_dtype", (ttnn.uint32, ttnn.int32))
@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_index_parity_32bit_preallocated(W, k, index_dtype, largest, device):
    """stable=True with preallocated 32-bit index outputs must keep the torch-stable
    tie order. Routes 32-bit index CBs through the multi-core band (W in [8192, 65535),
    pow2, k <= 64), i.e. the comparator-stable network with UInt32 index transport."""
    torch.manual_seed(1)
    shape = [1, 1, 32, W]
    # Few distinct values (negative and positive) -> many exact ties in every row.
    input = torch.randint(-4, 4, shape).to(torch.bfloat16)
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    out_shape = shape.copy()
    out_shape[-1] = k
    value_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    index_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.int32), index_dtype, layout=ttnn.Layout.TILE, device=device
    )

    ttnn_values, ttnn_indices = ttnn.topk(
        ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True, output_tensor=(value_tensor, index_tensor)
    )
    assert ttnn_indices.dtype == index_dtype

    ttnn_torch_values = ttnn.to_torch(ttnn_values)
    ttnn_torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64)

    assert_equal(golden_values, ttnn_torch_values)
    assert_equal(order, ttnn_torch_indices)


@pytest.mark.parametrize("k", (32, 64))
@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_multicore_prealloc_ties(k, largest, device):
    """Tie-heavy MULTICORE stable coverage (W=8192, preallocated UINT32 indices force 32-bit
    index CBs through the multicore band, i.e. the index-aware comparator engine): rows
    dominated by the two middle tie levels (+-0.5) with the k cut inside the dominant group,
    plus scattered +-2.0/+-1.0 spikes. The width chunk is split across local cores whose sort
    directions ALTERNATE, so ties must keep ascending-original-index order through every
    direction-flipped core's merges/rebuilds and the final core's gather merge — the tie class
    a rank-stamped engine would need mirrored range stamps for (implemented and silicon-
    validated, then dropped: measured +10..16% vs the comparator at every multicore width —
    the band is DM-bound and the Float32 tag transport costs more than the comparator saves).
    k=64 exercises the two-tile split merge calls. Strict torch-stable parity."""
    torch.manual_seed(11)
    W = 8192
    shape = [1, 1, 32, W]
    levels = torch.tensor([-0.5, 0.5], dtype=torch.bfloat16)
    input = levels[torch.randint(0, 2, shape)]
    # 48 spike columns strided across the whole row (multiple per local-core chunk),
    # interleaved across the four extreme levels.
    spike_cols = torch.arange(48) * 167
    input[..., spike_cols[0::4]] = 2.0
    input[..., spike_cols[1::4]] = 1.0
    input[..., spike_cols[2::4]] = -2.0
    input[..., spike_cols[3::4]] = -1.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    out_shape = shape.copy()
    out_shape[-1] = k
    value_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    index_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.int32), ttnn.uint32, layout=ttnn.Layout.TILE, device=device
    )
    ttnn_values, ttnn_indices = ttnn.topk(
        ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True, output_tensor=(value_tensor, index_tensor)
    )
    assert ttnn_indices.dtype == ttnn.uint32

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64))


@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_multicore_prealloc_signed_zero(largest, device):
    """bf16 +-0.0 tie class on the multicore comparator engine (W=8192, preallocated UINT32
    indices): torch treats +-0 as ONE tie class broken by index, across the per-core chunks
    and the final core's gather merges."""
    torch.manual_seed(12)
    W, k = 8192, 32
    shape = [1, 1, 32, W]
    input = torch.randn(shape, dtype=torch.bfloat16).abs() + 0.5  # positive normals
    zero_cols = torch.arange(48) * 167
    input[..., zero_cols[0::2]] = 0.0
    input[..., zero_cols[1::2]] = -0.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    out_shape = shape.copy()
    out_shape[-1] = k
    value_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    index_tensor = ttnn.from_torch(
        torch.zeros(out_shape, dtype=torch.int32), ttnn.uint32, layout=ttnn.Layout.TILE, device=device
    )
    ttnn_values, ttnn_indices = ttnn.topk(
        ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True, output_tensor=(value_tensor, index_tensor)
    )

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64))


@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_multicore_fused_signed_zero(largest, device):
    """bf16 +-0.0 tie class on the multicore FUSED-KEY engine (W=8192, default UINT16 indices): the
    bf16 -> 32-bit-DEST widening datacopy folds -0.0 into +0.0 before the keys are fused, so both
    zeros form ONE tie class broken by index, like torch. Zeros straddle the k cut for smallest."""
    torch.manual_seed(12)
    W, k = 8192, 32
    shape = [1, 1, 32, W]
    input = torch.randn(shape, dtype=torch.bfloat16).abs() + 0.5  # positive normals
    zero_cols = torch.arange(48) * 167
    input[..., zero_cols[0::2]] = 0.0
    input[..., zero_cols[1::2]] = -0.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)
    # u16 indices + bf16 values in the multicore band is exactly the fused-key engine's gate.
    assert ttnn_indices.dtype == ttnn.uint16

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices).to(torch.int64))


@pytest.mark.parametrize("W, k", ((64, 32), (8192, 32)))
@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_index_parity_float32(W, k, largest, device):
    """stable=True with FLOAT32 values must keep the torch-stable tie order. FLOAT32
    forces 32-bit index CBs and fp32 dest, exercising the INT32 index load/store arms
    of the comparator-stable network (single-core at W=64; W=8192 takes whatever the
    factory selects for fp32 in the multi-core band)."""
    torch.manual_seed(2)
    shape = [1, 1, 32, W]
    # Small integers, exactly representable in fp32 -> exact ties, both signs.
    input = torch.randint(-4, 4, shape).to(torch.float32)
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.float32, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)

    ttnn_torch_values = ttnn.to_torch(ttnn_values)
    ttnn_torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64)

    assert_equal(golden_values, ttnn_torch_values)
    assert_equal(order, ttnn_torch_indices)


@pytest.mark.parametrize("W, k", ((W_NEEDS_UINT32, 32), (W_NEEDS_UINT32, 16), (131072, 32)))
@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_index_parity_wide_u32(W, k, largest, device):
    """stable=True at W > 65536: indices no longer fit 16 bits, so the auto-selected
    index dtype is UINT32 and the single-core path runs the RANK-STAMPED fast engine
    (sign-conditioned local-rank tags on the unstable network, true u32 indices riding
    index tracking) — bf16-family only; fp32 keeps the comparator. k > 32 runs the
    chain-rank stamped insertion cascade."""
    torch.manual_seed(3)
    shape = [1, 1, 32, W]
    input = torch.randint(-4, 4, shape).to(torch.bfloat16)
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)
    assert ttnn_indices.dtype == ttnn.uint32

    ttnn_torch_values = ttnn.to_torch(ttnn_values)
    ttnn_torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64)

    assert_equal(golden_values, ttnn_torch_values)
    assert_equal(order, ttnn_torch_indices)


@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_wide_tie_saturation(largest, device):
    """Tie-heavy rank-stamped coverage at W=65568 (the smallest tile-aligned width that needs 32-bit indices): rows bulk-filled from the two middle
    levels (+-0.5), plus 12 scattered occurrences each of +-2.0 and +-1.0 at strided
    columns. In each direction the top-32 therefore spans THREE exact-tie groups —
    two extreme groups (12 elements each) entirely inside the top-k, and the k=32 cut
    landing inside the third (dominant ~32k-element) group — so every tie must break by
    ascending original index across the full 2049-tile insertion pipeline (accumulator
    vs incoming chunk at every step). Strict torch-stable parity on values and indices."""
    torch.manual_seed(5)
    W, k = W_NEEDS_UINT32, 32
    shape = [1, 1, 32, W]
    levels = torch.tensor([-0.5, 0.5], dtype=torch.bfloat16)
    input = levels[torch.randint(0, 2, shape)]
    # 48 distinct strided columns (1291 * 47 < W, so no modular collisions), interleaved
    # across the four extreme levels -> 12 scattered occurrences each, spanning many
    # insertion chunks. Same columns in every row; ties still break per-row by index.
    extreme_cols = torch.arange(48) * 1291
    input[..., extreme_cols[0::4]] = 2.0
    input[..., extreme_cols[1::4]] = 1.0
    input[..., extreme_cols[2::4]] = -2.0
    input[..., extreme_cols[3::4]] = -1.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)
    assert ttnn_indices.dtype == ttnn.uint32

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64))


@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_wide_signed_zero(largest, device):
    """bf16 +-0.0 tie class at W=65568 (the smallest tile-aligned width that needs 32-bit indices) on the rank-stamped engine: the local-position
    stamp folds -0.0 into +0.0 before tagging, so the whole zero group breaks by index
    like torch (which treats +-0 as one tie class). Zeros straddle the k cut for the
    smallest direction; normals cover the largest direction."""
    torch.manual_seed(6)
    W, k = W_NEEDS_UINT32, 32
    shape = [1, 1, 32, W]
    input = torch.randn(shape, dtype=torch.bfloat16).abs() + 0.5  # positive normals
    # 48 zeros per row, alternating +0.0 / -0.0, scattered across the row (so the zero
    # tie group spans many insertion chunks and straddles k=32 for smallest).
    zero_cols = torch.arange(48) * 1291 % W
    input[..., zero_cols[0::2]] = 0.0
    input[..., zero_cols[1::2]] = -0.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)

    # torch.eq treats -0.0 == 0.0, so the values check is sign-insensitive by design
    # (the device canonicalizes -0.0 to +0.0 inside the compute).
    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64))


@pytest.mark.parametrize("largest", (True, False))
@pytest.mark.parametrize("k", (64, 128))
def test_topk_stable_wide_cascade_parity(k, largest, device):
    """k > 32 at W=65568 (the smallest tile-aligned width that needs 32-bit indices) runs the multi-tile insertion CASCADE (output_tiles = k/32)
    on the rank-stamped engine with CHAIN-RANK stamps: each level re-stamps its
    accumulator tile with that tile's round-start chain-position range while the
    loser tile's tags ride to the next level. Plain data-random parity."""
    torch.manual_seed(7)
    W = W_NEEDS_UINT32
    shape = [1, 1, 32, W]
    input = torch.randint(-4, 4, shape).to(torch.bfloat16)
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64))


@pytest.mark.parametrize("largest", (True, False))
@pytest.mark.parametrize("k", (64, 128))
def test_topk_stable_wide_cascade_displacement_ties(k, largest, device):
    """The cascade's adversarial tie pattern: rows dominated by the two middle tie
    levels (+-0.5) with the k cut landing INSIDE the dominant tie group, plus rare
    extreme spikes (+-2.0 / +-1.0) concentrated at HIGH columns. The late spikes
    displace long-accumulated low-index ties out of upper accumulator tiles mid-round,
    so displaced OLD elements (lower original index) meet NEWER accumulator entries at
    every lower cascade level — exactly the case naive per-level position stamps break
    (the displaced element would be ranked after the accumulator ties it must precede).
    Chain-rank stamps keep those ties in true index order; strict torch-stable parity."""
    torch.manual_seed(9)
    W = W_NEEDS_UINT32
    shape = [1, 1, 32, W]
    levels = torch.tensor([-0.5, 0.5], dtype=torch.bfloat16)
    input = levels[torch.randint(0, 2, shape)]
    # 48 spike columns clustered in the top eighth of the row (all >= 7*W/8), strided to
    # stay distinct, interleaved across the four extreme levels. They arrive in the last
    # rounds of the insertion pipeline, after the accumulator chain is full of ties.
    spike_cols = W - 1 - torch.arange(48) * 157
    input[..., spike_cols[0::4]] = 2.0
    input[..., spike_cols[1::4]] = 1.0
    input[..., spike_cols[2::4]] = -2.0
    input[..., spike_cols[3::4]] = -1.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)
    assert ttnn_indices.dtype == ttnn.uint32

    assert_equal(golden_values, ttnn.to_torch(ttnn_values))
    assert_equal(order, ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64))


def test_topk_stable_wide_program_cache(device):
    """Program-cache behavior across the rank-stamp variants: W=65568 stable k=32
    (rank-stamped, single tile), W=65568 unstable (plain network) and W=65568
    stable k=64 (rank-stamped CASCADE, two output tiles) must be three DISTINCT
    cache entries — the gate inputs (stable flag, k) are covered by the program
    hash — and a cache-hit rerun of the rank-stamped program on fresh data must
    stay torch-stable-correct (guards the classic works-first-time /
    wrong-on-second-run failure mode)."""
    torch.manual_seed(8)
    W = W_NEEDS_UINT32
    # 64 rows: a shape no other test in this module uses at this width, so the three
    # programs below are guaranteed fresh entries regardless of what ran earlier in
    # the same device session.
    shape = [1, 1, 64, W]

    def run(stable, k, seed):
        torch.manual_seed(seed)
        input = torch.randint(-4, 4, shape).to(torch.bfloat16)
        ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
        v, i = ttnn.topk(ttnn_input, k, dim=-1, largest=True, sorted=True, stable=stable)
        return input, ttnn.to_torch(v), ttnn.to_torch(i, dtype=torch.int32).to(torch.int64)

    base_entries = device.num_program_cache_entries()

    inp, v, i = run(stable=True, k=32, seed=100)  # rank-stamped
    golden_v, golden_i = _stable_topk_golden(inp, 32, True)
    assert_equal(golden_v, v)
    assert_equal(golden_i, i)
    after_first = device.num_program_cache_entries()
    assert after_first > base_entries, "first rank-stamped run must MISS the program cache"

    run(stable=False, k=32, seed=101)  # unstable network: different program
    after_unstable = device.num_program_cache_entries()
    assert after_unstable > after_first, "stable and unstable topk must not share a cache entry"

    run(stable=True, k=64, seed=102)  # rank-stamped cascade (Ktiles=2): different program
    after_k64 = device.num_program_cache_entries()
    assert after_k64 > after_unstable, "k=32 and k=64 rank-stamped programs must not share a cache entry"

    # Cache-hit rerun of the rank-stamped program on fresh data.
    inp2, v2, i2 = run(stable=True, k=32, seed=103)
    assert device.num_program_cache_entries() == after_k64, "rerun must HIT the program cache"
    golden_v2, golden_i2 = _stable_topk_golden(inp2, 32, True)
    assert_equal(golden_v2, v2)
    assert_equal(golden_i2, i2)


@pytest.mark.parametrize("largest", (True, False))
def test_topk_stable_float32_signed_zero(largest, device):
    """FLOAT32 rows mixing +0.0 and -0.0: torch treats them as one tie class (broken by
    index); the sign-magnitude comparator must not split them into two classes."""
    torch.manual_seed(4)
    W, k = 64, 32
    shape = [1, 1, 32, W]
    input = torch.randn(shape, dtype=torch.float32)
    # Interleave +0.0 / -0.0 across half of each row, spanning the k boundary for both
    # directions (the rest are +/- normals).
    input[..., 0:32:2] = 0.0
    input[..., 1:32:2] = -0.0
    golden_values, order = _stable_topk_golden(input, k, largest)

    ttnn_input = ttnn.from_torch(input, ttnn.float32, layout=ttnn.Layout.TILE, device=device)
    ttnn_values, ttnn_indices = ttnn.topk(ttnn_input, k, dim=-1, largest=largest, sorted=True, stable=True)

    ttnn_torch_values = ttnn.to_torch(ttnn_values)
    ttnn_torch_indices = ttnn.to_torch(ttnn_indices, dtype=torch.int32).to(torch.int64)

    # torch.eq treats -0.0 == 0.0, so the values check is sign-insensitive by design.
    assert_equal(golden_values, ttnn_torch_values)
    assert_equal(order, ttnn_torch_indices)


@pytest.mark.parametrize(
    "shape, dim, k, message",
    [
        ((64,), -1, 4, "needs an input of rank 2 to 4"),
        ((1, 1, 1, 1, 64), -1, 4, "needs an input of rank 2 to 4"),
        ((1, 1, 64, 32), -2, 4, "needs dim to be the last dimension"),
        ((1, 1, 1, 64), -1, 0, "needs k > 0 and a non-empty input"),
    ],
    ids=["rank1", "rank5", "not_last_dim", "k0"],
)
def test_topk_prefetcher_signal_rejects_unsignalable_calls(device, expect_error, shape, dim, k, message):
    """prefetcher_signal_id is raised by the device op's one output writer, so calls whose indices another op
    produces or rewrites are rejected before anything runs (and before the prefetcher is consulted)."""
    tt_input = ttnn.from_torch(torch.randn(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, message):
        ttnn.topk(tt_input, k=k, dim=dim, prefetcher_signal_id=0)


def test_topk_prefetcher_signal_needs_a_running_prefetcher(device, expect_error):
    tt_input = ttnn.from_torch(torch.randn(1, 1, 1, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "before StartTensorPrefetcher"):
        ttnn.topk(tt_input, k=4, prefetcher_signal_id=0)


@pytest.mark.parametrize("shape", [(1, 64), (2, 3, 64), (1, 1, 1, 64)], ids=["2d", "3d", "4d"])
def test_topk_trims_k_in_place_for_ranks_2_to_4(device, shape):
    """A k below the tile width is a logical width change on the buffer the device op wrote, for ranks 2 to 4
    alike, and returns what torch.topk does."""
    torch.manual_seed(0)
    # Each row a permutation of 0..63: exact in bfloat16 and free of ties, so the indices are unique.
    rows = math.prod(shape[:-1])
    torch_input = torch.stack([torch.randperm(shape[-1]) for _ in range(rows)]).reshape(shape).to(torch.bfloat16)
    tt_input = ttnn.from_torch(torch_input, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    k = 5
    tt_values, tt_indices = ttnn.topk(tt_input, k=k, dim=-1)
    expected_values, expected_indices = torch.topk(torch_input, k=k, dim=-1)
    assert list(tt_values.shape) == list(expected_values.shape)
    assert list(tt_indices.shape) == list(expected_indices.shape)
    assert torch.equal(ttnn.to_torch(tt_values), expected_values)
    assert torch.equal(ttnn.to_torch(tt_indices).to(torch.int64), expected_indices)


@pytest.mark.parametrize("width", [40, 60, 64])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("preallocated", [False, True], ids=["new_outputs", "preallocated_outputs"])
def test_topk_bfloat8_b_width_not_multiple_of_16(device, width, largest, preallocated):
    """BFLOAT8_B shares one exponent per 16 values of a row, so the +/-inf fill of a partly padded block used to
    encode as 0: every value has the wrong sign for 0 to lose, so a lost fill shows up as zeros in the result."""
    torch.manual_seed(0)
    sign = -1.0 if largest else 1.0
    torch_input = sign * (torch.rand(1, 1, 32, width) * 4 + 1)
    input_tensor = ttnn.from_torch(torch_input, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device)
    on_device = ttnn.to_torch(input_tensor).float()
    expected = torch.topk(on_device, 8, dim=-1, largest=largest)

    if preallocated:
        values = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 8]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, device)
        indices = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 8]), ttnn.uint16, ttnn.TILE_LAYOUT, device)
        ttnn.topk(input_tensor, 8, dim=-1, largest=largest, output_tensor=(values, indices))
    else:
        values, indices = ttnn.topk(input_tensor, 8, dim=-1, largest=largest)

    assert values.dtype == ttnn.bfloat8_b
    assert torch.equal(ttnn.to_torch(values).float(), expected.values)
    gathered = torch.gather(on_device, -1, ttnn.to_torch(indices).long())
    assert torch.equal(gathered, expected.values)


def test_topk_bfloat8_b_rejects_preallocated_values_of_other_dtype(device, expect_error):
    """The BFLOAT8_B selection on a BFLOAT16 copy checks the caller's values dtype before it writes any output."""
    input_tensor = ttnn.from_torch(
        torch.rand(1, 1, 32, 60), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=device
    )
    values = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 8]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
    indices = ttnn.from_torch(
        torch.full((1, 1, 32, 8), 7, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "Preallocated output tensor dtype must match input tensor dtype"):
        ttnn.topk(input_tensor, 8, dim=-1, output_tensor=(values, indices))
    assert torch.equal(ttnn.to_torch(indices).to(torch.int32), torch.full((1, 1, 32, 8), 7, dtype=torch.int32))
