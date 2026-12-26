# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn
from tests.tt_eager.python_api_testing.sweep_tests import (
    comparison_funcs,
)
from tt_py_test_utils_common.utility_functions import skip_for_blackhole
from loguru import logger


@pytest.mark.parametrize(
    "batch_size, seq_len, embedding_dim, num_embeddings",
    [
        (2, 64, 160, 96),
        (3, 32, 384, 320),
        (2, 1024, 4096, 3200),
        # num_embeddings not a multiple of TILE_HEIGHT: the output is tile-padded, so
        # the trailing partial tile row still has to be zeroed before accumulation.
        (2, 64, 160, 9),
        (1, 32, 64, 33),
        (2, 32, 128, 100),
    ],
)
@pytest.mark.parametrize(
    "output_dtype",
    [
        ttnn.bfloat16,
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        ttnn.bfloat16,
        ttnn.uint32,
    ],
)
def test_embedding_bw(input_dtype, output_dtype, batch_size, seq_len, embedding_dim, num_embeddings, device):
    torch.manual_seed(1234)

    if input_dtype == ttnn.bfloat16 and num_embeddings > 256:
        pytest.skip("Skipping tests with large vocab sizes for bfloat16 indices!")

    input_shape = (batch_size, seq_len)
    input_index = torch.randint(0, num_embeddings, input_shape)
    input_tensor = ttnn.from_torch(input_index, dtype=input_dtype, device=device)

    weights_shape = (num_embeddings, embedding_dim)
    weights = torch.randn(weights_shape, requires_grad=True)
    weights_ttnn = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    grad_shape = (1, 1, batch_size * seq_len, embedding_dim)
    grad_data = torch.randn(grad_shape, requires_grad=True)
    grad_tensor = ttnn.from_torch(grad_data, dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device)

    tt_output_tensor_on_device = ttnn.embedding_bw(input_tensor, weights_ttnn, grad_tensor, dtype=output_dtype)
    tt_output_tensor = ttnn.to_torch(tt_output_tensor_on_device)

    # PyTorch reference
    weights.retain_grad()
    pyt_y = torch.nn.functional.embedding(input_index, weights).reshape(grad_shape)
    pyt_y.backward(gradient=grad_data)
    golden_output_tensor = weights.grad

    comp_pass, comp_out = comparison_funcs.comp_pcc(golden_output_tensor, tt_output_tensor)

    logger.debug(comp_out)
    assert comp_pass


SENTINEL = 999.0


@pytest.mark.parametrize("num_embeddings", [9, 32, 33, 64, 96, 100, 320])
def test_embedding_bw_unindexed_rows_are_zero(num_embeddings, device):
    """Rows no index points at must come back exactly zero.

    The op zeroes its whole output before accumulating, so PCC over the full tensor
    hides a partially zeroed one; this asserts the untouched rows directly. When
    num_embeddings is not a multiple of TILE_HEIGHT its trailing partial tile row was
    left out of the zero-init pass and came back holding whatever the DRAM pages
    already contained, so the test first dirties those pages with a sentinel.
    """
    torch.manual_seed(1234)
    embedding_dim, seq_len = 64, 32

    indexed_rows = sorted(range(0, num_embeddings, 3))
    input_index = torch.tensor(indexed_rows, dtype=torch.int32)
    input_index = input_index.repeat((seq_len + len(indexed_rows) - 1) // len(indexed_rows))[:seq_len]
    input_tensor = ttnn.from_torch(input_index.reshape(1, seq_len), dtype=ttnn.uint32, device=device)

    grad_data = torch.randn(1, 1, seq_len, embedding_dim)
    grad_tensor = ttnn.from_torch(grad_data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    weights = torch.zeros(num_embeddings, embedding_dim)
    weights_ttnn = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    # Allocate an identically shaped tensor full of a sentinel and free it, so the
    # allocator hands the same pages to the output and a missed zero-init is visible.
    dirty = ttnn.from_torch(
        torch.full((1, 1, num_embeddings, embedding_dim), SENTINEL),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=device,
    )
    ttnn.deallocate(dirty)

    out = ttnn.to_torch(ttnn.embedding_bw(input_tensor, weights_ttnn, grad_tensor, dtype=ttnn.bfloat16)).reshape(
        num_embeddings, embedding_dim
    )

    touched = set(input_index.tolist())
    untouched = [row for row in range(num_embeddings) if row not in touched]
    assert untouched, "test needs at least one row no index points at"
    nonzero = [row for row in untouched if out[row].abs().max() != 0]
    assert not nonzero, f"rows {nonzero} are not zero (num_embeddings={num_embeddings})"


@pytest.mark.parametrize(
    "batch_size, seq_len, embedding_dim, num_embeddings",
    [
        (2, 64, 160, 96),
    ],
)
@pytest.mark.parametrize(
    "output_dtype",
    [
        ttnn.bfloat8_b,
    ],
)
@pytest.mark.parametrize(
    "input_dtype",
    [
        ttnn.bfloat16,
        ttnn.uint32,
    ],
)
def test_embedding_bw_with_program_cache(
    input_dtype, output_dtype, batch_size, seq_len, embedding_dim, num_embeddings, device
):
    torch.manual_seed(1234)

    input_shape = (batch_size, seq_len)
    weights_shape = (num_embeddings, embedding_dim)
    grad_shape = (1, 1, batch_size * seq_len, embedding_dim)

    for _ in range(2):
        input_index = torch.randint(0, num_embeddings, input_shape)
        input_tensor = ttnn.from_torch(input_index, dtype=input_dtype, device=device)

        weights = torch.randn(weights_shape, requires_grad=True)
        weights_ttnn = ttnn.from_torch(weights, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

        grad_data = torch.randn(grad_shape, requires_grad=True)
        grad_tensor = ttnn.from_torch(grad_data, dtype=output_dtype, layout=ttnn.TILE_LAYOUT, device=device)

        with device.cache_entries_counter.measure():
            tt_output_tensor_on_device = ttnn.embedding_bw(input_tensor, weights_ttnn, grad_tensor, dtype=output_dtype)
        tt_output_tensor = ttnn.to_torch(tt_output_tensor_on_device)

        # PyTorch reference
        weights.retain_grad()
        pyt_y = torch.nn.functional.embedding(input_index, weights).reshape(grad_shape)
        pyt_y.backward(gradient=grad_data)
        golden_output_tensor = weights.grad

        comp_pass, comp_out = comparison_funcs.comp_pcc(golden_output_tensor, tt_output_tensor)

        logger.debug(comp_out)
        assert comp_pass

    # One program each for the FLOAT32 accumulation and the typecast back to the output dtype; the second iteration
    # must reuse both.
    assert device.cache_entries_counter.total == 2


@pytest.mark.parametrize(
    "seq_len, embedding_dim, num_embeddings, hot_tokens",
    [
        # Most tokens hit index 0, as in a padded sequence.
        (160, 2048, 128, 152),
        # A small vocabulary: every row is hit about 60 times.
        (2048, 256, 35, 0),
    ],
)
@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32])
def test_embedding_bw_repeated_indices(seq_len, embedding_dim, num_embeddings, hot_tokens, output_dtype, device):
    """A row hit by many indices must keep all of their gradients (#36341).

    The reference sums the gradient values the device actually received, so the only error left is the final rounding
    to the output dtype."""
    torch.manual_seed(0)
    if hot_tokens:
        index = torch.cat([torch.randint(0, num_embeddings, (seq_len - hot_tokens,)), torch.zeros(hot_tokens)])
    else:
        index = torch.randint(0, num_embeddings, (seq_len,))
    index = index.long()

    grad_dtype = output_dtype
    grad = ttnn.from_torch(
        torch.randn(1, 1, seq_len, embedding_dim), dtype=grad_dtype, layout=ttnn.TILE_LAYOUT, device=device
    )
    index_tensor = ttnn.from_torch(index.reshape(1, seq_len).int(), dtype=ttnn.uint32, device=device)
    weights = ttnn.from_torch(
        torch.zeros(num_embeddings, embedding_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    out = ttnn.embedding_bw(index_tensor, weights, grad, dtype=output_dtype)
    assert out.dtype == output_dtype
    out = ttnn.to_torch(out).double().reshape(num_embeddings, embedding_dim)

    grad_values = ttnn.to_torch(grad).double().reshape(seq_len, embedding_dim)
    reference = torch.zeros(num_embeddings, embedding_dim, dtype=torch.float64).index_add_(0, index, grad_values)

    row_scale = reference.abs().max(dim=1, keepdim=True).values.clamp_min(1e-30)
    worst_row_error = float(((out - reference).abs() / row_scale).max())
    tolerance = {ttnn.float32: 1e-5, ttnn.bfloat16: 1e-2, ttnn.bfloat8_b: 2e-2}[output_dtype]
    assert worst_row_error < tolerance, f"worst row error {worst_row_error} relative to the row's largest gradient"


def _zipf_indices(num_tokens, num_embeddings, exponent=1.2):
    ranks = torch.arange(1, num_embeddings + 1, dtype=torch.float64)
    probs = ranks**-exponent
    probs /= probs.sum()
    return torch.multinomial(probs, num_tokens, replacement=True)


def _run_embedding_bw_against_fp64(device, index, num_embeddings, embedding_dim, output_dtype, check_bit_exact=False):
    """Run embedding_bw with a bfloat16 gradient and compare with an fp64 index_add of the gradient values the device
    received. Each output element may differ from the exact sum by one bfloat16 rounding of the result plus the FP32
    accumulation error of its terms; the FLOAT32 output only by the latter."""
    num_tokens = index.numel()
    grad = ttnn.from_torch(
        torch.randn(1, 1, num_tokens, embedding_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    index_tensor = ttnn.from_torch(index.reshape(1, num_tokens).int(), dtype=ttnn.uint32, device=device)
    weights = ttnn.from_torch(
        torch.zeros(num_embeddings, embedding_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )

    out = ttnn.embedding_bw(index_tensor, weights, grad, dtype=output_dtype)
    assert out.dtype == output_dtype
    out = ttnn.to_torch(out).double().reshape(num_embeddings, embedding_dim)

    grad_values = ttnn.to_torch(grad).double().reshape(num_tokens, embedding_dim)
    index = index.long()
    reference = torch.zeros(num_embeddings, embedding_dim, dtype=torch.float64).index_add_(0, index, grad_values)
    abs_sum = torch.zeros(num_embeddings, embedding_dim, dtype=torch.float64).index_add_(0, index, grad_values.abs())

    # fp32 accumulation error is bounded by (terms) * 2^-23 per add; allow 2^-18 of the absolute sum.
    if output_dtype == ttnn.bfloat16:
        # Same per-row contract as test_embedding_bw_repeated_indices: 1e-2 of the row's largest gradient.
        bound = 1e-2 * reference.abs().max(dim=1, keepdim=True).values
    else:
        bound = abs_sum * 2.0**-18
    excess = (out - reference).abs() - bound
    assert float(excess.max()) <= 0.0, f"error exceeds the bound by {float(excess.max())}"
    if check_bit_exact:
        assert torch.equal(
            out, reference.to(torch.float32 if output_dtype == ttnn.float32 else torch.bfloat16).double()
        )


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "distribution, num_tokens, embedding_dim, num_embeddings",
    [
        ("zipf", 2048, 768, 4096),
        ("zipf", 1024, 256, 100),
        ("same", 2048, 512, 70),
        ("same", 1024, 96, 33),
    ],
)
def test_embedding_bw_skewed_indices_fp64_reference(
    distribution, num_tokens, embedding_dim, num_embeddings, output_dtype, device
):
    """Zipf distributed and all-identical tokens: the hot rows collect hundreds of gradients.
    The bf16 one-hot path accumulates through the FPU matmul in FP32 DEST and is held to the same row-max contract as
    the existing repeated_indices test.
    """
    torch.manual_seed(7)
    if distribution == "zipf":
        index = _zipf_indices(num_tokens, num_embeddings)
    else:
        index = torch.full((num_tokens,), num_embeddings // 2)
    _run_embedding_bw_against_fp64(device, index, num_embeddings, embedding_dim, output_dtype)


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "num_tokens, embedding_dim, num_embeddings",
    [
        (1024, 384, 5000),
        (2048, 128, 4096),
        (64, 160, 97),
    ],
)
def test_embedding_bw_unique_indices_bit_exact(num_tokens, embedding_dim, num_embeddings, output_dtype, device):
    """With no repeated index every output row is a single gradient row, so the result must be bit exact."""
    torch.manual_seed(3)
    index = torch.randperm(num_embeddings)[:num_tokens]
    _run_embedding_bw_against_fp64(device, index, num_embeddings, embedding_dim, output_dtype, check_bit_exact=True)


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "batch_size, seq_len, embedding_dim, num_embeddings",
    [
        # gpt2s, tinyllama and qwen3_0.6b training shapes
        (4, 1024, 768, 50257),
        (5, 1024, 2048, 32000),
        (2, 1024, 1024, 151936),
    ],
)
def test_embedding_bw_training_shapes_fp64_reference(
    batch_size, seq_len, embedding_dim, num_embeddings, output_dtype, device
):
    # The bf16 one-hot path accumulates through the FPU matmul in FP32 DEST and is held to the same row-max contract
    # as the existing repeated_indices test.
    torch.manual_seed(11)
    index = _zipf_indices(batch_size * seq_len, num_embeddings)
    _run_embedding_bw_against_fp64(device, index, num_embeddings, embedding_dim, output_dtype)


def test_embedding_bw_bfloat16_single_program_with_program_cache(device):
    """A bfloat16 gradient and output is one program: no FLOAT32 intermediate and no typecast."""
    torch.manual_seed(5)
    num_tokens, embedding_dim, num_embeddings = 128, 160, 96
    for _ in range(2):
        index = ttnn.from_torch(
            torch.randint(0, num_embeddings, (1, num_tokens)).int(), dtype=ttnn.uint32, device=device
        )
        weights = ttnn.from_torch(
            torch.zeros(num_embeddings, embedding_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        grad = ttnn.from_torch(
            torch.randn(1, 1, num_tokens, embedding_dim), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
        )
        with device.cache_entries_counter.measure():
            out = ttnn.embedding_bw(index, weights, grad, dtype=ttnn.bfloat16)

        index_values = ttnn.to_torch(index).reshape(-1).long()
        grad_values = ttnn.to_torch(grad).reshape(num_tokens, embedding_dim).double()
        reference = torch.zeros(num_embeddings, embedding_dim, dtype=torch.float64)
        reference.index_add_(0, index_values, grad_values)
        got = ttnn.to_torch(out).reshape(num_embeddings, embedding_dim).double()
        row_scale = reference.abs().amax(dim=1, keepdim=True)
        assert torch.all((got - reference).abs() <= 0.01 * row_scale)
    assert device.cache_entries_counter.total == 1


def test_embedding_bw_rejects_sharded_index(device, expect_error):
    # Regression: the sharding checks were OR'd, so a sharded index was accepted.
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 0))})
    sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.WIDTH_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(grid, [1, 32], ttnn.ShardOrientation.ROW_MAJOR),
    )
    index = ttnn.from_torch(torch.randint(0, 64, (1, 256)), dtype=ttnn.uint32, device=device, memory_config=sharded)
    weights = ttnn.from_torch(torch.randn(64, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    grad = ttnn.from_torch(torch.randn(1, 1, 256, 64), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    with expect_error(RuntimeError, "index tensor"):
        ttnn.embedding_bw(index, weights, grad, dtype=ttnn.bfloat16)
