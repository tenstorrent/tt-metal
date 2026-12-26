# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import pytest
import ttnn
from tests.ttnn.unit_tests.operations.test_utils import (
    get_compute_kernel_options,
    compute_kernel_options,
    compute_kernel_ids,
    get_lib_dtype,
)
from loguru import logger


@pytest.mark.parametrize("shape", [[1, 512, 2, 256]])
@pytest.mark.parametrize("in_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
def test_bernoulli_p_zero(shape, in_dtype, out_dtype, device):
    """
    Unit test for bernoulli with p=0. Output must be all zeros.
    """
    cpu_input = torch.zeros(shape, dtype=get_lib_dtype(torch, in_dtype))
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=get_lib_dtype(ttnn, in_dtype), layout=ttnn.TILE_LAYOUT)

    npu_output = ttnn.bernoulli(npu_input, dtype=get_lib_dtype(ttnn, out_dtype))
    tt_output = ttnn.to_torch(npu_output).reshape(shape)

    assert torch.all(tt_output == 0), "Output must be all zeros when p=0"


@pytest.mark.parametrize("shape", [[1, 512, 2, 256]])
@pytest.mark.parametrize("in_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
def test_bernoulli_p_one(shape, in_dtype, out_dtype, device):
    """
    Unit test for bernoulli with p=1. Output must be all ones.
    """
    cpu_input = torch.ones(shape, dtype=get_lib_dtype(torch, in_dtype))
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=get_lib_dtype(ttnn, in_dtype), layout=ttnn.TILE_LAYOUT)

    npu_output = ttnn.bernoulli(npu_input, dtype=get_lib_dtype(ttnn, out_dtype))
    tt_output = ttnn.to_torch(npu_output).reshape(shape)

    assert torch.all(tt_output == 1), "Output must be all ones when p=1"


@pytest.mark.parametrize(
    "shape",
    [
        [2003],
        [500, 500],
        [1, 512, 2, 256],
    ],
)
@pytest.mark.parametrize("in_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("out_dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("is_out_alloc", [True, False])
def test_bernoulli_api_contract(shape, in_dtype, out_dtype, device, is_out_alloc):
    """
    Unit test for bernoulli API contract.
    Checks shape, dtype, and that output contains only 0s or 1s.
    """
    p_value = 0.5
    seed = 0  # Use a non-deterministic value for a general case
    cpu_input = torch.full(shape, p_value, dtype=get_lib_dtype(torch, in_dtype))
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=get_lib_dtype(ttnn, in_dtype), layout=ttnn.TILE_LAYOUT)

    npu_output = None
    if is_out_alloc:
        # Create an output tensor to be written into
        npu_output = ttnn.empty(shape, device=device, dtype=get_lib_dtype(ttnn, out_dtype), layout=ttnn.TILE_LAYOUT)
        ttnn.bernoulli(npu_input, seed, output=npu_output, dtype=get_lib_dtype(ttnn, out_dtype))
    else:
        npu_output = ttnn.bernoulli(npu_input, seed, dtype=get_lib_dtype(ttnn, out_dtype))

    # Check output properties
    assert list(npu_output.shape) == shape
    assert npu_output.layout == ttnn.TILE_LAYOUT
    assert npu_output.dtype == get_lib_dtype(ttnn, out_dtype)

    # Check output content
    tt_output = ttnn.to_torch(npu_output).reshape(shape)
    # Verify that all elements are either 0 or 1
    assert torch.all((tt_output == 0) | (tt_output == 1)), "Output tensor must only contain 0s and 1s"


@pytest.mark.parametrize(
    "shape",
    [
        [1, 21, 123, 24],
    ],
)
@pytest.mark.parametrize("seed", [1408])
@pytest.mark.parametrize("in_dtype", ["float32"])
@pytest.mark.parametrize("out_dtype", ["float32"])
def test_bernoulli_callback(shape, seed, in_dtype, out_dtype, device):
    """
    Tests program cache hits for the bernoulli operation.
    """
    num_program_cache_entries_list = []
    for i in range(2):
        cpu_input = torch.full(shape, 0.5, dtype=get_lib_dtype(torch, in_dtype))
        npu_input = ttnn.from_torch(
            cpu_input, device=device, dtype=get_lib_dtype(ttnn, in_dtype), layout=ttnn.TILE_LAYOUT
        )
        # The operation itself is simple, the main point is to check the cache.
        ttnn.bernoulli(npu_input, seed + i, dtype=get_lib_dtype(ttnn, out_dtype))
        # Add dummy tensor to make sure that created tensor in 2nd iteration doesn't share the same addr
        ttnn.empty([1, 1, 32, 32], ttnn.bfloat16, ttnn.TILE_LAYOUT, device)
        num_program_cache_entries_list.append(device.num_program_cache_entries())

    logger.info(f"num_program_cache_entries_list={num_program_cache_entries_list}")
    assert num_program_cache_entries_list[0] > 0
    assert num_program_cache_entries_list[0] == num_program_cache_entries_list[1]


def test_bernoulli_seed_distinguishes_cache_entries(device):
    """Regression guard for bernoulli's seed static/dynamic contract.

    `seed` is excluded from compute_program_hash (so calls differing only in seed cache-hit) but
    must be re-applied to the cached program on every dispatch. Pins both halves:
      * different seed must NOT grow the cache  -> guards against re-adding seed to the hash.
      * different seed must change the output    -> guards against the frozen-runtime-arg bug on
        the fast path.
    """
    shape = [1, 1, 32, 64]
    cpu_input = torch.full(shape, 0.5, dtype=torch.float32)
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

    device.enable_program_cache()
    device.clear_program_cache()

    out_a = ttnn.to_torch(ttnn.bernoulli(npu_input, 1234, dtype=ttnn.float32)).float()
    entries_a = device.num_program_cache_entries()

    ttnn.bernoulli(npu_input, 1234, dtype=ttnn.float32)
    entries_b = device.num_program_cache_entries()

    out_c = ttnn.to_torch(ttnn.bernoulli(npu_input, 5678, dtype=ttnn.float32)).float()
    entries_c = device.num_program_cache_entries()

    assert entries_b == entries_a, "same seed must reuse the cached program"
    assert entries_c == entries_a, "a different seed must NOT add a cache entry -- seed is dynamic, not hashed"
    assert not torch.equal(out_a, out_c), "a different seed must change the output (seed re-patched on the fast path)"

    device.disable_and_clear_program_cache()


def test_bernoulli_decorrelates_neighboring_core_seeds(device):
    """Neighboring host seeds must not collapse to the same per-core RNG stream."""
    shape = (64, 32)  # Two tiles are split across two cores.
    cpu_input = torch.full(shape, 0.5, dtype=torch.float32)
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)

    output = ttnn.to_torch(ttnn.bernoulli(npu_input, seed=0xFFFFFFFE, dtype=ttnn.float32)).reshape(2, 32, 32)

    # The host assigns 0xFFFFFFFE and 0xFFFFFFFF to these cores. rand_init remaps
    # the all-ones LFSR lock state, so a missing core salt makes both streams equal.
    assert not torch.equal(output[0], output[1]), "neighboring cores emitted duplicate Bernoulli streams"


@pytest.mark.parametrize(
    "shape",
    [[512, 512], [5, 8, 70, 40]],
)
@pytest.mark.parametrize("in_dtype", ["float32"])
@pytest.mark.parametrize("out_dtype", ["float32"])
@pytest.mark.parametrize("compute_kernel_options", compute_kernel_options, ids=compute_kernel_ids)
def test_bernoulli_with_compute_kernel_options(shape, in_dtype, out_dtype, device, compute_kernel_options):
    """
    Tests that bernoulli runs correctly with different compute kernel options.
    """
    p_value = 0.5
    seed = 0
    compute_kernel_config = get_compute_kernel_options(compute_kernel_options)
    if compute_kernel_config is None:
        pytest.skip("Kernel option is not available")

    cpu_input = torch.full(shape, p_value, dtype=get_lib_dtype(torch, in_dtype))
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=get_lib_dtype(ttnn, in_dtype), layout=ttnn.TILE_LAYOUT)

    # Just ensure the operation runs without error and returns a valid tensor.
    npu_output = ttnn.bernoulli(
        npu_input, seed, dtype=get_lib_dtype(ttnn, out_dtype), compute_kernel_config=compute_kernel_config
    )
    assert list(npu_output.shape) == shape


def test_bernoulli_seed_distinguishes_cache_entries(device):
    """Regression guard for bernoulli's seed static/dynamic contract on the cache-hit fast path.

    `seed` is excluded from compute_program_hash, so calls differing only in seed must cache-hit, but
    the seed must still be re-applied to the cached program by
    BernoulliProgramFactory::override_runtime_arguments. Pins both halves:
      * a different seed must NOT grow the cache -> guards against re-adding seed to the hash.
      * a different seed must change the sampled mask -> guards against the frozen-seed bug.
    """
    shape = [1, 1, 32, 64]
    cpu_input = torch.full(shape, 0.5, dtype=torch.bfloat16)
    npu_input = ttnn.from_torch(cpu_input, device=device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    device.enable_program_cache()
    device.clear_program_cache()

    def run(seed):
        out = ttnn.bernoulli(npu_input, seed, dtype=ttnn.bfloat16)
        return ttnn.to_torch(out).float().clone()

    out_a = run(1234)
    entries_a = device.num_program_cache_entries()
    run(1234)
    entries_b = device.num_program_cache_entries()
    out_c = run(5678)
    entries_c = device.num_program_cache_entries()

    assert entries_a == 1, "the first dispatch must create exactly one cache entry"
    assert entries_b == entries_a, "same seed must reuse the cached program"
    assert entries_c == entries_a, "a different seed must NOT add a cache entry -- seed is dynamic, not hashed"
    assert not torch.equal(out_a, out_c), "a different seed must change the sampled mask (seed re-patched on cache hit)"

    device.disable_and_clear_program_cache()


@pytest.mark.parametrize(
    "in_shape, out_shape",
    [
        ([1, 1, 32, 64], [1, 1, 1, 2048]),
        ([1, 1, 32, 64], [1, 1, 64, 32]),
        ([2, 1, 32, 32], [1, 2, 32, 32]),
    ],
)
def test_bernoulli_rejects_output_with_different_shape(in_shape, out_shape, device, expect_error):
    npu_input = ttnn.from_torch(torch.zeros(in_shape, dtype=torch.bfloat16), device=device, layout=ttnn.TILE_LAYOUT)
    npu_output = ttnn.from_torch(torch.zeros(out_shape, dtype=torch.bfloat16), device=device, layout=ttnn.TILE_LAYOUT)
    with expect_error(RuntimeError, "Output and input tensor shape must be equal"):
        ttnn.bernoulli(npu_input, 42, output=npu_output)


def test_bernoulli_does_not_depend_on_work_split(device):
    """A tile's draws must not change with the number of tiles each core is given."""
    seed = 4321
    small = ttnn.from_torch(torch.full((7 * 32, 32), 0.5), device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    large = ttnn.from_torch(torch.full((300 * 32, 32), 0.5), device=device, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
    out_small = ttnn.to_torch(ttnn.bernoulli(small, seed, dtype=ttnn.float32))
    out_large = ttnn.to_torch(ttnn.bernoulli(large, seed, dtype=ttnn.float32))
    assert torch.equal(out_small, out_large[: 7 * 32])


@pytest.mark.parametrize("dtype", [ttnn.int32, ttnn.uint32])
def test_bernoulli_rejects_non_float_dtype(device, dtype, expect_error):
    input_tensor = ttnn.from_torch(
        torch.full((32, 32), 0.5), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "Output dtype must be"):
        ttnn.bernoulli(input_tensor, dtype=dtype)
