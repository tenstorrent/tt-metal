# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for the row-major copy behind `ttnn.to_memory_config` on Quasar.

WHAT IT COVERS
--------------
Quasar copies an interleaved row-major tensor whose rows are at most 32 KB as whole rows: one reader and one
writer per cluster move a batch of rows per barrier (at most 32 rows and 32 KB) through a ring that holds two
batches. The cases walk the paths where batching and the ring can go wrong. Tensor heights follow the device
grid, so the row counts per cluster hold on the 2-cluster CI grid (TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2")
and on a full grid alike. "Per core" below means per cluster: the grid has one compute core per cluster.

  - 1 row per core, one short batch;
  - 32 rows per core, exactly one full batch, and 40, a full batch and a short one;
  - 64 rows per core, two full batches, which fill the ring to its end without wrapping;
  - 100 rows per core, three full batches and a short one, so the ring wraps;
  - rows of 2,048 bytes, of which a batch holds 16, 40 to a core, so the ring wraps on a batch of 16;
  - 7 rows and 1 row in the whole tensor, so cores get unequal shares or nothing;
  - the same copy twice with a buffer allocated in between, so the second run is a program-cache hit that finds
    its tensors at other addresses;
  - rows of 120, 122 and 80 bytes, which sit in ring entries rounded up to the buffer alignment and, in L1, start
    at different offsets within an alignment unit;
  - rows of 16,000 bytes, of which a batch holds two, and of 32,000 and 32,768 bytes, where every row is its own
    batch; 32,768 bytes is the largest row the path takes;
  - a leading batch dimension;
  - float32, int32 and uint8;
  - both directions between DRAM and L1;
  - an output tensor the caller allocated, through `ttnn.copy`;
  - rows of 40,000 bytes, too large for this path, which take the general page-redistribution kernels;
  - the same copy, in each direction, with L1 free and with L1 filled until the two-batch ring no longer fits,
    where the program must fall back to the general kernels and so be another program.

The cases are skipped on other architectures, whose kernels this change leaves alone.

WHAT IT VALIDATES
-----------------
The copy moves values without changing them, so the output must equal the input bit for bit and live in the
requested memory.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_copy_whole_rows.py
"""

import itertools

import pytest
import torch

import ttnn

# Every case uses the same device configuration, so the module opens the device once.
pytestmark = pytest.mark.use_module_device

L1_INTERLEAVED = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)


# A new seed for every call, so that no two device buffers are expected to hold the same bytes and a kernel that
# writes nothing cannot pass on what an earlier case left in memory.
_seeds = itertools.count(1)


def _random_input(shape, dtype):
    if dtype == ttnn.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    if dtype == ttnn.int32:
        return torch.randint(-1000, 1000, shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape).to(torch.bfloat16)


def _run_copy(device, shape, dtype, source, destination, preallocated_output=False):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("the cases cover kernels that only Quasar builds")
    torch.manual_seed(next(_seeds))
    x = _random_input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=source)

    if preallocated_output:
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, ttnn.ROW_MAJOR_LAYOUT, device, destination)
        ttnn.copy(tt_in, out)
    else:
        out = ttnn.to_memory_config(tt_in, destination)

    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    assert out.memory_config().buffer_type == destination.buffer_type
    assert out.memory_config().memory_layout == destination.memory_layout
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == tuple(shape)
    assert torch.equal(got.to(x.dtype), x)


def _assert_second_run_hits_the_program_cache(device, run):
    """Runs `run` twice with a buffer allocated in between, so the second run finds its tensors elsewhere."""
    run()
    entries = device.num_program_cache_entries()
    spacer = ttnn.from_torch(
        torch.zeros((1, 1, 32, 96)),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    run()
    assert device.num_program_cache_entries() == entries
    ttnn.deallocate(spacer)


def _rows(device, rows_per_core):
    grid = device.compute_with_storage_grid_size()
    return rows_per_core * grid.x * grid.y


@pytest.mark.parametrize(
    "rows_per_core, width",
    [
        pytest.param(1, 64, id="1_row_per_core"),
        pytest.param(32, 64, id="32_rows_per_core_one_full_batch"),
        pytest.param(40, 64, id="40_rows_per_core_full_and_short_batch"),
        pytest.param(64, 64, id="64_rows_per_core_ring_filled_to_its_end"),
        pytest.param(100, 256, id="100_rows_per_core_ring_wraps"),
        pytest.param(40, 1024, id="2048_byte_rows_16_per_batch"),
        pytest.param(40, 60, id="120_byte_rows_rounded_entries"),
        pytest.param(40, 61, id="122_byte_rows_rounded_entries"),
        pytest.param(40, 40, id="80_byte_rows_rounded_entries"),
        pytest.param(7, 8000, id="16000_byte_rows_two_per_batch"),
        pytest.param(5, 16000, id="32000_byte_rows_one_per_batch"),
        pytest.param(3, 16384, id="32768_byte_rows_largest_row"),
    ],
)
@pytest.mark.parametrize(
    "source, destination",
    [
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED, id="dram_to_l1"),
        pytest.param(L1_INTERLEAVED, ttnn.DRAM_MEMORY_CONFIG, id="l1_to_dram"),
    ],
)
def test_quasar_copy_whole_rows(device, rows_per_core, width, source, destination):
    _run_copy(device, (1, 1, _rows(device, rows_per_core), width), ttnn.bfloat16, source, destination)


@pytest.mark.parametrize("rows", [7, 1], ids=["7_rows", "1_row"])
def test_quasar_copy_whole_rows_few_rows(device, rows):
    _run_copy(device, (1, 1, rows, 64), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED)


def test_quasar_copy_whole_rows_program_cache(device):
    shape = (1, 1, _rows(device, 100), 256)
    _assert_second_run_hits_the_program_cache(
        device, lambda: _run_copy(device, shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED)
    )


def test_quasar_copy_whole_rows_batch_dims(device):
    _run_copy(device, (2, 3, _rows(device, 5), 64), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32], ids=["float32", "int32"])
def test_quasar_copy_whole_rows_32bit(device, dtype):
    _run_copy(device, (1, 1, _rows(device, 100), 256), dtype, ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED)


def test_quasar_copy_whole_rows_uint8(device):
    _run_copy(device, (1, 1, _rows(device, 100), 250), ttnn.uint8, L1_INTERLEAVED, ttnn.DRAM_MEMORY_CONFIG)


def test_quasar_copy_whole_rows_preallocated_output(device):
    _run_copy(
        device,
        (1, 1, _rows(device, 100), 256),
        ttnn.bfloat16,
        ttnn.DRAM_MEMORY_CONFIG,
        L1_INTERLEAVED,
        preallocated_output=True,
    )


def test_quasar_copy_rows_too_large_for_whole_rows(device):
    _run_copy(device, (1, 1, _rows(device, 4), 20000), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED)


def _fill_l1_leaving(device, bytes_per_core):
    """Allocate an L1 tensor that leaves about `bytes_per_core` free for program buffers on every core."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    free = view.largest_contiguous_bytes_free_per_bank
    if free <= bytes_per_core:
        pytest.skip(f"only {free} bytes of L1 are free per core, the case needs to leave {bytes_per_core}")
    bf16_tile_bytes = 32 * 32 * 2
    tiles = (free - bytes_per_core) // bf16_tile_bytes * view.num_banks
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, tiles * 32)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, L1_INTERLEAVED
    )


def _programs_added_under_l1_pressure(device, call, bytes_per_core):
    """Run `call` with L1 free and again with about `bytes_per_core` of L1 left on every core. Return how many
    programs the second run added to the cache, or None when the program cache is off."""
    call()
    programs_with_l1_free = device.num_program_cache_entries()
    filler = _fill_l1_leaving(device, bytes_per_core)
    try:
        call()
        added = device.num_program_cache_entries() - programs_with_l1_free
    finally:
        ttnn.deallocate(filler)
    return added if programs_with_l1_free else None


@pytest.mark.parametrize(
    "source, destination",
    [
        pytest.param(L1_INTERLEAVED, ttnn.DRAM_MEMORY_CONFIG, id="l1_to_dram"),
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED, id="dram_to_l1"),
    ],
)
def test_quasar_copy_general_kernels_when_l1_is_short(device, source, destination):
    # Rows of 512 bytes get a ring of two 32-row batches, 32 KB. One of the two tensors lives in L1, 4 KB of it
    # per core. With 20 KB to 22 KB left per core before that tensor is allocated, the ring no longer fits and the
    # general kernels, which need about three rows of L1, still do.
    added = _programs_added_under_l1_pressure(
        device, lambda: _run_copy(device, (1, 1, _rows(device, 8), 256), ttnn.bfloat16, source, destination), 20000
    )
    assert added is None or added == 1
