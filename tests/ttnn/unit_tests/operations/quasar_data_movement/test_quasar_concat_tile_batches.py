# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for `ttnn.concat` of interleaved tile-layout tensors on Quasar (general program).

WHAT IT COVERS
--------------
On Quasar this program moves tiles in batches: the reader takes one barrier per batch of consecutive tiles of one
input, at most 16 KB (8 bfloat16 tiles, 4 float32 or int32 tiles, 16 uint8 tiles), and the writer one barrier
per batch of that size. The staging ring holds two batches, and a reader batch also ends where
the ring wraps. The cases walk the paths where the runs, the batches and the ring wrap can disagree:

  - concatenation along the height, where a core reads one long run that fills the ring more than once;
  - concatenation along the width with inputs 3 and 5 tiles wide, so runs of 3 and 5 tiles alternate and reader
    batches start at ring positions that are not multiples of the writer's batch;
  - concatenation along the width with inputs 1 and 12 tiles wide, where a run is longer than a batch;
  - three inputs of different sizes along a leading dimension;
  - an output of 6 tiles, fewer per core than one batch;
  - float32 and int32, whose batches are half as many tiles, and tensors in L1;
  - uint8, whose batches are 16 tiles, with runs of 1 and 20 tiles;
  - the same call twice with a buffer allocated in between, so the second run is a program-cache hit that finds
    its tensors at other addresses; its second launch must start at the ring's first entry again, or a batch
    would straddle the ring end;
  - the same call with L1 free and with L1 filled until the two-batch ring no longer fits, where the program must
    fall back to the per-tile kernels and so be another program;
  - a row-major concat under the same L1 pressure, which never batches and must stay one program.

Every case takes the general program. The shapes are fixed, so the runs, batches and ring wraps above are reached
on the 2-cluster CI grid (TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2"); on a full grid every core gets one or
two tiles and the cases only check the result. The cases are skipped on other architectures, whose kernels this
change leaves alone.

WHAT IT VALIDATES
-----------------
concat moves values without changing them, so the output must equal `torch.cat` of the inputs bit for bit.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_concat_tile_batches.py
"""

import itertools

import pytest
import torch

import ttnn

# Every case uses the same device configuration, so the module opens the device once.
pytestmark = pytest.mark.use_module_device

TILE = 32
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


def _run_concat(device, shapes, dim, dtype, memory_config, layout=ttnn.TILE_LAYOUT):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("the cases cover kernels that only Quasar builds")
    torch.manual_seed(next(_seeds))
    parts = [_random_input(shape, dtype) for shape in shapes]
    tt_parts = [
        ttnn.from_torch(p, dtype=dtype, layout=layout, device=device, memory_config=memory_config) for p in parts
    ]
    out = ttnn.concat(tt_parts, dim=dim, memory_config=memory_config)

    expected = torch.cat(parts, dim=dim)
    assert out.layout == layout
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == tuple(expected.shape)
    assert torch.equal(got.to(expected.dtype), expected)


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


@pytest.mark.parametrize(
    "shapes, dim",
    [
        pytest.param([(1, 1, 8 * TILE, 4 * TILE), (1, 1, 8 * TILE, 4 * TILE)], 2, id="height_two_equal_inputs"),
        pytest.param([(1, 1, 6 * TILE, 3 * TILE), (1, 1, 6 * TILE, 5 * TILE)], 3, id="width_runs_of_3_and_5_tiles"),
        pytest.param([(1, 1, 4 * TILE, 1 * TILE), (1, 1, 4 * TILE, 12 * TILE)], 3, id="width_runs_of_1_and_12_tiles"),
        pytest.param(
            [(1, 1, 2 * TILE, 4 * TILE), (1, 3, 2 * TILE, 4 * TILE), (1, 2, 2 * TILE, 4 * TILE)],
            1,
            id="three_unequal_inputs_on_dim_1",
        ),
        pytest.param([(1, 1, 1 * TILE, 3 * TILE), (1, 1, 1 * TILE, 3 * TILE)], 2, id="6_output_tiles"),
    ],
)
def test_quasar_concat_tile_batches(device, shapes, dim):
    _run_concat(device, shapes, dim, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32], ids=["float32", "int32"])
def test_quasar_concat_tile_batches_32bit(device, dtype):
    _run_concat(device, [(1, 1, 6 * TILE, 3 * TILE), (1, 1, 6 * TILE, 5 * TILE)], 3, dtype, ttnn.DRAM_MEMORY_CONFIG)


def test_quasar_concat_tile_batches_uint8(device):
    _run_concat(
        device, [(1, 1, 4 * TILE, 1 * TILE), (1, 1, 4 * TILE, 20 * TILE)], 3, ttnn.uint8, ttnn.DRAM_MEMORY_CONFIG
    )


def test_quasar_concat_tile_batches_program_cache(device):
    # 26 tiles per core on the CI grid: a launch ends 10 entries into the 16-entry ring, so the next launch cuts
    # its batches in the wrong places unless it starts at the first entry again.
    shapes = [(1, 1, 4 * TILE, 1 * TILE), (1, 1, 4 * TILE, 12 * TILE)]
    _assert_second_run_hits_the_program_cache(
        device, lambda: _run_concat(device, shapes, 3, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    )


def test_quasar_concat_tile_batches_l1(device):
    _run_concat(device, [(1, 1, 6 * TILE, 3 * TILE), (1, 1, 6 * TILE, 5 * TILE)], 3, ttnn.bfloat16, L1_INTERLEAVED)


def _fill_l1_leaving(device, bytes_per_core):
    """Allocate an L1 tensor that leaves about `bytes_per_core` free for program buffers on every core."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    free = view.largest_contiguous_bytes_free_per_bank
    if free <= bytes_per_core:
        pytest.skip(f"only {free} bytes of L1 are free per core, the case needs to leave {bytes_per_core}")
    bf16_tile_bytes = TILE * TILE * 2
    tiles = (free - bytes_per_core) // bf16_tile_bytes * view.num_banks
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, TILE, tiles * TILE)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, L1_INTERLEAVED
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


def test_quasar_concat_per_tile_kernels_when_l1_is_short(device):
    # bfloat16 tiles get a ring of two 8-tile batches, 32 KB. With 20 KB to 22 KB of L1 left per core the ring no
    # longer fits and the per-tile kernels, whose ring is two tiles, still do. The tensors live in DRAM, so the
    # filler is the only thing that changes between the two calls.
    added = _programs_added_under_l1_pressure(
        device,
        lambda: _run_concat(
            device, [(1, 1, 6 * TILE, 3 * TILE), (1, 1, 6 * TILE, 5 * TILE)], 3, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG
        ),
        20000,
    )
    assert added is None or added == 1


def test_quasar_concat_row_major_program_ignores_l1(device):
    added = _programs_added_under_l1_pressure(
        device,
        lambda: _run_concat(
            device,
            [(1, 1, 64, 96), (1, 1, 64, 160)],
            3,
            ttnn.bfloat16,
            ttnn.DRAM_MEMORY_CONFIG,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        ),
        20000,
    )
    assert added is None or added == 0
