# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for `ttnn.reshape` of a TILE-layout tensor on Quasar when the reshape moves data.

WHAT IT COVERS
--------------
On Quasar this program runs up to three reader/writer pairs on every core: one for each output tile of the
busiest core, three at most. It deals a core's output tiles to the pairs in contiguous chunks, the first pairs
taking one tile more when the count does not divide evenly. A pair whose chunk is empty exits at once. The cases
walk the pair count and the deal, counted in output tiles per core:

  - 1: a single pair, the program Wormhole and Blackhole run;
  - 2: two pairs, one tile each;
  - 3: three pairs, one tile each;
  - 4 and 7: three pairs with uneven chunks (2, 1, 1 and 3, 2, 2);
  - half of the cores hold 2 tiles and the other half 1: two pairs, and on the cores with 1 tile the second
    pair exits empty.

Further cases use the 32-bit data types and keep the tensors in L1. The last cases run with L1 almost full:

  - the same reshape first with L1 free, which builds three pairs, and then with too little L1 left for their
    buffers, which must build the single pair and not reuse the cached program;
  - one output tile per core, which runs a single pair whatever L1 holds, so the cached program must be reused;
  - four output tiles per core of one element each. A page with one copy segment is too little work for a
    second pair, so this too runs a single pair whatever L1 holds;
  - a tensor whose last dimension is 1. Its mapping page is 20 KB, larger than a page with one segment per tile
    element, and the pair count must follow that real size: three pairs with L1 free, fewer when they no longer
    fit.

Every case but the last two folds a tensor a few tile rows high into one tile row, which changes the last dimension,
so the reshape cannot be a view. Shapes follow the device grid, so every case gives the cores the stated number
of tiles on the 2-cluster CI grid (TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2") and on a full grid alike. Every
case is skipped on other architectures.

WHAT IT VALIDATES
-----------------
reshape moves values without changing them, so the output must equal the torch reshape bit for bit.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_reshape_tiled_pairs.py
"""

import pytest
import torch

import ttnn

# Every case uses the same device configuration, so the module opens the device once.
pytestmark = pytest.mark.use_module_device

TILE = 32
L1_INTERLEAVED = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)


@pytest.fixture(autouse=True)
def _quasar_only(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("the cases check program plans that only Quasar builds")


def _random_input(shape, dtype):
    if dtype == ttnn.int32:
        return torch.randint(-1000, 1000, shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape).to(torch.bfloat16)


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


def _run_reshape(device, input_tile_rows, output_tiles_times_two_per_core, dtype, memory_config):
    """Fold `input_tile_rows` tile rows into one. The output is one tile row holding
    `output_tiles_times_two_per_core / 2` tiles per core on average: 3 means half the cores get 2 and half get 1."""
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    output_tiles = output_tiles_times_two_per_core * num_cores // 2
    if (output_tiles_times_two_per_core * num_cores) % 2 or output_tiles % input_tile_rows:
        pytest.skip(f"{num_cores} cores do not split into the tile counts this case needs")
    input_width_tiles = output_tiles // input_tile_rows
    shape = (1, 1, input_tile_rows * TILE, input_width_tiles * TILE)
    new_shape = (1, 1, TILE, output_tiles * TILE)
    _check_reshape(device, shape, new_shape, dtype, memory_config)


def _check_reshape(device, shape, new_shape, dtype, memory_config):
    torch.manual_seed(0)
    x = _random_input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)

    out = ttnn.reshape(tt_in, new_shape, memory_config=memory_config)

    assert out.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == new_shape
    assert torch.equal(got.to(x.dtype), x.reshape(new_shape))


@pytest.mark.parametrize(
    "input_tile_rows, output_tiles_times_two_per_core",
    [
        pytest.param(2, 2, id="1_tile_per_core_single_pair"),
        pytest.param(2, 4, id="2_tiles_per_core_two_pairs"),
        pytest.param(2, 6, id="3_tiles_per_core_one_each"),
        pytest.param(2, 8, id="4_tiles_per_core_uneven_chunks"),
        pytest.param(2, 14, id="7_tiles_per_core_uneven_chunks"),
        pytest.param(3, 3, id="cores_with_2_and_with_1_tile"),
    ],
)
def test_quasar_reshape_tiled_tiles_per_core(device, input_tile_rows, output_tiles_times_two_per_core):
    _run_reshape(device, input_tile_rows, output_tiles_times_two_per_core, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32], ids=["float32", "int32"])
@pytest.mark.parametrize(
    "input_tile_rows, output_tiles_times_two_per_core",
    [
        pytest.param(2, 4, id="2_tiles_per_core_two_pairs"),
        pytest.param(2, 14, id="7_tiles_per_core_uneven_chunks"),
    ],
)
def test_quasar_reshape_tiled_32bit(device, input_tile_rows, output_tiles_times_two_per_core, dtype):
    _run_reshape(device, input_tile_rows, output_tiles_times_two_per_core, dtype, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "input_tile_rows, output_tiles_times_two_per_core",
    [
        pytest.param(2, 2, id="1_tile_per_core_single_pair"),
        pytest.param(2, 14, id="7_tiles_per_core_uneven_chunks"),
    ],
)
def test_quasar_reshape_tiled_l1(device, input_tile_rows, output_tiles_times_two_per_core):
    _run_reshape(device, input_tile_rows, output_tiles_times_two_per_core, ttnn.bfloat16, L1_INTERLEAVED)


def test_quasar_reshape_tiled_pairs_need_free_l1(device):
    added = _programs_added_under_l1_pressure(
        device, lambda: _run_reshape(device, 2, 14, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG), 10 * 1024
    )
    assert added is None or added > 0


def test_quasar_reshape_tiled_single_pair_program_ignores_l1(device):
    added = _programs_added_under_l1_pressure(
        device, lambda: _run_reshape(device, 2, 2, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG), 10 * 1024
    )
    assert added is None or added == 0


def test_quasar_reshape_tiled_few_segments_program_ignores_l1(device):
    grid = device.compute_with_storage_grid_size()
    output_tiles = 4 * grid.x * grid.y
    shape, new_shape = (1, output_tiles, 1), (output_tiles, 1, 1)
    added = _programs_added_under_l1_pressure(
        device, lambda: _check_reshape(device, shape, new_shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG), 10 * 1024
    )
    assert added is None or added == 0


@pytest.mark.parametrize(
    "bytes_per_core",
    [
        pytest.param(68 * 1024, id="68_kb_left_fits_two_pairs"),
        pytest.param(44 * 1024, id="44_kb_left_fits_one_pair"),
    ],
)
def test_quasar_reshape_tiled_large_mapping_page_follows_free_l1(device, bytes_per_core):
    # Three output tiles per core, each drawing on 40 input tiles: a 20 KB mapping page, 24 KB of buffers per pair.
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    if num_cores % 2:
        pytest.skip(f"{num_cores} cores do not split into three output tiles per core")
    channels = 3 * num_cores // 2
    shape, new_shape = (channels, 40 * TILE, 1), (channels, TILE, 40)
    added = _programs_added_under_l1_pressure(
        device,
        lambda: _check_reshape(device, shape, new_shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG),
        bytes_per_core,
    )
    assert added is None or added > 0
