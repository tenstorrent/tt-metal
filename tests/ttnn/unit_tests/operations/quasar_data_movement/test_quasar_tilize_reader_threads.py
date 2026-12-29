# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for `ttnn.tilize` on Quasar (interleaved input, default multi-core program).

WHAT IT COVERS
--------------
On Quasar this program can share the row reads of a block (one block = one row of tiles across the tensor
width) between two data-movement cores, each waiting on its own NoC transaction ID, and can write each finished
block with one barrier instead of tile by tile.

A second reader is added when a core holds 4 or more blocks, the block is small enough for the place the input
lives in (64 KB from L1, 2 tiles from DRAM), and two blocks fit in L1 (no case reaches the L1 limit). The writer
takes one barrier per block from 8 tiles per block, and into L1 from 2 tiles when there are two readers. A block
that gets one reader and the tile-by-tile writer runs the kernels of the other architectures. The cases walk
these choices:

  - 1, 2, 3, 4 and 8 blocks per core, which get 1, 1, 1, 2 and 2 readers from L1; from DRAM only the 8-block
    case, whose blocks are 2 tiles wide, gets 2;
  - a last core that holds 3 blocks while the other cores hold 4, and one that holds 1, where the second reader
    thread of that core has no block to read. The second split needs 4 or more cores and is skipped on the
    2-cluster CI grid;
  - L1 blocks of 32 KB and 64 KB, which get two readers, and of 80 KB, which gets one and the one-barrier
    writer; 1-tile blocks, which get two readers and keep the tile-by-tile writer;
  - DRAM blocks of 64 KB to 1 MB, which get one reader and the one-barrier writer;
  - float32 and int32, whose tiles are twice the size of bfloat16 tiles, and 8 blocks per core of two float32
    tiles from DRAM, which get two readers and the tile-by-tile writer;
  - input and output in different memories, which the reader count and the writer choice read separately;
  - L1 almost full: the same call first with L1 free, which builds the two-reader program, and then with too
    little L1 left for its rings, which must build the one-reader program and not reuse the cached one; and a
    call with 2 blocks per core, which runs one reader whatever L1 holds, so the cached program must be reused.

Together the cases run all four kernel pairings: the other architectures' kernels, one Quasar reader with the
one-barrier writer, and two readers with either writer. The tests only check the data; which kernels a case
compiles can be read from the JIT cache of a run.

The block-count and data-type cases run with the tensors in DRAM and in L1.

Tensor heights follow the device grid, so every case gives each core the stated number of blocks on the
2-cluster CI grid (TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2") and on a full grid alike. Every case is
skipped on other architectures.

WHAT IT VALIDATES
-----------------
tilize moves values without changing them, so the output must equal the input bit for bit.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_tilize_reader_threads.py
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


def _run_tilize(
    device, blocks_per_core, last_core_blocks, width_tiles, dtype, memory_config, output_memory_config=None
):
    """Tilize a tensor `width_tiles` wide whose blocks split as `blocks_per_core` on every core but the last."""
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    num_blocks = (num_cores - 1) * blocks_per_core + last_core_blocks
    if -(-num_blocks // num_cores) != blocks_per_core:
        pytest.skip(
            f"{num_blocks} blocks over {num_cores} cores do not split as {blocks_per_core} and {last_core_blocks}"
        )
    shape = (1, 1, num_blocks * TILE, width_tiles * TILE)

    torch.manual_seed(0)
    x = _random_input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)

    out = ttnn.tilize(tt_in, memory_config=output_memory_config or memory_config)

    assert out.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == shape
    assert torch.equal(got.to(x.dtype), x)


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


# (blocks on every core but the last, blocks on the last core, block width in tiles)
_FOUR_BLOCKS = (4, 4, 4)
_LAST_CORE_SHORT = (4, 3, 8)
_MEMORY_CONFIGS = pytest.mark.parametrize(
    "memory_config", [ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED], ids=["dram", "l1"]
)


@pytest.mark.parametrize(
    "blocks_per_core, last_core_blocks, width_tiles",
    [
        pytest.param(1, 1, 2, id="1_block_per_core"),
        pytest.param(2, 2, 4, id="2_blocks_per_core"),
        pytest.param(3, 3, 4, id="3_blocks_per_core"),
        pytest.param(*_FOUR_BLOCKS, id="4_blocks_per_core"),
        pytest.param(8, 8, 2, id="8_blocks_per_core"),
        pytest.param(*_LAST_CORE_SHORT, id="last_core_3_blocks_of_4"),
        pytest.param(4, 1, 4, id="last_core_1_block_of_4"),
    ],
)
@_MEMORY_CONFIGS
def test_quasar_tilize_blocks_per_core(device, blocks_per_core, last_core_blocks, width_tiles, memory_config):
    _run_tilize(device, blocks_per_core, last_core_blocks, width_tiles, ttnn.bfloat16, memory_config)


@pytest.mark.parametrize(
    "width_tiles",
    [
        pytest.param(32, id="64_kb_blocks_one_reader"),
        pytest.param(64, id="128_kb_blocks_one_reader"),
        pytest.param(256, id="512_kb_blocks_one_reader"),
        pytest.param(512, id="1_mb_blocks_one_reader"),
    ],
)
def test_quasar_tilize_wide_rows(device, width_tiles):
    _run_tilize(device, 4, 4, width_tiles, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "blocks_per_core, width_tiles",
    [
        pytest.param(8, 1, id="1_tile_blocks_two_readers"),
        pytest.param(4, 16, id="32_kb_blocks_two_readers"),
        pytest.param(4, 32, id="64_kb_blocks_two_readers"),
        pytest.param(4, 40, id="80_kb_blocks_one_reader"),
    ],
)
def test_quasar_tilize_l1_block_sizes(device, blocks_per_core, width_tiles):
    _run_tilize(device, blocks_per_core, blocks_per_core, width_tiles, ttnn.bfloat16, L1_INTERLEAVED)


@pytest.mark.parametrize(
    "memory_config, output_memory_config",
    [
        pytest.param(ttnn.DRAM_MEMORY_CONFIG, L1_INTERLEAVED, id="dram_to_l1"),
        pytest.param(L1_INTERLEAVED, ttnn.DRAM_MEMORY_CONFIG, id="l1_to_dram"),
    ],
)
def test_quasar_tilize_mixed_placement(device, memory_config, output_memory_config):
    _run_tilize(device, 4, 4, 2, ttnn.bfloat16, memory_config, output_memory_config)


def test_quasar_tilize_two_tile_float32_blocks(device):
    _run_tilize(device, 8, 8, 2, ttnn.float32, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32], ids=["float32", "int32"])
@pytest.mark.parametrize(
    "blocks_per_core, last_core_blocks, width_tiles",
    [
        pytest.param(*_FOUR_BLOCKS, id="4_blocks_per_core"),
        pytest.param(*_LAST_CORE_SHORT, id="last_core_3_blocks_of_4"),
    ],
)
@_MEMORY_CONFIGS
def test_quasar_tilize_32bit(device, blocks_per_core, last_core_blocks, width_tiles, dtype, memory_config):
    _run_tilize(device, blocks_per_core, last_core_blocks, width_tiles, dtype, memory_config)


def _tilize_64_kb_blocks_from_l1(device, blocks_per_core):
    """Return a call that tilizes an L1 tensor of 64 KB blocks, `blocks_per_core` on every core, into DRAM."""
    width_tiles = 32
    grid = device.compute_with_storage_grid_size()
    shape = (1, 1, grid.x * grid.y * blocks_per_core * TILE, width_tiles * TILE)
    torch.manual_seed(0)
    x = _random_input(shape, ttnn.bfloat16)
    tt_in = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=L1_INTERLEAVED
    )

    def tilize_and_check():
        out = ttnn.tilize(tt_in, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert torch.equal(ttnn.to_torch(out).to(x.dtype), x)
        ttnn.deallocate(out)

    return tilize_and_check


def test_quasar_tilize_second_reader_needs_free_l1(device):
    # Two readers keep 192 KB of rings, one reader 128 KB.
    added = _programs_added_under_l1_pressure(device, _tilize_64_kb_blocks_from_l1(device, 4), 160 * 1024)
    assert added is None or added > 0


def test_quasar_tilize_one_reader_program_ignores_l1(device):
    added = _programs_added_under_l1_pressure(device, _tilize_64_kb_blocks_from_l1(device, 2), 160 * 1024)
    assert added is None or added == 0
