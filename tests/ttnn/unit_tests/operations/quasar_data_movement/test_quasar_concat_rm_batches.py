# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for `ttnn.concat` of interleaved ROW_MAJOR tensors on Quasar (general program).

WHAT IT COVERS
--------------
On Quasar this program reads up to 8 sticks per barrier into a DFB of two batches, once there are more
than 3 sticks per core of the grid and the inputs' runs average at least 2 sticks; below that it reads one stick per barrier. A batch also ends
at the end of an input's run, at the last DFB entry and at the core's last stick. The cases walk the paths where these
disagree:

  - 3, 4, 7, 16 and 21 sticks per core from a concat along the height;
  - runs of 3 and 5 sticks per input, and three inputs of different sizes on a leading dimension;
  - concatenation along the width, where one DFB entry holds a stick of every input;
  - sticks shorter than their aligned DFB entry;
  - sticks of 6 KB, 12 KB and 20 KB, which are read 4, 2 and 1 per barrier;
  - float32, int32 and uint8, and tensors in L1;
  - the same call twice with a buffer allocated in between, so the second launch finds its tensors elsewhere and
    must start at the first DFB entry again;
  - the same call with L1 free and with too little L1 left for the 64 KB DFB, which must build another program;
  - calls that do not batch (20 KB sticks, 3 sticks per core, runs of one stick) under the same L1 pressure, which
    must reuse their program;
  - `sub_core_grids`, whose cores and not the grid's decide whether a core has enough sticks, and sharded
    inputs or outputs, which never batch.

Stick counts follow the device grid, so every core gets the stated number of sticks on the 2-cluster CI grid
(TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2") and on a full grid alike. Other architectures skip every case.

WHAT IT VALIDATES
-----------------
concat moves values without changing them, so the output must equal `torch.cat` of the inputs bit for bit.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_concat_rm_batches.py
"""

import itertools

import pytest
import torch

import ttnn

# Every case uses the same device configuration, so the module opens the device once.
pytestmark = pytest.mark.use_module_device

L1_INTERLEAVED = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

# A new seed for every call, so that a kernel that writes nothing cannot pass on what an earlier case left in memory.
_seeds = itertools.count(1)


@pytest.fixture(autouse=True)
def _quasar_only(device):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("the cases check program plans that only Quasar builds")


def _num_cores(device):
    grid = device.compute_with_storage_grid_size()
    return grid.x * grid.y


def _random_input(shape, dtype):
    if dtype == ttnn.int32:
        return torch.randint(-1000, 1000, shape, dtype=torch.int32)
    if dtype == ttnn.uint8:
        return torch.randint(0, 256, shape, dtype=torch.uint8)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape).to(torch.bfloat16)


def _check_concat(
    device,
    shapes,
    dim,
    dtype=ttnn.bfloat16,
    memory_config=ttnn.DRAM_MEMORY_CONFIG,
    output_memory_config=None,
    **concat_args,
):
    torch.manual_seed(next(_seeds))
    parts = [_random_input(shape, dtype) for shape in shapes]
    tt_parts = [
        ttnn.from_torch(p, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)
        for p in parts
    ]
    out = ttnn.concat(tt_parts, dim=dim, memory_config=output_memory_config or memory_config, **concat_args)

    assert out.layout == ttnn.ROW_MAJOR_LAYOUT
    expected = torch.cat(parts, dim=dim)
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == tuple(expected.shape)
    assert torch.equal(got.to(expected.dtype), expected)


@pytest.mark.parametrize("sticks_per_core", [3, 4, 7, 16, 21])
def test_quasar_concat_rm_height(device, sticks_per_core):
    # The inputs split the sticks unevenly, so one core reads the end of the first input and the start of the second.
    sticks = sticks_per_core * _num_cores(device)
    first = sticks // 2 - 1
    _check_concat(device, [(1, 1, first, 64), (1, 1, sticks - first, 64)], 2)


@pytest.mark.parametrize(
    "heights, dim",
    [
        pytest.param([3, 5], 2, id="runs_of_3_and_5_sticks"),
        pytest.param([1, 2, 1], 1, id="three_inputs_on_dim_1"),
    ],
)
def test_quasar_concat_rm_runs(device, heights, dim):
    outer = 3 * _num_cores(device)
    shapes = [(outer, 1, h, 64) if dim == 2 else (outer, h, 5, 64) for h in heights]
    _check_concat(device, shapes, dim)


@pytest.mark.parametrize("sticks_per_core", [1, 21])
def test_quasar_concat_rm_width(device, sticks_per_core):
    sticks = sticks_per_core * _num_cores(device)
    _check_concat(device, [(1, 1, sticks, 32), (1, 1, sticks, 96), (1, 1, sticks, 64)], 3)


@pytest.mark.parametrize("dim", [2, 3], ids=["height", "width"])
def test_quasar_concat_rm_stick_shorter_than_entry(device, dim):
    # 50 bfloat16 values are 100 bytes, in a DFB entry of 128. Only the last input of a width concat may be unaligned.
    sticks = 11 * _num_cores(device)
    shapes = [(1, 1, sticks, 50), (1, 1, sticks, 50)] if dim == 2 else [(1, 1, sticks, 32), (1, 1, sticks, 18)]
    _check_concat(device, shapes, dim)


@pytest.mark.parametrize("width", [3072, 6144, 10240], ids=["6KB", "12KB", "20KB"])
def test_quasar_concat_rm_wide_sticks(device, width):
    sticks = 5 * _num_cores(device)
    _check_concat(device, [(1, 1, sticks, width), (1, 1, 2 * sticks, width)], 2)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32, ttnn.uint8], ids=["float32", "int32", "uint8"])
@pytest.mark.parametrize("dim", [2, 3], ids=["height", "width"])
def test_quasar_concat_rm_other_dtypes(device, dtype, dim):
    sticks = 11 * _num_cores(device)
    _check_concat(device, [(1, 1, sticks, 64), (1, 1, sticks, 64)], dim, dtype)


@pytest.mark.parametrize("dim", [2, 3], ids=["height", "width"])
def test_quasar_concat_rm_l1(device, dim):
    sticks = 11 * _num_cores(device)
    _check_concat(device, [(1, 1, sticks, 64), (1, 1, sticks, 64)], dim, memory_config=L1_INTERLEAVED)


@pytest.mark.parametrize("dim", [2, 3], ids=["height", "width"])
def test_quasar_concat_rm_program_cache(device, dim):
    # 22 or 11 sticks per core end the first launch in the middle of the 16-entry DFB.
    sticks = 11 * _num_cores(device)
    shapes = [(1, 1, sticks, 64), (1, 1, sticks, 64)]
    _check_concat(device, shapes, dim)
    entries = device.num_program_cache_entries()
    spacer = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, 96)), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    _check_concat(device, shapes, dim)
    assert device.num_program_cache_entries() == entries
    ttnn.deallocate(spacer)


def _programs_added_under_l1_pressure(device, call, bytes_per_core):
    """Run `call` with L1 free and again with about `bytes_per_core` of L1 left on every core. Return how many
    programs the second run added to the cache, or None when the program cache is off."""
    call()
    programs_with_l1_free = device.num_program_cache_entries()
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    free = view.largest_contiguous_bytes_free_per_bank
    if free <= bytes_per_core:
        pytest.skip(f"only {free} bytes of L1 are free per core, the case needs to leave {bytes_per_core}")
    tiles = (free - bytes_per_core) // 2048 * view.num_banks
    filler = ttnn.allocate_tensor_on_device(
        ttnn.Shape((1, 1, 32, tiles * 32)), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, L1_INTERLEAVED
    )
    try:
        call()
        added = device.num_program_cache_entries() - programs_with_l1_free
    finally:
        ttnn.deallocate(filler)
    return added if programs_with_l1_free else None


@pytest.mark.parametrize("dim", [2, 3], ids=["height", "width"])
def test_quasar_concat_rm_batches_need_free_l1(device, dim):
    # The busiest core has 4 output sticks of 4 KB, which get a 64 KB DFB, or 8 KB when they are not batched.
    sticks = 3 * _num_cores(device) + 1
    shapes = [(1, 1, sticks - 1, 2048), (1, 1, 1, 2048)] if dim == 2 else [(1, 1, sticks, 1024)] * 2
    added = _programs_added_under_l1_pressure(device, lambda: _check_concat(device, shapes, dim), 20 * 1024)
    assert added is None or added == 1


@pytest.mark.parametrize(
    "case, bytes_per_core",
    [
        pytest.param("20KB_sticks", 48 * 1024, id="20KB_sticks"),
        pytest.param("3_sticks_per_core", 20 * 1024, id="3_sticks_per_core"),
        pytest.param("runs_of_one_stick", 20 * 1024, id="runs_of_one_stick"),
    ],
)
def test_quasar_concat_rm_unbatched_program_ignores_l1(device, case, bytes_per_core):
    cores = _num_cores(device)
    shapes = {
        "20KB_sticks": [(1, 1, 2 * cores, 10240)] * 2,
        "3_sticks_per_core": [(1, 1, 2 * cores, 2048), (1, 1, cores, 2048)],
        "runs_of_one_stick": [(4 * cores, 1, 1, 2048)] * 2,
    }[case]
    added = _programs_added_under_l1_pressure(device, lambda: _check_concat(device, shapes, 2), bytes_per_core)
    assert added is None or added == 0


def test_quasar_concat_rm_sub_core_grids(device):
    # 4 sticks on one core are batched, spread over a grid of 2 or more cores they would not be.
    one_core = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    shapes = [(1, 1, 2, 2048)] * 2
    added = _programs_added_under_l1_pressure(
        device, lambda: _check_concat(device, shapes, 2, sub_core_grids=one_core), 20 * 1024
    )
    assert added is None or added == 1


def test_quasar_concat_rm_sharded_output_ignores_l1(device):
    grid = device.compute_with_storage_grid_size()
    sharded = ttnn.create_sharded_memory_config(
        (4, 2048),
        core_grid=ttnn.CoreGrid(y=grid.y, x=grid.x),
        strategy=ttnn.ShardStrategy.HEIGHT,
        use_height_and_width_as_shard_shape=True,
    )
    shapes = [(1, 1, 2 * _num_cores(device), 2048)] * 2
    added = _programs_added_under_l1_pressure(
        device, lambda: _check_concat(device, shapes, 2, output_memory_config=sharded), 48 * 1024
    )
    assert added is None or added == 0


def test_quasar_concat_rm_dram_sharded_inputs_ignore_l1(device):
    banks = device.dram_grid_size()
    sticks_per_bank = 2 * _num_cores(device)
    dram_banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks.x - 1, banks.y - 1))})
    sharded = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.DRAM,
        ttnn.ShardSpec(dram_banks, (sticks_per_bank, 2048), ttnn.ShardOrientation.ROW_MAJOR),
    )
    shapes = [(1, 1, sticks_per_bank * banks.x * banks.y, 2048)] * 2
    added = _programs_added_under_l1_pressure(
        device,
        lambda: _check_concat(device, shapes, 2, memory_config=sharded, output_memory_config=ttnn.DRAM_MEMORY_CONFIG),
        20 * 1024,
    )
    assert added is None or added == 0
