# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for `ttnn.permute` of a tile-layout tensor on Quasar when both tile dimensions move.

WHAT IT COVERS
--------------
The program walks the tensor in blocks of 32 values of the dimension that becomes the output width ("X") by 32
values of the input width ("W"), and its reader fills each block one 16-value line at a time. On Quasar the
program binds a batched reader that differs from the one-line reader of the other architectures in two places,
and the cases walk both:

  - A line whose DRAM address and L1 address differ in their low six bits is read into a scratchpad and copied
    into place. That is every other line of a bfloat16 tensor in DRAM, and no line of a float32 or int32 tensor
    or of an L1 input. The reader collects those lines per block and copies them after one barrier.
  - Padding rows of a block with a zero pad value are cleared by the zero device instead of a store loop. A
    block has padding rows when X is not a multiple of 32.

Cases: X of 8 (24 padding rows in every block), of 40 (a full block and a padded one) and of 32 and 64 (no
padding); a height of 33, which reaches both halves of a tile and lines at even and odd positions; widths that
end on a full tile, in the first half of a tile (40, 70, 100, 200) and in the second (86); inputs of rank 3 and
4, which the op both sees as rank 4; X taken from the first dimension and from the second, with the output
height coming from the input height or from another dimension; float32 and int32; an L1 input; a non-zero pad
value, which keeps the store loop; a zero-padded permute directly after one that left other values in the same
buffers; the same call twice with a buffer allocated in between, so the second run is a program-cache hit that
finds its tensors at other addresses; the same call with L1 free and with L1 filled until the scratchpad with a
slot for every line no longer fits, where the program must fall back to the one-line reader and so be another
program; and an L1 input under L1 pressure, which has no misaligned line and must stay one program.

The cases are skipped on other architectures, whose reader this change leaves alone.

WHAT IT VALIDATES
-----------------
permute moves values without changing them, so the output must equal `torch.permute` of the input bit for bit,
and every padding element of the output must hold the pad value.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_permute_tiled_generic.py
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
    if dtype == ttnn.int32:
        return torch.randint(-1000, 1000, shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.randn(shape, dtype=torch.float32)
    return torch.randn(shape).to(torch.bfloat16)


def _run_permute(device, shape, dims, dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG, pad_value=None):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("the cases cover a reader that only Quasar builds")
    torch.manual_seed(next(_seeds))
    x = _random_input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)

    if pad_value is None:
        out = ttnn.permute(tt_in, dims, memory_config=memory_config)
    else:
        out = ttnn.permute(tt_in, dims, memory_config=memory_config, pad_value=pad_value)

    expected = x.permute(*dims)
    assert out.layout == ttnn.TILE_LAYOUT
    got = ttnn.to_torch(out)
    assert tuple(got.shape) == tuple(expected.shape)
    assert torch.equal(got.to(expected.dtype), expected)

    padded = out.cpu().to_torch_with_padded_shape()
    is_padding = torch.ones(padded.shape, dtype=torch.bool)
    is_padding[tuple(slice(0, n) for n in expected.shape)] = False
    fill = torch.tensor(0.0 if pad_value is None else pad_value).to(padded.dtype)
    assert torch.all(padded[is_padding] == fill)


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


@pytest.mark.parametrize(
    "shape, dims, dtype",
    [
        pytest.param((8, 6, 200), (1, 2, 0), ttnn.bfloat16, id="x_8_padding_rows_in_every_block"),
        pytest.param((40, 3, 64), (1, 2, 0), ttnn.bfloat16, id="x_40_full_block_then_padded_block"),
        pytest.param((32, 2, 96), (1, 2, 0), ttnn.bfloat16, id="x_32_no_padding"),
        pytest.param((64, 5, 40), (1, 2, 0), ttnn.bfloat16, id="x_64_two_full_blocks_width_in_first_half_tile"),
        pytest.param((1, 16, 33, 86), (0, 2, 3, 1), ttnn.bfloat16, id="rank_4_height_33_width_in_second_half_tile"),
        pytest.param((2, 8, 6, 100), (0, 2, 3, 1), ttnn.bfloat16, id="rank_4_batch_of_two"),
        pytest.param((6, 4, 40, 70), (1, 2, 3, 0), ttnn.bfloat16, id="rank_4_x_from_first_dimension"),
        pytest.param((2, 40, 8, 70), (0, 3, 2, 1), ttnn.bfloat16, id="rank_4_output_height_is_input_height"),
        pytest.param((8, 6, 200), (1, 2, 0), ttnn.float32, id="float32_no_misaligned_line"),
        pytest.param((8, 33, 70), (1, 2, 0), ttnn.int32, id="int32"),
    ],
)
def test_quasar_permute_tiled_generic_dram(device, shape, dims, dtype):
    _run_permute(device, shape, dims, dtype)


def test_quasar_permute_tiled_generic_l1(device):
    _run_permute(device, (8, 6, 200), (1, 2, 0), memory_config=L1_INTERLEAVED)


def test_quasar_permute_tiled_generic_nonzero_pad_value(device):
    _run_permute(device, (8, 6, 200), (1, 2, 0), pad_value=3.5)


def test_quasar_permute_tiled_generic_zero_padding_after_other_values(device):
    # The unpadded permute and the one padded with 3.5 leave other values in the buffers the zero-padded one reuses.
    _run_permute(device, (32, 2, 96), (1, 2, 0))
    _run_permute(device, (8, 6, 200), (1, 2, 0), pad_value=3.5)
    _run_permute(device, (8, 6, 200), (1, 2, 0))


def test_quasar_permute_tiled_generic_program_cache(device):
    _assert_second_run_hits_the_program_cache(device, lambda: _run_permute(device, (8, 6, 200), (1, 2, 0)))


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


def test_quasar_permute_tiled_generic_one_line_reader_when_l1_is_short(device):
    # A bfloat16 input in DRAM has misaligned lines. With L1 free the reader gets a scratchpad slot for every line
    # of a block, about 4 KB. With 14 KB to 16 KB left per core the three two-tile rings still fit and that
    # scratchpad does not, so the program is built with the reader that bounces one line at a time.
    added = _programs_added_under_l1_pressure(device, lambda: _run_permute(device, (8, 6, 200), (1, 2, 0)), 14000)
    assert added is None or added == 1


def test_quasar_permute_tiled_generic_aligned_input_ignores_l1(device):
    # An L1 input has no misaligned line, so the program has no scratchpad and must not ask about L1. On the CI
    # grid the input and the output take about 10 KB of L1 per core; what is left of the 24.5 KB holds the rings
    # and would not hold a scratchpad with a slot for every line.
    added = _programs_added_under_l1_pressure(
        device, lambda: _run_permute(device, (8, 2, 32), (1, 2, 0), memory_config=L1_INTERLEAVED), 24500
    )
    assert added is None or added == 0
