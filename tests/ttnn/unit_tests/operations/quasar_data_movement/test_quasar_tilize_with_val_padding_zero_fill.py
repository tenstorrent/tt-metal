# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
Edge-path coverage for `ttnn.tilize_with_val_padding` on Quasar (interleaved input).

WHAT IT COVERS
--------------
On Quasar the readers of the default program and of the block program write zero padding with the zero device:
a block that has padding is cleared in one transaction before its rows are read into it. A non-zero pad value
is still stored word by word. The cases walk the kinds of padding a block can have, in both programs:

  - rows only, columns only, and both;
  - a tensor of one row, whose single block is almost all padding;
  - tile rows that are padding from top to bottom (an output taller than the input needs);
  - several blocks per core (on the CI grid), so a block's padding lands on memory the previous block left its
    data in;
  - a leading batch dimension;
  - float32 and int32, whose tiles are twice the size of bfloat16 tiles, and tensors in L1;
  - a non-zero pad value, alone and directly before the same shape with zero padding, so the zero transaction
    has to overwrite the non-zero padding of the previous call;
  - in the block program: an L1 input whose rows are 8,200 bytes, so consecutive rows sit at different offsets
    within the 64-byte DRAM alignment and the reader's two read routes (straight into the block, or through its
    staging buffer) can both occur, with the input as the topmost buffer of L1, where a read past the last row
    would leave L1; an output one tile row taller than the input needs; and an output far wider than the input,
    where whole sub-blocks are padding;
  - the same call twice with a buffer allocated in between, so the second run is a program-cache hit that finds
    its tensors at other addresses.

Tensors up to 128 tiles (4096 columns) wide take the default program and wider ones the block program
(`QUASAR_MAX_TILIZE_BLOCK_TILES` in the op's `select_program_factory`), on the 2-cluster CI grid
(TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2") and on a full grid alike. The 4000-column case is the exception:
a full grid has more cores than the tensor has tile rows, so there the block program, which also splits a tile
row over cores, takes it. The cases with padding that is cleared and never read into first run the same shape
with a non-zero pad value, so that a zero transaction that wrote nothing would leave that value behind. The
cases are skipped on other architectures, whose readers this change leaves alone.

WHAT IT VALIDATES
-----------------
The op moves values without changing them: inside the input's shape the output must equal the input bit for
bit, and every element outside it must equal the pad value.

RUN
---
  TT_METAL_SIMULATOR=~/sim/libttsim.so TT_METAL_SLOW_DISPATCH_MODE=1 \
  TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE="3,2" \
  pytest tests/ttnn/unit_tests/operations/quasar_data_movement/test_quasar_tilize_with_val_padding_zero_fill.py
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
    # Values stay away from zero and from the pad values used below, so padding cannot pass for data.
    if dtype == ttnn.int32:
        return torch.randint(100, 1000, shape, dtype=torch.int32)
    if dtype == ttnn.float32:
        return torch.rand(shape, dtype=torch.float32) + 10.0
    return (torch.rand(shape) + 10.0).to(torch.bfloat16)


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


def _tile_aligned(shape):
    padded = list(shape)
    padded[-1] = -(-shape[-1] // TILE) * TILE
    padded[-2] = -(-shape[-2] // TILE) * TILE
    return padded


def _run(device, shape, dtype, memory_config, pad_value=0.0, padded_shape=None):
    if device.arch() != ttnn.device.Arch.QUASAR:
        pytest.skip("the cases cover readers that only Quasar builds")
    torch.manual_seed(next(_seeds))
    x = _random_input(shape, dtype)
    tt_in = ttnn.from_torch(x, dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)
    padded_shape = padded_shape or _tile_aligned(shape)

    out = ttnn.tilize_with_val_padding(tt_in, padded_shape, pad_value, memory_config=memory_config)

    assert out.layout == ttnn.TILE_LAYOUT
    got = out.cpu().to_torch_with_padded_shape()
    assert list(got.shape) == list(padded_shape)
    inside = tuple(slice(0, s) for s in shape)
    assert torch.equal(got[inside].to(x.dtype), x)
    outside = torch.ones(got.shape, dtype=torch.bool)
    outside[inside] = False
    assert bool((got[outside].to(torch.float32) == pad_value).all())


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1, 40, 128), id="padding_rows"),
        pytest.param((1, 1, 64, 100), id="padding_columns"),
        pytest.param((1, 1, 40, 100), id="padding_rows_and_columns"),
        pytest.param((1, 1, 1, 100), id="one_row"),
        pytest.param((1, 1, 400, 500), id="several_blocks_per_core"),
        pytest.param((2, 3, 40, 100), id="batch_of_six"),
    ],
)
def test_quasar_tilize_with_val_padding_zero(device, shape):
    _run(device, shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize("pad_value", [0.0, 2.5], ids=["zero", "nonzero"])
def test_quasar_tilize_with_val_padding_whole_padding_tile_rows(device, pad_value):
    if pad_value == 0.0:
        _run(
            device,
            (1, 1, 40, 100),
            ttnn.bfloat16,
            ttnn.DRAM_MEMORY_CONFIG,
            pad_value=2.5,
            padded_shape=[1, 1, 128, 128],
        )
    _run(
        device,
        (1, 1, 40, 100),
        ttnn.bfloat16,
        ttnn.DRAM_MEMORY_CONFIG,
        pad_value=pad_value,
        padded_shape=[1, 1, 128, 128],
    )


def test_quasar_tilize_with_val_padding_nonzero_float32(device):
    _run(device, (1, 1, 40, 100), ttnn.float32, ttnn.DRAM_MEMORY_CONFIG, pad_value=2.5)


@pytest.mark.parametrize("pad_value", [0.0, 7.5], ids=["zero", "nonzero"])
def test_quasar_tilize_with_val_padding_wide_l1_unaligned_rows(device, pad_value):
    # The input is the topmost L1 buffer, so a staging read that went past the last row would leave L1, which
    # the simulator refuses.
    _run(device, (1, 1, 40, 4100), ttnn.bfloat16, L1_INTERLEAVED, pad_value=pad_value)


@pytest.mark.parametrize(
    "shape, padded_shape",
    [
        pytest.param((1, 1, 40, 4100), [1, 1, 96, 4128], id="one_whole_padding_tile_row"),
        pytest.param((1, 1, 40, 1000), [1, 1, 64, 8192], id="sub_blocks_of_padding_only"),
    ],
)
def test_quasar_tilize_with_val_padding_wide_extra_padding(device, shape, padded_shape):
    _run(device, shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, pad_value=2.5, padded_shape=padded_shape)
    _run(device, shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, padded_shape=padded_shape)


def test_quasar_tilize_with_val_padding_program_cache(device):
    _assert_second_run_hits_the_program_cache(
        device, lambda: _run(device, (1, 1, 400, 500), ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
    )


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32], ids=["float32", "int32"])
def test_quasar_tilize_with_val_padding_zero_32bit(device, dtype):
    _run(device, (1, 1, 40, 100), dtype, ttnn.DRAM_MEMORY_CONFIG)


def test_quasar_tilize_with_val_padding_zero_l1(device):
    _run(device, (1, 1, 40, 100), ttnn.float32, L1_INTERLEAVED)


@pytest.mark.parametrize(
    "shape, dtype",
    [
        pytest.param((1, 1, 40, 4128), ttnn.bfloat16, id="129_tiles_wide_padding_rows"),
        pytest.param((1, 1, 40, 4100), ttnn.bfloat16, id="129_tiles_wide_padding_rows_and_columns"),
        pytest.param((1, 1, 33, 8200), ttnn.float32, id="257_tiles_wide_float32"),
        pytest.param((2, 1, 40, 4100), ttnn.int32, id="129_tiles_wide_batch_of_two_int32"),
        pytest.param((1, 1, 100, 4000), ttnn.bfloat16, id="125_tiles_wide"),
    ],
)
def test_quasar_tilize_with_val_padding_zero_wide(device, shape, dtype):
    _run(device, shape, dtype, ttnn.DRAM_MEMORY_CONFIG)


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param((1, 1, 400, 500), id="default_program"),
        pytest.param((1, 1, 40, 4100), id="block_program"),
    ],
)
def test_quasar_tilize_with_val_padding_zero_after_nonzero(device, shape):
    _run(device, shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG, pad_value=7.5)
    _run(device, shape, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
