# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# These tests cover a TILE concat along the rows with runtime_shapes, whose
# inputs' rows need not be whole tiles. The concat is bit-exact against torch,
# writes zero rows past the last input, and uses one program for every row count
# at a fixed batch shape and width. Without the flag, the concat keeps its
# previous programs.

import pytest
import torch

import ttnn


def _inputs(device, row_counts, width, batch, dtype, memory_configs=None):
    torch_dtype = torch.float32 if dtype == ttnn.float32 else torch.bfloat16
    torch.manual_seed(sum(row_counts) + width)
    torch_inputs = [torch.randn(*batch, rows, width, dtype=torch.float32).to(torch_dtype) for rows in row_counts]
    memory_configs = memory_configs or [ttnn.DRAM_MEMORY_CONFIG] * len(row_counts)
    inputs = [
        ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)
        for t, memory_config in zip(torch_inputs, memory_configs)
    ]
    return torch_inputs, inputs


def _run(device, row_counts, width, batch, dtype, runtime_shapes=True, row_shift=None, memory_configs=None):
    # With row_shift set, the program cache shows which path ran for rows that
    # aren't whole tiles: the row-shift factory is one program, the untilize,
    # row-major concat and retilize path several.
    torch_inputs, inputs = _inputs(device, row_counts, width, batch, dtype, memory_configs)
    if row_shift is not None:
        device.enable_program_cache()
        device.clear_program_cache()
    output = ttnn.concat(inputs, dim=-2, runtime_shapes=runtime_shapes)
    if row_shift is not None and any(rows % 32 for rows in row_counts):
        programs = device.num_program_cache_entries()
        assert (programs == 1) == row_shift, f"rows {row_counts}: {programs} programs"
    expected = torch.cat(torch_inputs, dim=-2)
    actual = ttnn.to_torch(output)
    assert actual.shape == expected.shape
    assert torch.equal(actual, expected), f"rows {row_counts}, width {width}, batch {batch}"


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize(
    "row_counts",
    [
        [1, 1],
        [32, 64],
        [3, 32],
        [17, 15],
        [31, 33],
        [33, 1],
        [64, 7],
        [100, 45],
        [3317, 1003],
        [5, 6, 7],
        [40, 1, 70, 16],
    ],
)
@pytest.mark.parametrize("width", [32, 128, 96])
def test_concat_row_shift_exact(device, row_counts, width, dtype):
    _run(device, row_counts, width, [1], dtype, row_shift=True)


@pytest.mark.parametrize("batch", [[2], [2, 3]])
def test_concat_row_shift_batched(device, batch):
    _run(device, [45, 19], 64, batch, ttnn.bfloat16, row_shift=True)


@pytest.mark.parametrize("row_counts", [[17, 20], [3, 1], [40, 1, 30]])
def test_concat_row_shift_zero_padding_rows(device, row_counts):
    # The inputs' own padding rows hold a nonzero value, so zeros past the last
    # input's rows come from the kernel.
    torch_inputs, inputs = _inputs(device, row_counts, 64, [1], ttnn.bfloat16)
    inputs = [ttnn.fill_implicit_tile_padding(t, 7.0) for t in inputs]
    output = ttnn.concat(inputs, dim=-2, runtime_shapes=True)
    padded = output.cpu().to_torch_with_padded_shape()
    rows = sum(row_counts)
    assert padded.shape[-2] > rows
    assert torch.equal(padded[..., :rows, :], torch.cat(torch_inputs, dim=-2))
    assert torch.count_nonzero(padded[..., rows:, :]) == 0, f"rows {row_counts}: padding rows are not zero"


def test_concat_row_shift_one_program(device):
    # The concat uses one program for every row count at one batch shape and
    # width. Another batch shape or width needs another program.
    device.enable_program_cache()
    # The cache is warmed at whole tiles, as the pipeline is at its default
    # size.
    _run(device, [1024, 1024], 128, [1], ttnn.bfloat16)
    entries = device.num_program_cache_entries()
    for row_counts in [[3317, 1003], [3685, 987], [17, 15], [1, 1], [4500, 2000], [1003, 3317], [33, 64], [64, 32]]:
        _run(device, row_counts, 128, [1], ttnn.bfloat16)
    assert device.num_program_cache_entries() == entries
    # A new width, then a new batch shape, adds exactly one program each.
    for width, batch in [(96, [1]), (96, [2])]:
        _run(device, [45, 19], width, batch, ttnn.bfloat16)
        assert device.num_program_cache_entries() == entries + 1, f"width {width}, batch {batch}"
        entries += 1


@pytest.mark.parametrize("row_counts", [[17, 15], [32, 64], [3317, 1003]])
def test_concat_row_shift_default_unchanged(device, row_counts):
    # Without runtime_shapes the concat stays exact, and whole-tile row counts
    # still key their programs on the rows, as ConcatProgramFactory always did.
    device.enable_program_cache()
    _run(device, row_counts, 64, [1], ttnn.bfloat16, runtime_shapes=False)
    if all(rows % 32 == 0 for rows in row_counts):
        entries = device.num_program_cache_entries()
        _run(device, [rows + 32 for rows in row_counts], 64, [1], ttnn.bfloat16, runtime_shapes=False)
        assert device.num_program_cache_entries() == entries + 1


@pytest.mark.parametrize("row_counts", [[17, 15], [3, 40]])
def test_concat_row_shift_extra_width_padding(device, row_counts):
    # Inputs padded wider than their tile-rounded width keep the per-shape
    # path, since the row-shift program sizes their pages from the output's
    # width.
    torch.manual_seed(0)
    torch_inputs = [torch.randn(1, 1, rows, 17, dtype=torch.bfloat16) for rows in row_counts]
    inputs = []
    for t in torch_inputs:
        row_major = ttnn.from_torch(t, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
        padded_rows = -(-t.shape[-2] // 32) * 32
        inputs.append(ttnn.tilize_with_val_padding(row_major, [1, 1, padded_rows, 64], 0.0))
    device.enable_program_cache()
    device.clear_program_cache()
    output = ttnn.concat(inputs, dim=-2, runtime_shapes=True)
    # The row-shift factory would be one program; the per-shape path
    # untilizes, concatenates and retilizes.
    assert device.num_program_cache_entries() > 1, "the extra-width inputs took the row-shift program"
    assert torch.equal(ttnn.to_torch(output), torch.cat(torch_inputs, dim=-2)), f"rows {row_counts}"


@pytest.mark.parametrize("batch", [[], [2, 1, 3]], ids=["rank2", "rank5"])
def test_concat_row_shift_rank(device, batch):
    _run(device, [45, 19], 64, batch, ttnn.bfloat16, row_shift=True)


@pytest.mark.parametrize(
    "memory_configs",
    [[ttnn.L1_MEMORY_CONFIG] * 2, [ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG]],
    ids=["l1", "dram_l1"],
)
def test_concat_row_shift_l1_inputs(device, memory_configs):
    _run(device, [45, 19], 64, [1], ttnn.bfloat16, row_shift=True, memory_configs=memory_configs)


def test_concat_row_shift_17_inputs_fall_back(device):
    # The row-shift program takes at most 16 inputs; 17 take the per-shape path
    # and stay exact.
    _run(device, [3 + i for i in range(17)], 64, [1], ttnn.bfloat16, row_shift=False)
