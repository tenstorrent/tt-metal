# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# Interleaved moves through the quasar copy, ttnn.experimental.quasar.move. On a narrow grid (fewer than 2 cores
# in either direction) every case here takes the MULTI_CORE path, and the overlapping cases run on a single core;
# on a wider grid the overlapping cases take the MULTI_CORE_OVERLAP path instead.

import math

import pytest
import torch
import ttnn

DRAM = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
L1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)

# Freeing a dummy this small before the move shifts the output by less than one page in every bank, so the output
# lands on top of the input (L1: just above it, so the move walks pages backwards; DRAM: just below it).
TINY_DUMMY = [1, 1, 1, 8]


def _make(shape, dtype):
    if dtype == ttnn.int32:
        return torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    return torch.randn(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)


def _run_move(device, shape, layout, dtype, in_mem, out_mem, overlap):
    """Move a tensor and check it bit for bit.

    A dummy tensor is allocated before the input and freed before the move, so the output lands where the dummy
    was: on top of the input for a tiny dummy, clear of it for a dummy as big as the input.
    """
    torch.manual_seed(1234)
    torch_input = _make(shape, dtype)
    if overlap:
        dummy = ttnn.from_torch(
            torch.zeros(TINY_DUMMY, dtype=torch.bfloat16),
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=device,
            memory_config=in_mem,
        )
    else:
        dummy = ttnn.from_torch(_make(shape, dtype), dtype=dtype, layout=layout, device=device, memory_config=in_mem)
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device, memory_config=in_mem)
    input_address = tt_input.buffer_address()
    ttnn.deallocate(dummy)

    output = ttnn.experimental.quasar.move(tt_input, memory_config=out_mem)

    if overlap:
        # The output starts less than one page away from the input, so the two ranges overlap in each bank.
        shift = abs(output.buffer_address() - input_address)
        page_bytes = 2 * shape[-1] if layout == ttnn.ROW_MAJOR_LAYOUT else 32 * 32 * 2
        assert 0 < shift < page_bytes, f"expected overlapping buffers, got a shift of {shift} bytes"
    assert output.memory_config().buffer_type == out_mem.buffer_type
    assert torch.equal(ttnn.to_torch(output), torch_input)
    return output


@pytest.mark.parametrize(
    "in_mem, out_mem, overlap",
    [
        (DRAM, DRAM, False),
        (DRAM, DRAM, True),
        (L1, L1, False),
        (L1, L1, True),
        (DRAM, L1, False),
        (L1, DRAM, False),
    ],
    ids=["dram_to_dram", "dram_to_dram-overlap", "l1_to_l1", "l1_to_l1-overlap", "dram_to_l1", "l1_to_dram"],
)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "RM"])
def test_quasar_move_interleaved(device, layout, in_mem, out_mem, overlap):
    _run_move(device, [1, 2, 64, 96], layout, ttnn.bfloat16, in_mem, out_mem, overlap)


@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.int32], ids=["FLOAT32", "INT32"])
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "RM"])
def test_quasar_move_interleaved_dtypes(device, layout, dtype):
    _run_move(device, [1, 1, 96, 64], layout, dtype, DRAM, DRAM, overlap=False)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "RM"])
def test_quasar_move_interleaved_program_cache(device, layout):
    # The second move reuses the cached program; a tensor kept alive from the first run shifts its buffers, so the
    # kernels must pick up the new addresses.
    first = _run_move(device, [1, 1, 64, 64], layout, ttnn.bfloat16, DRAM, DRAM, overlap=False)
    second = _run_move(device, [1, 1, 64, 64], layout, ttnn.bfloat16, DRAM, DRAM, overlap=False)
    assert second.buffer_address() != first.buffer_address()
    assert device.num_program_cache_entries() == 1


def _l1_input_at_bottom_of_l1(device, free_below=False, input_shape=None):
    """Fills L1 and puts a random row-major input at its bottom. Returns (fillers, torch input, ttnn input).

    The default input has about one 4 KB page per L1 bank, so the staging buffer is 2 x 4 KB. With free_below, the
    lowest filler slot is left free under the input."""
    grid = device.compute_with_storage_grid_size()
    big_shape = (1, 1, grid.x * grid.y, 2048)  # bf16 row-major: 4 KB pages, about one per L1 bank
    input_shape = input_shape or big_shape

    def l1_tensor(data):
        return ttnn.from_torch(data, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=L1)

    # L1 buffers are allocated top-down: fill L1 with big fillers, then fill what is left with input-sized ones, then
    # free the lowest filler (or two) and put the input there. Each fill stops on the allocator's out-of-memory error
    # and fails if L1 holds more fillers than it has room for.
    l1_free = ttnn.get_max_worker_l1_unreserved_size(device)
    alignment = ttnn.get_l1_alignment(device)
    fillers = []
    try:
        for shape in (big_shape, input_shape):
            page_bytes = -(-2 * shape[-1] // alignment) * alignment
            bytes_per_bank = -(-math.prod(shape[:-1]) // (grid.x * grid.y)) * page_bytes
            for _ in range(l1_free // bytes_per_bank + 2):
                try:
                    fillers.append(l1_tensor(torch.zeros(shape, dtype=torch.bfloat16)))
                except RuntimeError as e:
                    assert "Out of Memory" in str(e), e
                    break
            else:
                pytest.fail(f"L1 never filled with {shape} fillers")
    except BaseException:
        # Free L1 so a failed fill doesn't break the later tests on the shared device.
        for t in fillers:
            ttnn.deallocate(t)
        raise
    assert fillers, "could not allocate any L1"
    ttnn.deallocate(fillers.pop())
    if free_below:
        ttnn.deallocate(fillers.pop())
    torch.manual_seed(0)
    torch_input = torch.randn(input_shape, dtype=torch.bfloat16)
    tt_input = l1_tensor(torch_input)
    return fillers, torch_input, tt_input


def test_quasar_move_l1_input_at_bottom_of_l1_is_rejected(device, expect_error):
    # The move frees the input before its program is built, so the staging buffer at the bottom of L1 could land on
    # it. An input that starts within the staging range must be rejected before it is freed, and left intact.
    fillers, torch_input, tt_input = _l1_input_at_bottom_of_l1(device)
    for t in fillers:
        ttnn.deallocate(t)

    with expect_error(RuntimeError, "too low in L1 to move safely"):
        ttnn.experimental.quasar.move(tt_input, memory_config=DRAM)
    assert tt_input.is_allocated()
    assert torch.equal(ttnn.to_torch(tt_input), torch_input)


@pytest.mark.parametrize(
    "input_shape",
    [None, (1, 1, 1, 8)],
    ids=["4KB_pages", "16B_rows"],  # 16 B rows: the allocator reserves 64 B per bank, the extra 48 B is not free space
)
@pytest.mark.parametrize("free_below", [False, True], ids=["full", "free_below"])
def test_quasar_move_l1_input_at_bottom_of_full_l1_is_noop(device, free_below, input_shape):
    # With L1 above the input full, the output can only take the input's own address (free space below the input
    # merges with it once freed), so the move copies nothing and must not be rejected by the staging check.
    fillers, torch_input, tt_input = _l1_input_at_bottom_of_l1(device, free_below, input_shape)
    input_address = tt_input.buffer_address()

    tt_output = ttnn.experimental.quasar.move(tt_input)
    assert tt_output.buffer_address() == input_address
    assert torch.equal(ttnn.to_torch(tt_output), torch_input)
    for t in fillers:
        ttnn.deallocate(t)


def test_quasar_move_shared_l1_input_at_bottom_of_l1_is_noop(device):
    # A second handle to the input keeps it from being freed, so the move returns it unchanged without building a
    # program, and must not be rejected by the staging check even though L1 above it is free.
    fillers, torch_input, tt_input = _l1_input_at_bottom_of_l1(device)
    for t in fillers:
        ttnn.deallocate(t)
    input_address = tt_input.buffer_address()
    alias = ttnn.view(tt_input, tt_input.shape)  # same shape: shares the input

    tt_output = ttnn.experimental.quasar.move(tt_input, memory_config=DRAM)
    assert tt_output.buffer_address() == input_address
    assert tt_input.is_allocated()
    assert torch.equal(ttnn.to_torch(tt_output), torch_input)
    del alias
