# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import re

import pytest
from loguru import logger
import ttnn

from models.common.utility_functions import is_wormhole_b0
import ttnn
from models.common.utility_functions import (
    comp_pcc,
)
import torch
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import assert_exact, full_range_input


def run_move_op(
    test_id, shape, layout, dtype, in0_mem_config, output_mem_config, device, move_op=ttnn.move, dummy_shape=None
):
    """
    For non_overlap, multi-core is run for num_tiles > 1.
    """
    torch.manual_seed(1234)

    # Dummy tensor to shift input tensor in memory
    dummy_layout = layout
    if dummy_shape is not None:
        dummy_layout = ttnn.ROW_MAJOR_LAYOUT
    elif test_id == 0:
        dummy_shape = [1, 1, 32, 32]
    elif test_id == 1:
        dummy_shape = shape  # This will allow output and input buffers to not overlap
    else:
        raise NotImplementedError(f"Unknown test id: {test_id}!")

    # Create tensor with appropriate dtype
    if dtype == ttnn.uint8:
        dummy_tensor = torch.randint(0, 256, dummy_shape, dtype=torch.uint8)
        torch_tensor = torch.randint(0, 256, shape, dtype=torch.uint8)
    elif dtype == ttnn.uint16:
        dummy_tensor = torch.randint(0, 2**16, dummy_shape, dtype=torch.uint16)
        torch_tensor = torch.randint(0, 2**16, shape, dtype=torch.uint16)
    elif dtype == ttnn.uint32:
        dummy_tensor = torch.randint(0, 2**32, dummy_shape, dtype=torch.uint32)
        torch_tensor = torch.randint(0, 2**32, shape, dtype=torch.uint32)
    elif dtype == ttnn.int32:
        dummy_tensor = torch.randint(-(2**31), 2**31, dummy_shape, dtype=torch.int32)
        torch_tensor = torch.randint(-(2**31), 2**31, shape, dtype=torch.int32)
    else:
        dummy_tensor = torch.randn(dummy_shape)
        torch_tensor = torch.randn(shape)

    tt_dummy_tensor = ttnn.Tensor(dummy_tensor, dtype).to(dummy_layout).to(device, in0_mem_config)
    tt_tensor = ttnn.Tensor(torch_tensor, dtype).to(layout).to(device, in0_mem_config)

    # Free up dummy tensor from memory to make available to move
    tt_dummy_tensor.deallocate()

    output = move_op(tt_tensor, memory_config=output_mem_config)

    tt_host_rm = output.cpu().to(ttnn.ROW_MAJOR_LAYOUT)
    pyt_got_back_rm = tt_host_rm.to_torch()

    passing_pcc, output_pcc = comp_pcc(pyt_got_back_rm, torch_tensor, 0.99)
    logger.debug(f"Passing={passing_pcc}")
    logger.debug(f"Output pcc={output_pcc}")

    assert passing_pcc


shapes = [
    [1, 1, 32, 32],
    [1, 3, 320, 384],
]
if is_wormhole_b0():
    del shapes[1:]


@pytest.mark.parametrize(
    "in0_mem_config",
    (
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    ),
    ids=["in0_DRAM", "in0_L1"],
)
@pytest.mark.parametrize(
    "output_mem_config",
    (
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM),
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    ),
    ids=["out_DRAM", "out_L1"],
)
@pytest.mark.parametrize(
    "dtype",
    (
        ttnn.bfloat4_b,
        ttnn.bfloat8_b,
        ttnn.bfloat16,
        ttnn.float32,
        ttnn.uint8,
        ttnn.uint16,
        ttnn.uint32,
        ttnn.int32,
    ),
    ids=["BFLOAT4_B", "BFLOAT8_B", "BFLOAT16", "FLOAT32", "UINT8", "UINT16", "UINT32", "INT32"],
)
@pytest.mark.parametrize("layout", (ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT), ids=["TILE", "RM"])
@pytest.mark.parametrize("shape", shapes)
@pytest.mark.parametrize("test_id", (0, 1), ids=["overlap", "non_overlap"])
def test_move_op(test_id, shape, layout, dtype, in0_mem_config, output_mem_config, device):
    if in0_mem_config.buffer_type != ttnn.BufferType.L1:
        pytest.skip("Skipping test for non-L1 buffer type")
    run_move_op(test_id, shape, layout, dtype, in0_mem_config, output_mem_config, device)


@pytest.mark.parametrize(
    "dtype",
    [ttnn.bfloat4_b, ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32, ttnn.uint8, ttnn.uint16, ttnn.uint32, ttnn.int32],
)
def test_move_op_with_program_cache(dtype, device):
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    layout = ttnn.TILE_LAYOUT
    shape = [1, 3, 320, 384]
    dummy_shape = [1, 1, 32, 32]

    # Single core because of overlap
    for _ in range(2):
        run_move_op(0, shape, layout, dtype, mem_config, mem_config, device)
        # Create dummy tensor with appropriate dtype
        if dtype == ttnn.uint8:
            py_dummy_tensor = torch.randint(0, 256, dummy_shape, dtype=torch.uint8)
        elif dtype == ttnn.uint16:
            py_dummy_tensor = torch.randint(0, 2**16, dummy_shape, dtype=torch.uint16)
        elif dtype == ttnn.uint32:
            py_dummy_tensor = torch.randint(0, 2**32, dummy_shape, dtype=torch.uint32)
        elif dtype == ttnn.int32:
            py_dummy_tensor = torch.randint(-(2**31), 2**31, dummy_shape, dtype=torch.int32)
        else:
            py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.Tensor(py_dummy_tensor, dtype).to(ttnn.TILE_LAYOUT).to(device, mem_config)

    # Multi-core
    for _ in range(2):
        run_move_op(1, shape, layout, dtype, mem_config, mem_config, device)
        # Create dummy tensor with appropriate dtype
        if dtype == ttnn.uint8:
            py_dummy_tensor = torch.randint(0, 256, dummy_shape, dtype=torch.uint8)
        elif dtype == ttnn.uint16:
            py_dummy_tensor = torch.randint(0, 2**16, dummy_shape, dtype=torch.uint16)
        elif dtype == ttnn.uint32:
            py_dummy_tensor = torch.randint(0, 2**32, dummy_shape, dtype=torch.uint32)
        elif dtype == ttnn.int32:
            py_dummy_tensor = torch.randint(-(2**31), 2**31, dummy_shape, dtype=torch.int32)
        else:
            py_dummy_tensor = torch.randn(dummy_shape)
        tt_dummy_tensor = ttnn.Tensor(py_dummy_tensor, dtype).to(ttnn.TILE_LAYOUT).to(device, mem_config)

    assert device.num_program_cache_entries() == 2


MOVE_OPS = [ttnn.move, ttnn.experimental.quasar.move]
MOVE_OP_IDS = ["ttnn", "quasar"]
# Freeing a tiny-page dummy makes the output overlap the input, forcing the overlap path for few tiles.
TINY_DUMMY = [1, 1, 1, 8]


@pytest.mark.parametrize("move_op", MOVE_OPS, ids=MOVE_OP_IDS)
@pytest.mark.parametrize("shape", [[1, 1, 160, 32], [1, 1, 32, 32]], ids=["single_column", "single_core"])
def test_move_op_overlap_narrow_core_range(device, move_op, shape):
    # Regression: a single-column or single-core grid built an invalid CoreRange.
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    run_move_op(0, shape, ttnn.TILE_LAYOUT, ttnn.bfloat16, mem_config, mem_config, device, move_op, TINY_DUMMY)


@pytest.mark.parametrize("move_op", MOVE_OPS, ids=MOVE_OP_IDS)
@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM], ids=["L1", "DRAM"])
def test_move_op_overlap_row_major_unaligned_page_size(device, move_op, buffer_type):
    # Regression: a 48 B page (16 mod 32) was rounded differently from the CB's total size.
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    run_move_op(0, [1, 1, 64, 24], ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16, mem_config, mem_config, device, move_op)


@pytest.mark.parametrize("move_op", MOVE_OPS)
@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM])
@pytest.mark.parametrize("width", [8, 16, 24, 32, 40, 72])
@pytest.mark.parametrize("extra_rows", [1, 3])
def test_move_op_overlap_row_major_multi_page_per_core(device, move_op, buffer_type, width, extra_rows):
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    grid = device.compute_with_storage_grid_size()
    torch.manual_seed(0)
    torch_input = torch.randn(1, 1, grid.x * grid.y + extra_rows, width).to(torch.bfloat16)

    dummy = ttnn.from_torch(
        torch.zeros(TINY_DUMMY, dtype=torch.bfloat16),
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=mem_config,
    )
    tensor = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config)
    ttnn.deallocate(dummy)

    output = move_op(tensor, memory_config=mem_config)
    assert torch.equal(ttnn.to_torch(output).view(torch.int16), torch_input.view(torch.int16))


TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096, ttnn.bfloat8_b: 1088}
TORCH_DTYPES = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32, ttnn.bfloat8_b: torch.bfloat16}


def interleaved_shape(pages_per_bank, num_banks, layout, dtype):
    """A shape with exactly pages_per_bank pages in each of num_banks banks, and its page size in bytes."""
    if layout == ttnn.TILE_LAYOUT:
        return [1, 1, 32 * pages_per_bank, 32 * num_banks], TILE_BYTES[dtype]
    width = 1024
    return [1, 1, pages_per_bank * num_banks, width], width * torch.tensor([], dtype=TORCH_DTYPES[dtype]).element_size()


def bit_pattern(tensor):
    return tensor.view(torch.int32) if tensor.dtype == torch.float32 else tensor.view(torch.int16)


def move_with_strategy(tensor, mem_config, dispatched=True):
    """Runs ttnn.move and returns its output and the MoveOpParallelizationStrategy name it dispatched with, or None
    when it returned without dispatching MoveDeviceOperation and `dispatched` is False."""
    ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
    output = ttnn.move(tensor, memory_config=mem_config)
    captured = ttnn.graph.end_graph_capture()
    for node in captured:
        if node["node_type"] == "function_start" and node["params"].get("name") == "MoveDeviceOperation":
            match = re.search(r"MoveOpParallelizationStrategy::(\w+)", str(node["arguments"][0]))
            return output, match.group(1)
    assert not dispatched, "ttnn.move did not dispatch MoveDeviceOperation"
    return output, None


def run_overlapping_move(device, shape, dummy_shape, layout, dtype, mem_config, iterations=3, seed=0):
    """Moves an overlapping tensor and returns the (input address, output address, strategy) of each move."""
    torch.manual_seed(seed)
    torch_input = torch.randn(shape).to(TORCH_DTYPES[dtype])
    if dtype == ttnn.bfloat8_b:
        # Round-trip once so the reference holds exactly the values bfloat8_b can represent.
        torch_input = ttnn.to_torch(ttnn.from_torch(torch_input, dtype=dtype, layout=layout))
    moves = []
    for _ in range(iterations):
        dummy = ttnn.from_torch(
            torch.zeros(dummy_shape, dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT if dummy_shape == TINY_DUMMY else ttnn.TILE_LAYOUT,
            device=device,
            memory_config=mem_config,
        )
        tensor = ttnn.from_torch(torch_input, dtype=dtype, layout=layout, device=device, memory_config=mem_config)
        ttnn.deallocate(dummy)
        input_address = tensor.buffer_address()
        output, strategy = move_with_strategy(tensor, mem_config)
        moves.append((input_address, output.buffer_address(), strategy))
        assert torch.equal(bit_pattern(ttnn.to_torch(output)), bit_pattern(torch_input))
        ttnn.deallocate(output)
    return moves


def empty_l1_view(device):
    """The L1 memory view of a device with nothing allocated in L1. The sizes below place the input and output at
    known addresses, so a leftover L1 buffer fails the test rather than silently changing what it covers."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    assert view.total_bytes_free_per_bank == view.total_bytes_per_bank, (
        f"Expected an empty L1 on a freshly opened device, but {view.total_bytes_allocated_per_bank} B per bank are "
        "allocated"
    )
    return view


OVERLAP_CASES = [
    (ttnn.TILE_LAYOUT, ttnn.bfloat16),
    (ttnn.TILE_LAYOUT, ttnn.float32),
    (ttnn.TILE_LAYOUT, ttnn.bfloat8_b),
    (ttnn.ROW_MAJOR_LAYOUT, ttnn.bfloat16),
]
OVERLAP_CASE_IDS = ["TILE-BFLOAT16", "TILE-FLOAT32", "TILE-BFLOAT8_B", "RM-BFLOAT16"]


@pytest.mark.parametrize("layout, dtype", OVERLAP_CASES, ids=OVERLAP_CASE_IDS)
def test_move_op_overlap_dram_too_large_to_stage(device, layout, dtype):
    # Regression for #67551: each core's share is larger than free L1, so the overlap can't be staged.
    l1 = empty_l1_view(device)
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    _, page_bytes = interleaved_shape(1, num_cores, layout, dtype)
    pages_per_core = (3 * l1.total_bytes_free_per_bank) // (2 * page_bytes)
    shape, _ = interleaved_shape(pages_per_core, num_cores, layout, dtype)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    run_overlapping_move(device, shape, TINY_DUMMY, layout, dtype, mem_config)


@pytest.mark.parametrize("layout, dtype", OVERLAP_CASES, ids=OVERLAP_CASE_IDS)
def test_move_op_overlap_l1_too_large_to_stage(device, layout, dtype):
    # Regression for #67551: the input fills more than half of L1, so its share can't be staged below it.
    l1 = empty_l1_view(device)
    _, page_bytes = interleaved_shape(1, l1.num_banks, layout, dtype)
    pages_per_bank = (l1.total_bytes_free_per_bank * 9) // (16 * page_bytes)
    shape, _ = interleaved_shape(pages_per_bank, l1.num_banks, layout, dtype)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    run_overlapping_move(device, shape, TINY_DUMMY, layout, dtype, mem_config)


@pytest.mark.parametrize("layout, dtype", OVERLAP_CASES, ids=OVERLAP_CASE_IDS)
def test_move_op_overlap_l1_staging_below_input(device, layout, dtype):
    # Regression for #67551: the staging CB fits below the output but would cover most of the freed input.
    l1 = empty_l1_view(device)
    grid = device.compute_with_storage_grid_size()
    if grid.x * grid.y != l1.num_banks:
        pytest.skip("Sizing assumes one L1 bank per compute core")
    _, page_bytes = interleaved_shape(1, l1.num_banks, layout, dtype)
    # Old check: base + S <= top - S passes. Input sits at top - D - S, so base + S overlaps it by 2S + D - F.
    input_pages = l1.total_bytes_free_per_bank // (2 * page_bytes)
    dummy_pages = input_pages - 1
    shape, _ = interleaved_shape(input_pages, l1.num_banks, layout, dtype)
    # The dummy is bfloat16 TILE or RM like the input, so match its per-bank footprint in bfloat16 pages.
    dummy_bf16_pages = dummy_pages * page_bytes // TILE_BYTES[ttnn.bfloat16]
    dummy_shape, _ = interleaved_shape(dummy_bf16_pages, l1.num_banks, ttnn.TILE_LAYOUT, ttnn.bfloat16)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    run_overlapping_move(device, shape, dummy_shape, layout, dtype, mem_config)


@pytest.mark.parametrize("buffer_type", [ttnn.BufferType.L1, ttnn.BufferType.DRAM], ids=["L1", "DRAM"])
def test_move_op_overlap_bank_split_program_cache(device, buffer_type):
    # Both sizes are too large to stage: more than half of L1, or more than free L1 per core for DRAM.
    l1 = empty_l1_view(device)
    _, page_bytes = interleaved_shape(1, l1.num_banks, ttnn.TILE_LAYOUT, ttnn.bfloat16)
    if buffer_type == ttnn.BufferType.L1:
        pages_per_bank = (l1.total_bytes_free_per_bank * 9) // (16 * page_bytes)
        shape, _ = interleaved_shape(pages_per_bank, l1.num_banks, ttnn.TILE_LAYOUT, ttnn.bfloat16)
    else:
        grid = device.compute_with_storage_grid_size()
        pages_per_core = (3 * l1.total_bytes_free_per_bank) // (2 * page_bytes)
        shape, _ = interleaved_shape(pages_per_core, grid.x * grid.y, ttnn.TILE_LAYOUT, ttnn.bfloat16)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type)
    [first] = run_overlapping_move(device, shape, TINY_DUMMY, ttnn.TILE_LAYOUT, ttnn.bfloat16, mem_config, iterations=1)
    entries = device.num_program_cache_entries()

    # Keep one page per bank allocated so the cached moves get new input and output addresses, and use new data
    # so a program still pointing at the old addresses can't pass by reading leftover values.
    num_banks = ttnn.get_memory_view(device, buffer_type).num_banks
    shift_shape, _ = interleaved_shape(1, num_banks, ttnn.TILE_LAYOUT, ttnn.bfloat16)
    shift = ttnn.from_torch(
        torch.zeros(shift_shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=mem_config
    )
    cached = run_overlapping_move(
        device, shape, TINY_DUMMY, ttnn.TILE_LAYOUT, ttnn.bfloat16, mem_config, iterations=2, seed=1
    )
    ttnn.deallocate(shift)

    assert device.num_program_cache_entries() == entries
    assert first[2] == "MULTI_CORE_BANK_SPLIT"
    for input_address, output_address, strategy in cached:
        assert strategy == "MULTI_CORE_BANK_SPLIT"
        assert input_address != first[0] and output_address != first[1]


def height_sharded_on_grid(device, shape):
    grid = device.compute_with_storage_grid_size()
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    shard_spec = ttnn.ShardSpec(cores, [shape[2] // (grid.x * grid.y), shape[3]], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)


@pytest.mark.parametrize("staged", [True, False], ids=["staged", "too_large_to_stage"])
def test_move_op_overlap_interleaved_to_sharded(device, expect_error, staged):
    # An overlapping move to a sharded output is only safe when staged; otherwise it must raise, not corrupt.
    l1 = empty_l1_view(device)
    grid = device.compute_with_storage_grid_size()
    if grid.x * grid.y != l1.num_banks:
        pytest.skip("Sizing assumes one L1 bank per compute core")
    pages_per_bank = 4 if staged else (l1.total_bytes_free_per_bank * 9) // (16 * TILE_BYTES[ttnn.bfloat16])
    # One 32-row shard per core, holding the same pages_per_bank tiles the interleaved input has in each bank.
    shape = [1, 1, 32 * l1.num_banks, 32 * pages_per_bank]
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    l1_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    dummy = ttnn.from_torch(torch.zeros(TINY_DUMMY, dtype=torch.bfloat16), device=device, memory_config=l1_config)
    tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=l1_config)
    ttnn.deallocate(dummy)

    if staged:
        output = ttnn.move(tensor, memory_config=height_sharded_on_grid(device, shape))
        assert torch.equal(ttnn.to_torch(output).view(torch.int16), torch_input.view(torch.int16))
    else:
        with expect_error(RuntimeError, "the output overlaps the input and cannot be staged in L1"):
            ttnn.move(tensor, memory_config=height_sharded_on_grid(device, shape))


def l1_input_with_one_page_free_below(device, l1, torch_input, layout, page_bytes, reserved_bytes=0):
    """Fills L1 from the top so torch_input lands with 1.5 pages free below it; `reserved_bytes` per bank are left
    free at the top for the output. Returns the device tensor and the fillers to deallocate afterwards."""
    l1_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1)
    input_bytes = torch_input.shape[2] * torch_input.shape[3] * 2 // l1.num_banks
    gap = page_bytes + page_bytes // 2
    reserved = None
    if reserved_bytes:
        reserved = ttnn.from_torch(
            torch.zeros([1, 1, reserved_bytes // 2048 * l1.num_banks, 1024], dtype=torch.bfloat16),
            device=device,
            memory_config=l1_config,
        )
    # 2 KiB pages first, then a 16 B multiple, so the per-bank filler size is exact.
    bulk_pages, remainder = divmod(l1.total_bytes_free_per_bank - reserved_bytes - input_bytes - gap, 2048)
    remainder -= remainder % 16
    filler_shapes = [[1, 1, bulk_pages * l1.num_banks, 1024]]
    if remainder:
        filler_shapes.append([1, 1, l1.num_banks, remainder // 2])
    fillers = [
        ttnn.from_torch(torch.zeros(filler_shape, dtype=torch.bfloat16), device=device, memory_config=l1_config)
        for filler_shape in filler_shapes
    ]
    tensor = ttnn.from_torch(torch_input, layout=layout, device=device, memory_config=l1_config)
    if reserved is not None:
        ttnn.deallocate(reserved)
    free_below_input = tensor.buffer_address() - ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    assert page_bytes <= free_below_input < 2 * page_bytes
    return tensor, fillers


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "RM"])
def test_move_op_l1_to_dram_with_one_page_free_below_input(device, layout):
    # The input sits so low in L1 that the plain copy's two-page CB would cover it, but one staging page fits.
    l1 = empty_l1_view(device)
    shape, page_bytes = interleaved_shape(64, l1.num_banks, layout, ttnn.bfloat16)
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    tensor, fillers = l1_input_with_one_page_free_below(device, l1, torch_input, layout, page_bytes)

    output = ttnn.move(
        tensor, memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    )
    assert torch.equal(ttnn.to_torch(output).view(torch.int16), torch_input.view(torch.int16))
    for filler in fillers:
        ttnn.deallocate(filler)


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["TILE", "RM"])
def test_move_op_overlap_dram_with_live_l1_tensor(device, layout):
    # A DRAM overlap that would normally be staged in L1, while another live L1 tensor leaves only half the staging
    # space free below it. The move must fall back instead of letting the CBs clash with that tensor.
    l1 = empty_l1_view(device)
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    pages_per_core = 64
    shape, page_bytes = interleaved_shape(pages_per_core, num_cores, layout, ttnn.bfloat16)
    staging_bytes = pages_per_core * page_bytes
    filler_pages = (l1.total_bytes_free_per_bank - staging_bytes // 2) // 2048
    live_l1 = ttnn.from_torch(
        torch.zeros([1, 1, filler_pages * l1.num_banks, 1024], dtype=torch.bfloat16),
        device=device,
        memory_config=ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    free_below_live = live_l1.buffer_address() - ttnn.get_allocator_base_address(device, ttnn.BufferType.L1)
    assert page_bytes <= free_below_live < staging_bytes

    dram_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    run_overlapping_move(device, shape, TINY_DUMMY, layout, ttnn.bfloat16, dram_config)
    ttnn.deallocate(live_l1)


def test_move_op_to_sharded_with_one_page_free_below_input(device, expect_error):
    # The output is disjoint from the input, but the copy's two-page CB would cover the input and the bank-split
    # fallback can't write a sharded output, so the move must raise instead of corrupting data.
    l1 = empty_l1_view(device)
    grid = device.compute_with_storage_grid_size()
    if grid.x * grid.y != l1.num_banks:
        pytest.skip("Sizing assumes one L1 bank per compute core")
    pages_per_bank = 64
    shape = [1, 1, 32 * l1.num_banks, 32 * pages_per_bank]
    page_bytes = TILE_BYTES[ttnn.bfloat16]
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    tensor, fillers = l1_input_with_one_page_free_below(
        device, l1, torch_input, ttnn.TILE_LAYOUT, page_bytes, reserved_bytes=pages_per_bank * page_bytes
    )

    with expect_error(RuntimeError, "the copy's .* two-page CB would overlap the input or another L1 buffer"):
        ttnn.move(tensor, memory_config=height_sharded_on_grid(device, shape))
    for filler in fillers:
        ttnn.deallocate(filler)


def l1_shards(memory_layout, shard_shape, grid_y, grid_x):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid_x - 1, grid_y - 1))})
    return ttnn.MemoryConfig(
        memory_layout, ttnn.BufferType.L1, ttnn.ShardSpec(grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR)
    )


def nd_shards(buffer_type, shard_shape, num_nodes=4):
    """ND shards of shard_shape, round robin over the nodes (0, 0) to (num_nodes - 1, 0): cores in L1, banks in DRAM."""
    nodes = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_nodes - 1, 0))})
    spec = ttnn.NdShardSpec(
        ttnn.Shape(shard_shape), nodes, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.ROUND_ROBIN_1D
    )
    return ttnn.MemoryConfig(buffer_type, spec)


INTERLEAVED_TO_SHARDED = [
    # layout, shape, sharded memory_config of the output
    (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 8, 128), l1_shards(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (8, 32), 1, 4)),
    # The last shard is half full.
    (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 8, 96), l1_shards(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (8, 64), 1, 2)),
    (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 8, 96), nd_shards(ttnn.BufferType.DRAM, [1, 1, 4, 64])),
    (ttnn.TILE_LAYOUT, (1, 1, 64, 96), nd_shards(ttnn.BufferType.DRAM, [1, 1, 32, 64])),
    (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 10, 96), l1_shards(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, (4, 96), 1, 3)),
    (ttnn.TILE_LAYOUT, (1, 1, 64, 96), l1_shards(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (64, 64), 1, 2)),
    (ttnn.ROW_MAJOR_LAYOUT, (1, 1, 40, 96), l1_shards(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (20, 64), 2, 2)),
]
INTERLEAVED_TO_SHARDED_IDS = [
    "rm-width-4x32",
    "rm-width-96by64",
    "rm-nd-96by64",
    "tile-nd-96by64",
    "rm-height",
    "tile-width-96by64",
    "rm-block-96by64",
]


@pytest.mark.parametrize("layout, shape, sharded", INTERLEAVED_TO_SHARDED, ids=INTERLEAVED_TO_SHARDED_IDS)
@pytest.mark.parametrize("dtype", [ttnn.float32, ttnn.bfloat16, ttnn.int32], ids=["float32", "bfloat16", "int32"])
@pytest.mark.parametrize("input_buffer_type", [ttnn.BufferType.DRAM, ttnn.BufferType.L1], ids=["DRAM", "L1"])
def test_move_interleaved_into_sharded(layout, shape, sharded, dtype, input_buffer_type, device):
    """An interleaved tensor moved into a sharded memory_config keeps its values, also when the output's pages are
    parts of a row (WIDTH, BLOCK and ND shards of a ROW_MAJOR tensor) or its last shard is partly filled."""
    x = full_range_input(shape, dtype)
    input_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, input_buffer_type)
    input_tensor = ttnn.from_torch(x, dtype=dtype, layout=layout, device=device, memory_config=input_config)
    expected = ttnn.to_torch(input_tensor)

    output = ttnn.move(input_tensor, memory_config=sharded)

    assert not input_tensor.is_allocated()
    assert output.memory_config().memory_layout == sharded.memory_layout
    assert_exact(expected, ttnn.to_torch(output))


WHOLE_ROW_SHARDS = [
    # shape, sharded memory_config whose pages are whole rows, like the interleaved input's
    ((1, 1, 8, 96), l1_shards(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (8, 96), 1, 1)),
    ((1, 1, 8, 96), l1_shards(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (8, 128), 1, 1)),
    ((1, 1, 40, 96), l1_shards(ttnn.TensorMemoryLayout.BLOCK_SHARDED, (20, 96), 2, 1)),
    ((1, 1, 8, 96), nd_shards(ttnn.BufferType.L1, [1, 1, 4, 96], num_nodes=2)),
]
WHOLE_ROW_SHARDS_IDS = ["width-one-shard", "width-one-wider-shard", "block-one-column", "nd-whole-rows"]


@pytest.mark.parametrize("shape, sharded", WHOLE_ROW_SHARDS, ids=WHOLE_ROW_SHARDS_IDS)
@pytest.mark.parametrize("input_buffer_type", [ttnn.BufferType.DRAM, ttnn.BufferType.L1], ids=["DRAM", "L1"])
def test_move_row_major_into_whole_row_shards(device, shape, sharded, input_buffer_type):
    # Shards as wide as the rows keep one row per page, so the move copies them itself: across buffer types, or staged
    # when a 16-byte row freed above the L1 input makes the output overlap it.
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    mem_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, input_buffer_type)
    dummy = ttnn.from_torch(torch.zeros(TINY_DUMMY, dtype=torch.bfloat16), device=device, memory_config=mem_config)
    tensor = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=mem_config)
    ttnn.deallocate(dummy)

    output, strategy = move_with_strategy(tensor, sharded)

    assert strategy == ("MULTI_CORE" if input_buffer_type == ttnn.BufferType.DRAM else "MULTI_CORE_OVERLAP")
    assert not tensor.is_allocated()
    assert_exact(torch_input, ttnn.to_torch(output))


def test_move_shared_row_major_input_into_narrow_shards(device):
    # Width shards narrower than the rows are resharded from the input, but an input that another tensor shares is
    # returned unmoved, as for any other interleaved input.
    torch.manual_seed(0)
    torch_input = torch.randn([1, 1, 8, 128]).to(torch.bfloat16)
    tensor = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    alias = ttnn.view(tensor, tensor.shape)  # same shape: shares the input
    input_address = tensor.buffer_address()

    output = ttnn.move(tensor, memory_config=l1_shards(ttnn.TensorMemoryLayout.WIDTH_SHARDED, (8, 32), 1, 4))

    assert tensor.is_allocated()
    assert output.buffer_address() == input_address
    assert output.memory_config() == tensor.memory_config()
    assert_exact(torch_input, ttnn.to_torch(output))
    del alias


@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT], ids=["tile", "rm"])
def test_move_interleaved_into_sharded_at_input_address(layout, device):
    """An interleaved L1 tensor moved into height shards that take as many bytes per bank lands on the address the
    input had. The shards order the pages differently over the banks, so the data still has to be moved."""
    grid = device.compute_with_storage_grid_size()
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.L1).num_banks
    if grid.x * grid.y != num_banks:
        pytest.skip("Sizing assumes one L1 bank per compute core")
    pages_per_bank = 4
    # 2048-byte pages either way: a BFLOAT16 tile, or a row of 1024 values.
    shape = (32 * num_banks, 32 * pages_per_bank) if layout == ttnn.TILE_LAYOUT else (pages_per_bank * num_banks, 1024)
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, grid.y - 1))})
    shard_spec = ttnn.ShardSpec(cores, [shape[0] // num_banks, shape[1]], ttnn.ShardOrientation.ROW_MAJOR)
    sharded = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1, shard_spec)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16)
    input_tensor = ttnn.from_torch(
        x, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    input_address = input_tensor.buffer_address()

    output = ttnn.move(input_tensor, memory_config=sharded)

    assert not input_tensor.is_allocated()
    assert output.buffer_address() == input_address
    assert_exact(x, ttnn.to_torch(output))


@pytest.mark.parametrize(
    "rows_per_bank, shard_width, copied",
    [(3, 96, False), (1, 128, False), (3, 128, True)],
    ids=["three-rows-same-slots", "one-row-wider-slot", "three-rows-wider-slots"],
)
def test_move_row_major_into_one_row_shards_at_input_address(device, rows_per_bank, shard_width, copied):
    # One-row ND shards round robin over every DRAM bank keep each 90-value row in its bank and land on the input's
    # address. The input's rows take 192-byte slots and the output's 2 * shard_width bytes, so a row above a bank's
    # first one is in place, and needs no copy, only when the slots are the same size.
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    shape = [1, 1, rows_per_bank * num_banks, 90]
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    tensor = ttnn.from_torch(torch_input, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    input_address = tensor.buffer_address()
    sharded = nd_shards(ttnn.BufferType.DRAM, [1, 1, 1, shard_width], num_nodes=num_banks)

    output, strategy = move_with_strategy(tensor, sharded, dispatched=False)

    assert output.buffer_address() == input_address
    assert not tensor.is_allocated()
    assert_exact(torch_input, ttnn.to_torch(output))
    assert strategy == ("MULTI_CORE_OVERLAP" if copied else None)


@pytest.mark.parametrize("layout", [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT], ids=["RM-height", "TILE-nd"])
def test_move_interleaved_into_sharded_in_place(device, layout):
    # Shards of one page each, round robin over every DRAM bank in bank order, hold each page where the interleaved
    # input has it. The output lands on the input's address, so the move returns it without copying.
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    if layout == ttnn.ROW_MAJOR_LAYOUT:
        shape = [1, 1, num_banks, 1024]  # one row per bank
        banks = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(num_banks - 1, 0))})
        sharded = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.DRAM,
            ttnn.ShardSpec(banks, [1, 1024], ttnn.ShardOrientation.ROW_MAJOR),
        )
    else:
        shape = [1, 1, 64, 32 * num_banks]  # two tiles per bank
        sharded = nd_shards(ttnn.BufferType.DRAM, [1, 1, 32, 32], num_nodes=num_banks)
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    tensor = ttnn.from_torch(torch_input, layout=layout, device=device)
    input_address = tensor.buffer_address()

    output, strategy = move_with_strategy(tensor, sharded, dispatched=False)

    assert output.buffer_address() == input_address
    assert strategy is None
    assert not tensor.is_allocated()
    assert_exact(torch_input, ttnn.to_torch(output))


def test_move_op_overlap_dram_to_sharded_on_fewer_banks(device):
    # ND shards over 4 DRAM banks take more bytes per bank than the input interleaved over all of them. Freeing an
    # input-sized tensor below the input puts the output there, reaching into the input, so the move must stage it:
    # copied straight across, some pages are overwritten before another core reads them.
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    if num_banks <= 4:
        pytest.skip("Needs more than 4 DRAM banks")
    grid = device.compute_with_storage_grid_size()
    num_cores = grid.x * grid.y
    pages_per_core = 16
    shape, page_bytes = interleaved_shape(pages_per_core, num_cores, ttnn.TILE_LAYOUT, ttnn.bfloat16)
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    dram_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    below = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram_config
    )
    tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram_config)
    ttnn.deallocate(below)
    input_address = tensor.buffer_address()

    output, strategy = move_with_strategy(tensor, nd_shards(ttnn.BufferType.DRAM, [1, 1, 32, 32]))

    # One tile per shard over 4 banks: each bank holds a quarter of the tiles.
    output_bytes_per_bank = pages_per_core * num_cores // 4 * page_bytes
    assert output.buffer_address() < input_address < output.buffer_address() + output_bytes_per_bank
    assert_exact(torch_input, ttnn.to_torch(output))
    assert strategy == "MULTI_CORE_OVERLAP"


def test_move_op_dram_to_sharded_padding_over_input(device):
    # 33 tiles in two-tile ND shards round robin over 4 DRAM banks: bank 0 reserves 5 shards (10 tiles), but its last
    # shard is half padding, so it holds 9 tiles. Freeing 9 tiles per bank below the input puts the output there with
    # only its padding over the input, so the move copies straight across.
    num_banks = ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks
    if num_banks <= 4:
        pytest.skip("Needs more than 4 DRAM banks")
    pages_per_bank = 9
    page_bytes = TILE_BYTES[ttnn.bfloat16]
    shape = [1, 1, 32, 32 * 33]
    torch.manual_seed(0)
    torch_input = torch.randn(shape).to(torch.bfloat16)
    dram_config = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.DRAM)
    below = ttnn.from_torch(
        torch.zeros([1, 1, 32, 32 * pages_per_bank * num_banks], dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        device=device,
        memory_config=dram_config,
    )
    tensor = ttnn.from_torch(torch_input, layout=ttnn.TILE_LAYOUT, device=device, memory_config=dram_config)
    ttnn.deallocate(below)
    input_address = tensor.buffer_address()

    output, strategy = move_with_strategy(tensor, nd_shards(ttnn.BufferType.DRAM, [1, 1, 32, 64]))

    assert output.buffer_address() + pages_per_bank * page_bytes == input_address
    assert strategy == "MULTI_CORE"
    assert_exact(torch_input, ttnn.to_torch(output))
