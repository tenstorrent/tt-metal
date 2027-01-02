# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import contextlib
import warnings

import numpy as np
import pytest
import torch
import ttnn
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

from tests.ttnn.utils_for_testing import assert_allclose, assert_equal
from tests.ttnn.utils.docstring_support import (
    check_readable,
    docstring_dtype_layout_params,
    docstring_interleaved_buffer_type_params,
    interleaved_memory_config,
)
from tests.ttnn.unit_tests.operations.data_movement.data_movement_test_utils import (
    assert_exact,
    block_shards,
    contiguous_1d_shards,
    full_range_input,
    height_sharded_l1_config,
)

TILE_HEIGHT = 32


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([1, 4, 4, 2], [1, 4, 128, 2], 2),
        ([8, 8, 8, 8], [8, 8, 8, 8], -1),
        ([32, 64, 128], [32, 64, 128], -1),
        ([64, 128, 256], [64, 128, 128], -1),
        ([1, 2048, 1, 64], [1, 2048, 1, 32], -1),
        ([1, 1, 1, 1], [1, 1, 1, 1], -1),
        ([4, 4], [4, 4], 1),
        ([128, 64], [128, 32], 1),
        ([16, 16, 16], [16, 16, 16], 0),
        ([1, 1, 1, 1], [1, 1, 1, 1], 1),
        ([64, 128, 256], [64, 128, 128], 1),
        ([256, 2, 32], [160, 2, 32], 1),
        ([2, 256, 2, 32], [2, 128, 2, 32], 1),
        ([2, 32, 96], [2, 32, 32], 1),
        ([128, 128], [128, 64], 1),
        ([1, 2, 128, 1, 768], [1, 2, 8, 1, 768], 2),
        ([1, 2, 8, 1, 768], [1, 2, 8, 1, 128], -1),
        ([1, 2, 8, 2, 768], [1, 2, 8, 2, 128], -1),
        ([1, 1, 2, 8, 2, 768], [1, 1, 2, 8, 2, 128], -2),
    ],
)
def test_gather_general(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(
        0, input_shape[dim], index_shape, dtype=torch.int64
    )  # torch.int64 is required for torch.gather

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([8, 8, 8, 8], [8, 8, 8, 8], -1),
        ([32, 64, 128], [32, 64, 128], -1),
        ([64, 128, 256], [64, 128, 128], -1),
        ([1, 2048, 1, 64], [1, 2048, 1, 32], -1),
        ([1, 1, 1, 1], [1, 1, 1, 1], -1),
        ([64], [32], 0),
    ],
)
def test_gather_preallocated_output(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(0, input_shape[dim], index_shape, dtype=torch.int64)
    output = torch.zeros_like(index, dtype=torch_dtype)

    torch_gather = torch.gather(input, dim, index, out=output)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)
    ttnn_output = ttnn.from_torch(output, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)

    ttnn.gather(ttnn_input, dim, index=ttnn_index, out=ttnn_output)

    assert ttnn_output.shape == index.shape

    assert_allclose(torch_gather, ttnn.to_torch(ttnn_output))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([64], [32], 0),
        ([64], [32], -1),
        ([128], [64], 0),
        ([1000], [500], 0),
    ],
)
def test_gather_rank1(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(0, input_shape[dim], index_shape, dtype=torch.int64)

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([1, 1, 512, 64], [1, 1, 512, 32], -1),  # 16 cores
        ([1, 1, 2048, 64], [1, 1, 2048, 32], -1),  # 64 cores
        ([1, 1, 2240, 64], [1, 1, 2240, 32], -1),  # 70 cores
    ],
)
def test_gather_multicore_cases(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(
        0, input_shape[dim], index_shape, dtype=torch.int64
    )  # torch.int64 is required for torch.gather

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim, torch_input_datatype, ttnn_input_datatype, ttnn_index_datatype",
    [
        ([1, 1, 512, 64], [1, 1, 512, 32], -1, torch.float32, ttnn.float32, ttnn.uint16),
        ([128, 64], [128, 32], 1, torch.bfloat16, ttnn.bfloat16, ttnn.uint16),
        ([2, 32, 96], [2, 32, 32], -1, torch.float32, ttnn.float32, ttnn.uint32),
    ],
)
def test_gather_datatype_cases(
    input_shape, index_shape, dim, torch_input_datatype, ttnn_input_datatype, ttnn_index_datatype, device
):
    torch.manual_seed(0)

    input = torch.randn(input_shape, dtype=torch_input_datatype)
    index = torch.randint(
        0, input_shape[dim], index_shape, dtype=torch.int64
    )  # torch.int64 is required for torch.gather

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn_input_datatype, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn_index_datatype, layout=ttnn.Layout.TILE, device=device)

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([32, 256 * TILE_HEIGHT], [32, 64 * TILE_HEIGHT], -1),
        ([1, 1, 32, 256 * TILE_HEIGHT], [1, 1, 32, 128 * TILE_HEIGHT], -1),
        ([1, 1, 32, 63 * TILE_HEIGHT], [1, 1, 32, 63 * TILE_HEIGHT], -1),
        ([1, 1, 32, 20 * TILE_HEIGHT], [1, 1, 32, 20 * TILE_HEIGHT], -1),
        ([1, 1, 32, 96 * TILE_HEIGHT], [1, 1, 32, 96 * TILE_HEIGHT], -1),
        ([1, 1, 32, 256 * TILE_HEIGHT], [1, 1, 32, 256 * TILE_HEIGHT], -1),
        ([1, 151936], [1, 151936], -1),
        ([1, 128256], [1, 128256], -1),
        # Wt_input=8193 -> bitmap_words=257 > BITMAP_WORDS_MAX=256; exercises use_bitmap=false fallback.
        ([1, 262176], [1, 32], -1),
    ],
)
def test_gather_long_tensor(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    max_uint32 = np.iinfo(np.uint32).max
    max_idx_val = min(input_shape[dim], max_uint32)
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(0, max_idx_val, index_shape, dtype=torch.int64)  # torch.int64 is required for torch.gather

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint32, layout=ttnn.Layout.TILE, device=device)

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim, runs",
    [
        ([64, 64], [64, 32], -1, 10),
        ([1, 1, 32, 2048 * TILE_HEIGHT], [1, 1, 32, 2048 * TILE_HEIGHT], -1, 2),
        ([32, 128], [32, 128], -1, 5),
    ],
)
def test_gather_cache_run(input_shape, index_shape, dim, runs, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16

    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(0, input_shape[dim], index_shape, dtype=torch.int64)

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    for _ in range(runs):
        ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)
        assert ttnn_gather.shape == index.shape
        assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([32, 64, 128], [32, 64, 128], -1),
        ([32, 8192], [32, 2048], -1),
    ],
)
def test_gather_sub_core_grids(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(
        0, input_shape[dim], index_shape, dtype=torch.int64
    )  # torch.int64 is required for torch.gather

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)

    sub_core_grids = ttnn.CoreRangeSet(
        [
            ttnn.CoreRange(ttnn.CoreCoord(1, 0), ttnn.CoreCoord(3, 6)),
            ttnn.CoreRange(ttnn.CoreCoord(5, 0), ttnn.CoreCoord(6, 6)),
        ]
    )

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index, sub_core_grids=sub_core_grids)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


@pytest.mark.parametrize(
    "input_shape, index_shape, dim",
    [
        ([32, 32, 64 * TILE_HEIGHT], [32, 32, 64 * TILE_HEIGHT], -1),
        ([64, 64, 128 * TILE_HEIGHT], [64, 64, 128 * TILE_HEIGHT], -1),
    ],
)
def test_gather_multirow(input_shape, index_shape, dim, device):
    torch.manual_seed(0)

    torch_dtype = torch.bfloat16
    max_uint32 = np.iinfo(np.uint32).max
    max_idx_val = min(input_shape[dim], max_uint32)
    input = torch.randn(input_shape, dtype=torch_dtype)
    index = torch.randint(0, max_idx_val, index_shape, dtype=torch.int64)

    torch_gather = torch.gather(input, dim, index)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint32, layout=ttnn.Layout.TILE, device=device)

    ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_allclose(torch_gather, ttnn.to_torch(ttnn_gather))


# --- Codegen-path coverage ---
#
# ttnn.gather routes gate-supported cases to codegen and the rest to native, and offers no way to
# ask for one: the verification-only entries below live in the private module for that reason (see
# gather_force.hpp). The nightly routing suite only asserts the *rejected* cases fall back to
# native, so nothing there fails if a codegen kernel itself breaks -- these pin codegen and compare
# it against native on the same input. That comparison is exact because gather only moves values,
# so any mismatch is a real kernel bug rather than tolerance.
#
# One case per factory select_program_factory() can pick:
#   Wt_index == 1                    -> interleaved, one buffered index row per core
#   Wt_index >= 2 and Ht < the grid  -> tiled, index tile columns split across the cores
# The streaming factory is reached by L1 pressure rather than by shape, so its witness row has to be
# computed from the device; it gets its own test below.
_CODEGEN_CASES = [
    # (input_shape, index_shape, dim)
    ([1, 1, 32, 64], [1, 1, 32, 32], -1),
    ([1, 1, 128, 256], [1, 1, 128, 192], -1),
]
_CODEGEN_CASE_IDS = ["interleaved", "tiled"]

_force_native = ttnn._ttnn.operations.data_movement.gather_force_native
_force_codegen = ttnn._ttnn.operations.data_movement.gather_force_codegen

_TILE_BYTES = 32 * 32 * 2


def _codegen_tensors(device, input_shape, index_shape, dim):
    """The gathered axis fixes the index dtype: uint16 cannot name a position past 65535."""
    axis_len = input_shape[dim]
    xt = ttnn.from_torch(
        torch.rand(input_shape, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device
    )
    index = torch.randint(0, axis_len, index_shape, dtype=torch.int32)
    index_dtype = ttnn.uint16 if axis_len <= 65535 else ttnn.uint32
    return xt, ttnn.from_torch(index, dtype=index_dtype, layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.parametrize("input_shape, index_shape, dim", _CODEGEN_CASES, ids=_CODEGEN_CASE_IDS)
def test_gather_codegen(device, input_shape, index_shape, dim):
    torch.manual_seed(42)
    xt, it = _codegen_tensors(device, input_shape, index_shape, dim)

    golden = _force_native(xt, dim, it)
    output = _force_codegen(xt, dim, it)

    assert output.shape == golden.shape, f"Output shape {output.shape} does not match native shape {golden.shape}"
    assert_equal(ttnn.to_torch(golden), ttnn.to_torch(output))


def test_gather_codegen_streaming(device):
    # An input row the per-core SRAM budget can only just hold streams as ONE block whose depth is the
    # row itself; a wider row splits into two half-depth blocks and fits under any budget. So the
    # witness row is the budget in tile pages net of the index and output pages sharing it, and it
    # has to come from the device: Wormhole's SRAM is 36 pages smaller than Blackhole's, and a row
    # hardcoded for one is not brimful on the other. Wt_index then sizes the interleaved plan's
    # max(4, Wt_index)-deep output DFB past the same budget, so selection reaches streaming.
    torch.manual_seed(42)
    budget = ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_per_bank
    wt_input = (budget - 2 * _TILE_BYTES) // _TILE_BYTES
    xt, it = _codegen_tensors(device, [1, 1, 64, 32 * wt_input], [1, 1, 64, 32 * 16], -1)

    golden = _force_native(xt, -1, it)
    output = _force_codegen(xt, -1, it)

    assert_equal(ttnn.to_torch(golden), ttnn.to_torch(output))


@pytest.mark.parametrize("input_shape, index_shape, dim", _CODEGEN_CASES, ids=_CODEGEN_CASE_IDS)
def test_pc_gather_codegen(device, input_shape, index_shape, dim):
    torch.manual_seed(42)
    num_iters = 3
    # A distinct allocation per iteration: the cached program has to refresh its tensor bindings rather
    # than replay the first dispatch's addresses.
    tensors = [_codegen_tensors(device, input_shape, index_shape, dim) for _ in range(num_iters)]
    goldens = [ttnn.to_torch(_force_native(xt, dim, it)) for xt, it in tensors]

    for i in range(num_iters):
        xt, it = tensors[i]
        with device.cache_entries_counter.measure():
            output = _force_codegen(xt, dim, it)

        assert_equal(goldens[i], ttnn.to_torch(output))
        if i == 0:
            base_count = device.cache_entries_counter.total
        else:
            assert device.cache_entries_counter.total == base_count, "program cache entries differ on same configs"


# The codegen path picks its factory, and the streaming factory its block depth, off the LIVE SRAM
# frontier (gather_usable_l1), and compute_program_hash keys on the resulting plan. In eager mode a
# frontier that drops below what a cached plan was built against is caught on enqueue by
# ProgramImpl::validate_dataflow_buffer_region. A capture can re-decide nothing: it refuses to compile a
# program that is not already cached. So what a capture does depends entirely on whether the frontier
# it captures under is the one the warm-up cached a plan for, which is what this test pins down. It
# does not assert which factory served the call.
#
# The mirror-image question (a replay writing over SRAM allocated after the capture) is a framework
# property, not a gather one: it reproduces on the native prim too, and belongs to the documented
# "Unsafe allocations" contract, with TT_METAL_TRACE_ALLOC_TRACKING as its detector and coverage in
# tests/ttnn/unit_tests/base_functionality/test_single_device_trace.py. Testing it here would
# attribute a framework bug to this op. See
# tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrestness.md.
_TRACE_DEVICE_PARAMS = {"trace_region_size": 4 * 1024 * 1024}

# Mirrors kGatherWriteBatchTiles in gather_codegen_program_factory.hpp, which fixes the row-buffered output
# DFB's floor depth (gather_output_dfb_tiles). Hardcoded because the kernels take it as a compile-time
# constant and nothing exposes it to Python.
_GATHER_WRITE_BATCH_TILES = 4


def _best_effort(action):
    """Cleanup that must not mask the failure that made it necessary: once a capture has gone wrong
    these calls fail too, and the original error is the one worth surfacing."""
    try:
        action()
    except RuntimeError:
        pass


@contextlib.contextmanager
def _capturing(device):
    """Trace capture that closes even when the captured op raises.

    A queue left mid-capture fails every later call against the device, the teardown synchronize
    included, so without this one failed assertion wedges the card for the rest of the session.
    """
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        yield trace_id
    finally:
        _best_effort(lambda: ttnn.end_trace_capture(device, trace_id, cq_id=0))


def _interleaved_plan_bytes(wt_input, wt_index):
    """The row-buffered footprint gather_interleaved_fits_l1() weighs against the SRAM budget: Wt_input
    input pages, one index page and gather_output_dfb_tiles(Wt_index) output pages."""
    return (wt_input + 1 + max(_GATHER_WRITE_BATCH_TILES, wt_index)) * _TILE_BYTES


def _trace_row_width(device):
    """An input row whose row-buffered DFB plan needs about half a clear SRAM frontier.

    Halving the frontier then has to push select_program_factory() off that plan onto streaming, with
    both sides of the flip far enough from the boundary that per-bank alignment padding cannot decide
    it.
    """
    info = ttnn._ttnn.reports.get_device_info(device)
    wt_input = (info.cb_limit // 2) // _TILE_BYTES - (1 + _GATHER_WRITE_BATCH_TILES)
    if wt_input < 8:
        pytest.skip(f"device CB budget of {info.cb_limit} B is too small to size a row either side of the flip")
    return wt_input


def _pin_l1_headroom(device, plan_bytes, headroom_divisor):
    """Drop the live L1 frontier to plan_bytes/headroom_divisor above the CB base, inside the region
    the row-buffered plan needs.

    Interleaved L1 spreads pages round-robin over every bank, so a tensor of N tiles per bank lowers
    the lowest occupied address by the same amount on all of them; the contents are irrelevant, only
    the occupancy is. Where it lands is asserted rather than assumed, on both sides: above the region
    and the plan still fits, below the CB base and the tensor is not in worker L1 at all. Either way
    there is nothing left to collide with and every assertion downstream would hold vacuously.
    """
    info = ttnn._ttnn.reports.get_device_info(device)
    tiles_per_bank = (info.cb_limit - plan_bytes // headroom_divisor) // _TILE_BYTES
    if tiles_per_bank <= 0:
        pytest.skip("device L1 is too small to leave a meaningful headroom window")
    resident = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 32 * tiles_per_bank, 32 * info.l1_num_banks]),
        ttnn.bfloat16,
        ttnn.TILE_LAYOUT,
        device,
        ttnn.MemoryConfig(ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.BufferType.L1),
    )
    headroom = resident.buffer_address() - info.address_at_first_l1_cb_buffer
    print(
        f"\n[l1] cb_base={info.address_at_first_l1_cb_buffer} cb_limit={info.cb_limit} "
        f"plan={plan_bytes} pinned_at={resident.buffer_address()} headroom={headroom}"
    )
    if not 0 < headroom < plan_bytes:
        ttnn.deallocate(resident)
        pytest.fail(f"pinned L1 tensor left {headroom} B above the CB base, outside (0, {plan_bytes})")
    return resident


def _trace_case(device):
    """Device tensors, the DFB footprint their row-buffered plan needs, and a second host input to swap
    in after capture. Wt_index of 1 keeps selection on the row-buffered factory rather than the tiled
    one, so that footprint is the whole DFB region.

    The index is all zeros, so the expected result is column 0 of whatever input is resident. That
    keeps both goldens on the host: running a device op between the capture and the replay would
    allocate against the very frontier the test has pinned.
    """
    wt_input = _trace_row_width(device)
    shape = [1, 1, 64, 32 * wt_input]
    before_swap, after_swap = torch.randn(shape), torch.randn(shape)
    index = torch.zeros([1, 1, 64, 32], dtype=torch.int64)
    xt = ttnn.from_torch(before_swap, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    it = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    # Gathering then rounding equals rounding then gathering -- gather only selects elements -- so a
    # host golden taken this way is bit-exact against the bfloat16 device result.
    goldens = tuple(torch.gather(host, -1, index).bfloat16().float() for host in (before_swap, after_swap))
    return xt, it, _interleaved_plan_bytes(wt_input, 1), after_swap, goldens


@pytest.mark.parametrize(
    "pin_before_warmup",
    [
        True,
        pytest.param(
            False,
            marks=pytest.mark.xfail(
                reason="https://github.com/tenstorrent/tt-metal/issues/46533: a live-L1-derived plan "
                "misses the cache when the frontier moves between warm-up and capture, and a capture "
                "cannot compile the plan it then needs",
            ),
        ),
    ],
    ids=["warm_under_pressure", "warm_then_pressure"],
)
@pytest.mark.parametrize("device_params", [_TRACE_DEVICE_PARAMS], indirect=True)
@skip_for_slow_dispatch("trace capture requires fast dispatch")
def test_gather_codegen_trace_capture_under_pressure(device, pin_before_warmup):
    """Capturing with L1 constrained must record the plan that frontier admits.

    A capture compiles nothing: the program has to be cached already. warm_under_pressure warms up
    with the pin in place, so the constrained plan is the one cached and the capture finds it -- this
    is the case that shows the op IS trace-safe when a model warms up under the conditions it will
    capture under, which is what the framework asks of a caller
    (tech_reports/AdvancedPerformanceOptimizationsForModels/TraceCorrestness.md).

    warm_then_pressure warms up with L1 clear and pins afterwards -- the shape a model takes when it
    warms up before it traces. The frontier moved, so the plan the capture needs is a different one,
    and whether it is cached is not something the caller can arrange. That is #46533, a property of
    every live-L1-derived plan in the tree rather than of this op, so it is recorded here as xfail
    rather than worked around.
    """
    torch.manual_seed(42)
    xt, it, plan_bytes, after_swap, (golden_before, golden_after) = _trace_case(device)

    trace_id = None
    resident = None
    try:
        if pin_before_warmup:
            resident = _pin_l1_headroom(device, plan_bytes, 2)
        warm = _force_codegen(xt, -1, it)
        assert_equal(golden_before, ttnn.to_torch(warm))
        ttnn.deallocate(warm)
        entries_after_warmup = device.num_program_cache_entries()
        if not pin_before_warmup:
            resident = _pin_l1_headroom(device, plan_bytes, 2)

        with _capturing(device) as trace_id:
            output = _force_codegen(xt, -1, it)
        ttnn.synchronize_device(device)
        # The whole premise of the capture: the plan it needs was already cached, so it compiled
        # nothing. A capture that had to build a program would raise instead, so this is the check
        # that the warm-up cached the plan the pinned frontier actually admits.
        entries_after_capture = device.num_program_cache_entries()
        assert entries_after_capture == entries_after_warmup, (
            f"trace capture added {entries_after_capture - entries_after_warmup} program cache "
            f"entr(y/ies): the plan it needed was not the one warm-up cached"
        )

        # Swap the input, keeping the buffer address the trace baked. The assertion below needs it:
        # the capture already left a correct result in `output`, so against an unchanged input a
        # replay that never reached the device would compare equal too.
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(after_swap, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT), xt)
        ttnn.synchronize_device(device)

        ttnn.execute_trace(device, trace_id, blocking=True)
        ttnn.synchronize_device(device)
        assert_equal(golden_after, ttnn.to_torch(output))
    finally:
        if trace_id is not None:
            _best_effort(lambda: ttnn.release_trace(device, trace_id))
        if resident is not None:
            ttnn.deallocate(resident)


def test_gather_codegen_invalid_index_public_reproduction(device):
    # Keep the public #55819 hang witness in the pre-merge `-k codegen` selection;
    # the exhaustive reader/dtype/cache matrix remains in the nightly suite.
    torch.manual_seed(55819)
    x = torch.randn(64, 128, dtype=torch.bfloat16)
    index = torch.randint(0, 64, (32, 128), dtype=torch.int64)
    index[0, 0] = 0x800000
    xt = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    it = ttnn.from_torch(index.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.TILE_LAYOUT, device=device)
    out = ttnn.gather(xt, 0, it)
    ttnn.synchronize_device(device)
    actual = ttnn.to_torch(out)
    valid = index < x.shape[0]
    expected = torch.gather(x, 0, index.masked_fill(~valid, 0))
    assert actual.shape == expected.shape, f"Public gather reproduction returned shape {actual.shape}"
    assert torch.equal(actual[valid], expected[valid]), "Invalid index corrupted valid BF16 gather positions"


# --- Rank > 4 ---
# The leading rank - 3 dims are merged to reach 4D. Covers dim < rank - 3 (#60398) and an index smaller
# than the input on a merged dim (#56880). `tile` routes to codegen, `tile_native` pins native.
_RANK_GT_4_CASES = [
    # (input_shape, index_shape, dim)
    # Gathered axis inside the merged dim.
    ([2, 2, 32, 32, 64], [2, 2, 32, 32, 64], 1),
    ([2, 3, 1, 1, 32], [2, 3, 1, 1, 32], 0),
    ([2, 3, 1, 1, 32], [2, 3, 1, 1, 32], 1),
    ([2, 3, 4, 5, 64], [2, 3, 4, 5, 64], 0),
    ([2, 3, 2, 4, 5, 32], [2, 3, 2, 4, 5, 32], 0),
    ([2, 3, 2, 4, 5, 32], [2, 3, 2, 4, 5, 32], 1),
    ([2, 3, 2, 4, 5, 32], [2, 3, 2, 4, 5, 32], 2),
    # Index smaller than the input on an inner merged dim.
    ([2, 3, 4, 5, 64], [2, 2, 4, 5, 64], -1),
    ([2, 3, 4, 5, 64], [2, 2, 3, 5, 64], -1),
    ([2, 3, 4, 5, 6, 64], [2, 3, 2, 5, 6, 64], -1),
    ([2, 3, 4, 5, 64], [2, 2, 4, 5, 64], 2),
    # Both at once.
    ([2, 3, 4, 5, 64], [2, 2, 4, 5, 32], 0),
    ([2, 3, 4, 5, 64], [2, 2, 4, 5, 32], 1),
    # Controls, already correct before the fix.
    ([2, 3, 1, 1, 32], [2, 3, 1, 1, 32], 2),
    ([2, 3, 2, 4, 5, 32], [2, 3, 2, 4, 5, 32], 3),
    ([1, 2, 3, 4, 64], [1, 2, 3, 4, 64], 1),
    ([2, 3, 4, 5, 64], [1, 3, 4, 5, 64], -1),
]


@pytest.mark.parametrize("route", ["tile", "tile_native", "row_major"])
@pytest.mark.parametrize("input_shape, index_shape, dim", _RANK_GT_4_CASES)
def test_gather_rank_gt_4(input_shape, index_shape, dim, route, device):
    torch.manual_seed(0)

    input = torch.randn(input_shape, dtype=torch.bfloat16)
    index = torch.randint(0, input_shape[dim], index_shape, dtype=torch.int64)
    torch_gather = torch.gather(input, dim, index)

    layout = ttnn.ROW_MAJOR_LAYOUT if route == "row_major" else ttnn.TILE_LAYOUT
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=layout, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=layout, device=device)

    if route == "tile_native":
        ttnn_gather = _force_native(ttnn_input, dim, ttnn_index)
    else:
        ttnn_gather = ttnn.gather(ttnn_input, dim, index=ttnn_index)

    assert ttnn_gather.shape == index.shape
    assert_equal(torch_gather, ttnn.to_torch(ttnn_gather))


def test_gather_rank_gt_4_index_larger_on_merged_dim(device, expect_error):
    # [2, 3] and [3, 2] merge to the same extent; torch.gather rejects it too.
    input_shape, index_shape, dim = [2, 3, 4, 5, 64], [3, 2, 4, 5, 64], -1
    input = torch.randn(input_shape, dtype=torch.bfloat16)
    index = torch.randint(0, input_shape[dim], index_shape, dtype=torch.int64)

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.TILE_LAYOUT, device=device)
    with expect_error(RuntimeError, "exceeds the input tensor size"):
        ttnn.gather(ttnn_input, dim, index=ttnn_index)


@pytest.mark.parametrize(
    "input_shape, index_shape",
    [
        ([3, 4, 64], [1, 3, 4, 32]),
        ([1, 2, 3, 4, 64], [2, 3, 4, 64]),
        ([], [1]),
        ([2], []),
    ],
)
def test_gather_rank_mismatch(input_shape, index_shape, device, expect_error):
    ttnn_input = ttnn.from_torch(
        torch.randn(input_shape, dtype=torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    ttnn_index = ttnn.from_torch(
        torch.zeros(index_shape, dtype=torch.int32), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    with expect_error(RuntimeError, "same number of dimensions"):
        ttnn.gather(ttnn_input, -1, index=ttnn_index)


@pytest.mark.parametrize("operand", ["input", "index", "output"])
@pytest.mark.parametrize("tile", [[16, 32], [32, 16]], ids=["16x32", "32x16"])
@pytest.mark.parametrize("dim", [-1, -2])
def test_gather_rejects_non_32x32_tile(device, operand, tile, dim, expect_error):
    input = torch.randn([2, 1, 64, 128], dtype=torch.bfloat16)
    index = torch.randint(0, input.shape[dim], [2, 1, 64, 128], dtype=torch.int32)

    def tile_for(name):
        return ttnn.Tile(tile) if operand == name else ttnn.Tile([32, 32])

    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=tile_for("input"), device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint32, layout=ttnn.TILE_LAYOUT, tile=tile_for("index"), device=device)
    ttnn_output = None
    if operand == "output":
        ttnn_output = ttnn.from_torch(
            torch.zeros_like(input), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, tile=ttnn.Tile(tile), device=device
        )
    with expect_error(RuntimeError, f"has a {tile[0]}x{tile[1]} tile"):
        ttnn.gather(ttnn_input, dim, index=ttnn_index, out=ttnn_output)


def test_gather_rejects_row_major_out_for_tile_input(device, expect_error):
    torch.manual_seed(0)
    input = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    index = torch.randint(0, 64, (1, 1, 32, 32), dtype=torch.int64)
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)
    ttnn_output = ttnn.from_torch(torch.zeros(1, 1, 32, 32), ttnn.bfloat16, layout=ttnn.Layout.ROW_MAJOR, device=device)
    neighbour = ttnn.from_torch(
        torch.full((1, 1, 512, 1024), 768.0), ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device
    )
    with expect_error(RuntimeError, "Output tensor layout must match the input tensor layout"):
        ttnn.gather(ttnn_input, -1, index=ttnn_index, out=ttnn_output)
    assert torch.equal(ttnn.to_torch(neighbour), torch.full((1, 1, 512, 1024), 768.0, dtype=torch.bfloat16))


def test_gather_row_major_out_for_row_major_input(device):
    torch.manual_seed(0)
    input = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    index = torch.randint(0, 64, (1, 1, 32, 32), dtype=torch.int64)
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.ROW_MAJOR, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.ROW_MAJOR, device=device)
    ttnn_output = ttnn.from_torch(torch.zeros(1, 1, 32, 32), ttnn.bfloat16, layout=ttnn.Layout.ROW_MAJOR, device=device)
    ttnn.gather(ttnn_input, -1, index=ttnn_index, out=ttnn_output)
    assert torch.equal(ttnn.to_torch(ttnn_output), torch.gather(input, -1, index))


@pytest.mark.parametrize("layout", [ttnn.Layout.TILE, ttnn.Layout.ROW_MAJOR])
@pytest.mark.parametrize("out_dtype", [ttnn.float32, ttnn.uint16])
def test_gather_rejects_out_with_different_dtype(layout, out_dtype, device, expect_error):
    torch.manual_seed(0)
    input = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    index = torch.randint(0, 64, (1, 1, 32, 32), dtype=torch.int64)
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=layout, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=layout, device=device)
    ttnn_output = ttnn.from_torch(torch.zeros(1, 1, 32, 32), out_dtype, layout=layout, device=device)
    with expect_error(RuntimeError, "Output tensor dtype must match the input tensor dtype"):
        ttnn.gather(ttnn_input, -1, index=ttnn_index, out=ttnn_output)


# sparse_grad is deprecated but still accepted for existing callers, see issue #64304.
def test_gather_deprecated_sparse_grad(device, expect_error):
    torch.manual_seed(0)
    input = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    index = torch.randint(0, 64, (1, 1, 32, 32), dtype=torch.int64)
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)
    message = "the sparse_grad argument of ttnn.gather is deprecated and will be removed; use a call without sparse_grad instead."
    with pytest.warns(FutureWarning, match=message):
        ttnn_output = ttnn.gather(ttnn_input, -1, index=ttnn_index, sparse_grad=False)
    assert torch.equal(ttnn.to_torch(ttnn_output), torch.gather(input, -1, index))
    with pytest.warns(FutureWarning, match=message), expect_error(RuntimeError, "sparse_grad=True is not supported"):
        ttnn.gather(ttnn_input, -1, index=ttnn_index, sparse_grad=True)


def test_gather_without_sparse_grad_does_not_warn(device):
    input = torch.randn(1, 1, 32, 64, dtype=torch.bfloat16)
    index = torch.randint(0, 64, (1, 1, 32, 32), dtype=torch.int64)
    ttnn_input = ttnn.from_torch(input, ttnn.bfloat16, layout=ttnn.Layout.TILE, device=device)
    ttnn_index = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.Layout.TILE, device=device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        ttnn_output = ttnn.gather(ttnn_input, -1, index=ttnn_index)
    assert torch.equal(ttnn.to_torch(ttnn_output), torch.gather(input, -1, index))


def test_gather_rank1_nd_sharded_input(device):
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 3))])
    nd_shard_spec = ttnn.NdShardSpec(
        ttnn.Shape([64]), grid, ttnn.ShardOrientation.ROW_MAJOR, ttnn.ShardDistributionStrategy.CONTIGUOUS_1D
    )
    memory_config = ttnn.MemoryConfig(ttnn.BufferType.L1, nd_shard_spec)
    torch_input = torch.arange(256, dtype=torch.float32).to(torch.bfloat16)
    torch_index = torch.arange(255, -1, -1, dtype=torch.int32)
    tt_input = ttnn.from_torch(
        torch_input, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )
    tt_index = ttnn.from_torch(
        torch_index, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config
    )

    output = ttnn.gather(tt_input, 0, index=tt_index, memory_config=ttnn.L1_MEMORY_CONFIG)

    assert_equal(torch.gather(torch_input, 0, torch_index.long()), ttnn.to_torch(output))


@pytest.mark.parametrize("buffer_type", docstring_interleaved_buffer_type_params(ttnn.gather))
@pytest.mark.parametrize(
    "dtype, layout", docstring_dtype_layout_params(ttnn.gather, "Supported dtypes and layouts for input tensor values")
)
def test_gather_docstring_supported_inputs(dtype, layout, buffer_type, device):
    """Runs every input dtype, layout and interleaved buffer type the ttnn.gather docstring lists."""
    check_readable(dtype, layout, buffer_type)
    memory_config = interleaved_memory_config(buffer_type)
    input_tensor = ttnn.from_torch(
        full_range_input((64, 128), dtype), dtype=dtype, layout=layout, device=device, memory_config=memory_config
    )
    index = torch.randint(0, 128, (32, 96), dtype=torch.int64)
    index_tensor = ttnn.from_torch(
        index.to(torch.int32), dtype=ttnn.uint32, layout=layout, device=device, memory_config=memory_config
    )
    output = ttnn.gather(input_tensor, -1, index=index_tensor, memory_config=memory_config)

    assert output.dtype == dtype
    assert output.layout == layout
    assert output.memory_config().buffer_type == buffer_type
    assert_exact(torch.gather(ttnn.to_torch(input_tensor).to(torch.float64), -1, index), ttnn.to_torch(output))


@pytest.mark.parametrize(
    "index_dtype, layout",
    docstring_dtype_layout_params(ttnn.gather, "Supported dtypes and layouts for index tensor values"),
)
def test_gather_docstring_supported_index_inputs(index_dtype, layout, device):
    """Runs every index dtype and layout the ttnn.gather docstring lists."""
    check_readable(index_dtype, layout)
    input_tensor = ttnn.from_torch(full_range_input((64, 128), ttnn.bfloat16), layout=layout, device=device)
    index = torch.randint(0, 128, (32, 96), dtype=torch.int64)
    index_tensor = ttnn.from_torch(index.to(torch.int32), dtype=index_dtype, layout=layout, device=device)
    output = ttnn.gather(input_tensor, -1, index=index_tensor)

    assert_exact(torch.gather(ttnn.to_torch(input_tensor), -1, index), ttnn.to_torch(output))


def test_gather_rm_nd_sharded_subaligned_input_rows(device):
    # [1, 1, 32, 4] ND shards: 8-byte shard rows, not a multiple of the 16-byte L1 alignment, which the sharded reads
    # cannot split. gather moves such an input to interleaved memory first.
    x = ((torch.arange(32 * 64) % 97 - 48) / 8).reshape(1, 1, 32, 64).to(torch.bfloat16)
    spec = ttnn.NdShardSpec(
        ttnn.Shape([1, 1, 32, 4]),
        ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 1))}),
        ttnn.ShardOrientation.ROW_MAJOR,
        ttnn.ShardDistributionStrategy.CONTIGUOUS_1D,
    )
    t = ttnn.from_torch(
        x, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.MemoryConfig(ttnn.BufferType.L1, spec)
    )
    index = torch.randint(0, 64, (1, 1, 32, 64), generator=torch.Generator().manual_seed(0), dtype=torch.int32)
    i = ttnn.from_torch(
        index, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )

    output = ttnn.gather(t, -1, index=i)

    assert_equal(torch.gather(x, -1, index.long()), ttnn.to_torch(output))


# ROW_MAJOR block shards one row high on two or more shard columns: gather moves them to interleaved memory (#67023).
@pytest.mark.parametrize("shard_cols", [2, 4])
@pytest.mark.parametrize("rows", [2, 3, 4])
@pytest.mark.parametrize("shard_h", [1, 2], ids=["one_row_shard", "two_row_shard"])
def test_gather_rm_from_block_shard_rows(device, shard_h, rows, shard_cols):
    torch.manual_seed(0)
    in_rows = rows * shard_h
    width = 16 * shard_cols
    x = full_range_input([1, 1, in_rows, width], ttnn.bfloat16)
    index = torch.randint(0, width, (1, 1, in_rows, width), dtype=torch.int64)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=block_shards((shard_h, 16), rows, shard_cols),
    )
    i = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.gather(t, -1, index=i, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    assert_exact(torch.gather(x, -1, index), ttnn.to_torch(output))


def test_gather_rm_from_folded_nd_shard_rows(device):
    # [1, 1, 1, 16] ND shards of 64-wide rows fold the same way as a one-row BLOCK shard.
    torch.manual_seed(0)
    x = full_range_input([1, 1, 16, 64], ttnn.bfloat16)
    index = torch.randint(0, 64, (1, 1, 16, 64), dtype=torch.int64)
    t = ttnn.from_torch(
        x,
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=contiguous_1d_shards([1, 1, 1, 16], num_cores=4),
    )
    i = ttnn.from_torch(index, ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)

    output = ttnn.gather(t, -1, index=i, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    assert_exact(torch.gather(x, -1, index), ttnn.to_torch(output))


# A sharded ROW_MAJOR index pads its rows to a multiple of the shard width. The output's rows can be narrower, so
# only the index's logical columns may be written to them.
@pytest.mark.parametrize(
    "shape, input_config, index_config, output_config",
    [
        (
            [1, 1, 64, 96],
            ttnn.DRAM_MEMORY_CONFIG,
            ttnn.create_sharded_memory_config(
                (64, 64),
                core_grid=ttnn.CoreGrid(y=1, x=2),
                strategy=ttnn.ShardStrategy.WIDTH,
                use_height_and_width_as_shard_shape=True,
            ),
            ttnn.create_sharded_memory_config(
                (64, 32),
                core_grid=ttnn.CoreGrid(y=1, x=3),
                strategy=ttnn.ShardStrategy.WIDTH,
                use_height_and_width_as_shard_shape=True,
            ),
        ),
        ([1, 1, 64, 96], ttnn.DRAM_MEMORY_CONFIG, block_shards((32, 64), 2, 2), block_shards((32, 32), 2, 3)),
        (
            [1, 1, 64, 40],
            ttnn.DRAM_MEMORY_CONFIG,
            ttnn.create_sharded_memory_config(
                (16, 64),
                core_grid=ttnn.CoreGrid(y=1, x=4),
                strategy=ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            ),
            ttnn.create_sharded_memory_config(
                (16, 40),
                core_grid=ttnn.CoreGrid(y=1, x=4),
                strategy=ttnn.ShardStrategy.HEIGHT,
                use_height_and_width_as_shard_shape=True,
            ),
        ),
        (
            [3, 2, 33, 160],
            contiguous_1d_shards([2, 1, 16, 96], grid_end=(3, 2)),
            contiguous_1d_shards([2, 1, 16, 96], grid_end=(3, 2)),
            block_shards((66, 32), 3, 5),
        ),
    ],
    ids=["width", "block", "height", "nd"],
)
def test_gather_rm_index_rows_padded_to_shard_width(device, shape, input_config, index_config, output_config):
    x = full_range_input(shape, ttnn.bfloat16)
    index = torch.randint(0, shape[-1], shape, generator=torch.Generator().manual_seed(0), dtype=torch.int64)
    t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=input_config)
    i = ttnn.from_torch(index, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=index_config)

    output = ttnn.gather(t, -1, index=i, memory_config=output_config)

    assert output.memory_config() == output_config
    assert_exact(torch.gather(x, -1, index), ttnn.to_torch(output))


# The same padded index rows with an interleaved output, on the single- and multi-core factories. L1 allocates from
# the top down, so `neighbor`, allocated just before `out`, sits right after it.
@pytest.mark.parametrize(
    "shape, index_shard_shape",
    [([1, 1, 64, 96], [64, 64]), ([1, 1, 8, 2080], [8, 1056])],
    ids=["single_core", "multi_core"],
)
def test_gather_rm_padded_index_rows_stay_in_output(device, shape, index_shard_shape):
    x = full_range_input(shape, ttnn.bfloat16)
    index = torch.randint(0, shape[-1], shape, generator=torch.Generator().manual_seed(0), dtype=torch.int64)
    index_config = ttnn.create_sharded_memory_config(
        index_shard_shape,
        core_grid=ttnn.CoreGrid(y=1, x=2),
        strategy=ttnn.ShardStrategy.WIDTH,
        use_height_and_width_as_shard_shape=True,
    )
    t = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    i = ttnn.from_torch(index, ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=index_config)
    fill = torch.full(shape, 7, dtype=torch.bfloat16)
    neighbor = ttnn.from_torch(
        fill, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=ttnn.L1_MEMORY_CONFIG
    )
    out = ttnn.from_torch(
        torch.zeros(shape, dtype=torch.bfloat16),
        ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )

    ttnn.gather(t, -1, index=i, out=out)

    assert_exact(torch.gather(x, -1, index), ttnn.to_torch(out))
    assert_exact(fill, ttnn.to_torch(neighbor))


# The tensors of a cached program are bound by address, so a second dispatch on replacement allocations has to
# refresh them. Each case sits on a different native factory: width in tiles (or index width) picks single or multi core.
@pytest.mark.parametrize(
    "layout, input_width, index_width",
    [
        (ttnn.TILE_LAYOUT, 61 * 32, 61 * 32),
        (ttnn.TILE_LAYOUT, 8 * 32, 62 * 32),
        (ttnn.ROW_MAJOR_LAYOUT, 1920, 1920),
        (ttnn.ROW_MAJOR_LAYOUT, 1920, 1984),
        (ttnn.ROW_MAJOR_LAYOUT, 1984, 1984),
    ],
    ids=[
        "tile_wide_input_wide_index",
        "tile_narrow_input_wide_index",
        "rm_index_1920",
        "rm_index_1984",
        "rm_both_1984",
    ],
)
def test_gather_native_cache_hit_replacement_allocations(device, layout, input_width, index_width):
    input_shape, index_shape = [1, 1, 32, input_width], [1, 1, 32, index_width]

    def make_operands(seed):
        generator = torch.Generator().manual_seed(seed)
        x = torch.randn(input_shape, generator=generator).to(torch.bfloat16)
        index = torch.randint(0, input_width, index_shape, generator=generator, dtype=torch.int64)
        xt = ttnn.from_torch(x, ttnn.bfloat16, layout=layout, device=device)
        it = ttnn.from_torch(index, ttnn.uint16, layout=layout, device=device)
        return x, index, xt, it

    entries_before_first = device.num_program_cache_entries()
    x_first, index_first, xt_first, it_first = make_operands(1)
    out_first = _force_native(xt_first, -1, it_first)

    entries_after_first = device.num_program_cache_entries()
    assert entries_after_first > entries_before_first, "first dispatch did not populate the program cache"
    # The first operands stay alive, so the second set cannot reuse their addresses.
    x_second, index_second, xt_second, it_second = make_operands(2)
    out_second = _force_native(xt_second, -1, it_second)

    assert device.num_program_cache_entries() == entries_after_first, "second dispatch missed the program cache"
    assert_exact(torch.gather(x_first, -1, index_first), ttnn.to_torch(out_first))
    assert_exact(torch.gather(x_second, -1, index_second), ttnn.to_torch(out_second))


# The row-major multi-core factory splits each index row across cores in whole alignment units. Mirrors its split so a
# case can check that a core's slice straddles a shard boundary.
_L1_ALIGNMENT_BYTES = 16


def _rm_multi_core_slices(num_cores, index_width, index_elem_size, output_elem_size):
    w_unit = np.lcm(
        _L1_ALIGNMENT_BYTES // np.gcd(_L1_ALIGNMENT_BYTES, index_elem_size),
        _L1_ALIGNMENT_BYTES // np.gcd(_L1_ALIGNMENT_BYTES, output_elem_size),
    )
    units = -(-index_width // w_unit)
    cores = min(num_cores, units)
    per_core, extra = divmod(units, cores)
    slices, start = [], 0
    for core in range(cores):
        width = min((per_core + (core < extra)) * w_unit, index_width - start)
        slices.append((start, width))
        start += width
    return slices


_SHARDED_INDEX_WIDTH = 2240
_SHARD_WIDTH = 280
_GATHER_GRID = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(4, 2))])


@pytest.mark.parametrize("index_dtype", [ttnn.uint16, ttnn.uint32], ids=["uint16_index", "uint32_index"])
@pytest.mark.parametrize("sharding", ["height", "width", "block"])
def test_gather_native_rm_multi_core_sharded(device, sharding, index_dtype):
    # Index rows wider than 1920 select the multi-core row-major factory. The 280-wide shards of width and block
    # sharding do not divide the 15-core split, so a core's slice crosses a shard boundary.
    torch.manual_seed(0)
    rows = 64 if sharding == "block" else 32
    shape = [1, 1, rows, _SHARDED_INDEX_WIDTH]
    if sharding == "height":
        memory_config = height_sharded_l1_config(shape, 8)
    elif sharding == "width":
        memory_config = ttnn.create_sharded_memory_config(
            (rows, _SHARD_WIDTH),
            core_grid=ttnn.CoreGrid(y=1, x=_SHARDED_INDEX_WIDTH // _SHARD_WIDTH),
            strategy=ttnn.ShardStrategy.WIDTH,
            use_height_and_width_as_shard_shape=True,
        )
    else:
        memory_config = block_shards((rows // 2, _SHARD_WIDTH), 2, _SHARDED_INDEX_WIDTH // _SHARD_WIDTH)

    if sharding != "height":
        index_elem_size = 2 if index_dtype == ttnn.uint16 else 4
        slices = _rm_multi_core_slices(_GATHER_GRID.num_cores(), _SHARDED_INDEX_WIDTH, index_elem_size, 2)
        assert any(start // _SHARD_WIDTH != (start + width - 1) // _SHARD_WIDTH for start, width in slices)

    x = full_range_input(shape, ttnn.bfloat16)
    index = torch.randint(0, _SHARDED_INDEX_WIDTH, shape, dtype=torch.int64)
    xt = ttnn.from_torch(x, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)
    it = ttnn.from_torch(index, index_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device, memory_config=memory_config)

    output = _force_native(xt, -1, it, memory_config=memory_config, sub_core_grids=_GATHER_GRID)

    assert output.memory_config() == memory_config
    assert_exact(torch.gather(x, -1, index), ttnn.to_torch(output))
