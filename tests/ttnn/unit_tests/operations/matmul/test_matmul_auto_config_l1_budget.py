# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""
ttnn.matmul without a program config and free L1 (#48275).

The auto config sizes its blocking against a fixed L1 budget (the device's program L1 with nothing allocated), so the
program config, and with it the program cache key, depends only on the inputs, the attributes and the device. Only
when a size it found to fit that budget does not fit in the L1 that is free does it shrink the blocking to the free
L1, as it always did; inside a trace capture that case is fatal, because the program then depends on what else is
allocated.

These tests occupy L1 with an interleaved L1 tensor to move the free L1 between calls:

- the fixed-budget blocking fits: same program cache entry whatever is free, also inside a trace capture;
- it does not fit, inside a trace capture: a fatal error that points to MatmulProgramConfig;
- an explicit program config inside a trace capture: works, whatever is free;
- it does not fit, outside a trace capture: the blocking shrinks and the matmul runs.
"""

import math

import pytest
import torch

import ttnn
from tests.ttnn.utils_for_testing import assert_with_pcc
from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

TRACE_DEVICE_PARAMS = {"trace_region_size": 1024 * 1024}
BF16_TILE_BYTES = 32 * 32 * 2
# Free L1 per core left for the matmul that must shrink: less than the fixed-budget blocking of BIG needs on Wormhole
# and Blackhole, enough for a shrunk blocking.
SHRUNK_FREE_L1_BYTES = 128 * 1024
# Free L1 per core left for the 512-wide matmul with A in L1: below what its provisional 16x16-tile block needs
# (1,310,720 B) and above what the 8x8-tile block it shrinks to needs (393,216 B).
A_IN_L1_FREE_L1_BYTES = 512 * 1024
# M, K, N. The fixed-budget blocking of BIG (all DRAM) does not fit in SHRUNK_FREE_L1_BYTES; SMALL's is one tile.
BIG = (2048, 2048, 2048)
SMALL = (128, 256, 192)


@pytest.fixture
def isolate_program_cache(device):
    device.disable_and_clear_program_cache()
    device.enable_program_cache()
    yield
    device.disable_and_clear_program_cache()


def free_l1_per_core(device):
    return ttnn.get_memory_view(device, ttnn.BufferType.L1).total_bytes_free_per_bank


def occupy_l1(device, leave_free_bytes):
    """An interleaved L1 tensor that leaves about `leave_free_bytes` of L1 free on every core (one tile per core for
    each tile row)."""
    view = ttnn.get_memory_view(device, ttnn.BufferType.L1)
    tiles_per_core = (view.total_bytes_free_per_bank - leave_free_bytes) // BF16_TILE_BYTES
    assert tiles_per_core > 0, "L1 is already fuller than the test wants it"
    # written from the host: no device program, so the program cache counts only matmuls
    filler = ttnn.from_torch(
        torch.zeros((1, 1, 32 * tiles_per_core, 32 * view.num_banks), dtype=torch.bfloat16),
        layout=ttnn.TILE_LAYOUT,
        dtype=ttnn.bfloat16,
        device=device,
        memory_config=ttnn.L1_MEMORY_CONFIG,
    )
    free_now = free_l1_per_core(device)
    assert free_now <= leave_free_bytes + 2 * BF16_TILE_BYTES, f"the filler left {free_now} B free per core"
    return filler


def make_inputs(device, shape, a_memory_config=ttnn.DRAM_MEMORY_CONFIG, seed=0):
    m, k, n = shape
    torch.manual_seed(seed)
    torch_a = torch.randn((1, 1, m, k), dtype=torch.float32)
    torch_b = torch.randn((1, 1, k, n), dtype=torch.float32)
    a = ttnn.from_torch(
        torch_a, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device, memory_config=a_memory_config
    )
    b = ttnn.from_torch(torch_b, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=device)
    return torch.matmul(torch_a, torch_b), a, b


def small_blocking_config(device, shape):
    """An explicit 2D multicast config with one-tile blocks: it fits in any L1 a matmul can run in."""
    m, k, n = shape
    grid = device.compute_with_storage_grid_size()
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(grid.x, grid.y),
        in0_block_w=1,
        out_subblock_h=1,
        out_subblock_w=1,
        out_block_h=1,
        out_block_w=1,
        per_core_M=math.ceil(m / 32 / grid.y),
        per_core_N=math.ceil(n / 32 / grid.x),
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


def capture_and_replay(device, run):
    """Captures `run()` in a trace, replays it and returns its output as a torch tensor."""
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        output = run()
    finally:
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        return ttnn.to_torch(output).to(torch.float32)
    finally:
        ttnn.release_trace(device, trace_id)


@pytest.mark.parametrize(
    "shape, a_memory_config",
    [
        (SMALL, ttnn.DRAM_MEMORY_CONFIG),
        ((1024, 1024, 1024), ttnn.DRAM_MEMORY_CONFIG),
        # With A in L1 the selection first sizes a provisional 16x16-tile block, which fits an empty L1 only. Here it
        # is clamped to the 8x8-tile matmul, so the config is the same when the 16x16 block no longer fits.
        ((256, 512, 256), ttnn.L1_MEMORY_CONFIG),
    ],
    ids=["small_dram", "1024_dram", "256_a_in_l1"],
)
def test_matmul_auto_config_cache_key_ignores_free_l1(device, isolate_program_cache, shape, a_memory_config):
    """The fixed-budget blocking fits: one program cache entry, whatever L1 is free."""
    reference, a, b = make_inputs(device, shape, a_memory_config)

    assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b)).to(torch.float32), 0.999)
    entries = device.num_program_cache_entries()

    for fraction_left in (0.75, 0.5):
        filler = occupy_l1(device, int(free_l1_per_core(device) * fraction_left))
        assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b)).to(torch.float32), 0.999)
        assert (
            device.num_program_cache_entries() == entries
        ), f"the auto config changed with {fraction_left:.0%} of L1 left free: its program cache key depends on free L1"
        filler.deallocate()


@skip_for_slow_dispatch("trace capture requires fast dispatch")
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "shape, a_memory_config",
    [((1024, 1024, 1024), ttnn.DRAM_MEMORY_CONFIG), ((256, 512, 256), ttnn.L1_MEMORY_CONFIG)],
    ids=["1024_dram", "256_a_in_l1"],
)
def test_matmul_auto_config_in_trace_hits_cache_from_another_l1_state(
    device, isolate_program_cache, shape, a_memory_config
):
    """Warmed up on an empty L1, captured with half of L1 taken: the capture hits the warm-up's cache entry."""
    reference, a, b = make_inputs(device, shape, a_memory_config)

    assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b)).to(torch.float32), 0.999)
    entries = device.num_program_cache_entries()

    filler = occupy_l1(device, free_l1_per_core(device) // 2)
    output = capture_and_replay(device, lambda: ttnn.matmul(a, b))
    assert (
        device.num_program_cache_entries() == entries
    ), "the capture missed the program cache: the auto config's program cache key depends on free L1"
    assert_with_pcc(reference, output, 0.999)
    filler.deallocate()


@skip_for_slow_dispatch("trace capture requires fast dispatch")
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize(
    "shape, a_memory_config, leave_free_bytes",
    [
        (BIG, ttnn.DRAM_MEMORY_CONFIG, SHRUNK_FREE_L1_BYTES),
        # A in L1: the provisional 16x16-tile block the selection sizes first fits an empty L1 only, and this
        # 16x16-tile matmul gets another config without it. The free L1 is set between the two estimates, so the
        # shrink does not depend on how much L1 the device has.
        ((512, 512, 512), ttnn.L1_MEMORY_CONFIG, A_IN_L1_FREE_L1_BYTES),
    ],
    ids=["2048_dram", "512_a_in_l1"],
)
def test_matmul_auto_config_that_must_shrink_is_fatal_in_trace(
    device, isolate_program_cache, expect_error, shape, a_memory_config, leave_free_bytes
):
    """The fixed-budget blocking does not fit in the free L1: fatal inside a trace capture, and the same capture then
    takes the matmul with an explicit program config."""
    reference, a, b = make_inputs(device, shape, a_memory_config)
    program_config = small_blocking_config(device, shape)
    # a capture cannot compile a program: warm up the explicit config's
    ttnn.matmul(a, b, program_config=program_config).deallocate()
    filler = occupy_l1(device, leave_free_bytes)

    def run():
        with expect_error(RuntimeError, "without a program config is not trace-safe") as error:
            ttnn.matmul(a, b)
        assert "Pass a MatmulProgramConfig" in str(error.value)
        return ttnn.matmul(a, b, program_config=program_config)

    output = capture_and_replay(device, run)
    assert_with_pcc(reference, output, 0.99)
    filler.deallocate()


@skip_for_slow_dispatch("trace capture requires fast dispatch")
@pytest.mark.parametrize("device_params", [TRACE_DEVICE_PARAMS], indirect=True)
@pytest.mark.parametrize("leave_free_bytes", [None, SHRUNK_FREE_L1_BYTES], ids=["empty_l1", "little_l1_free"])
def test_matmul_explicit_config_in_trace(device, isolate_program_cache, leave_free_bytes):
    """An explicit program config is used as given inside a trace capture, whatever L1 is free."""
    reference, a, b = make_inputs(device, BIG)
    program_config = small_blocking_config(device, BIG)

    # warm up on an empty L1
    assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b, program_config=program_config)).to(torch.float32), 0.99)
    entries = device.num_program_cache_entries()

    filler = occupy_l1(device, leave_free_bytes) if leave_free_bytes is not None else None
    output = capture_and_replay(device, lambda: ttnn.matmul(a, b, program_config=program_config))
    assert device.num_program_cache_entries() == entries
    assert_with_pcc(reference, output, 0.99)
    if filler is not None:
        filler.deallocate()


def test_matmul_auto_config_shrinks_outside_trace(device, isolate_program_cache):
    """The fixed-budget blocking does not fit in the free L1, outside a trace capture: the blocking shrinks to the
    free L1 and the matmul runs, as before #48275."""
    reference, a, b = make_inputs(device, BIG)

    assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b)).to(torch.float32), 0.999)
    entries = device.num_program_cache_entries()

    filler = occupy_l1(device, SHRUNK_FREE_L1_BYTES)
    assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b)).to(torch.float32), 0.999)
    assert (
        device.num_program_cache_entries() == entries + 1
    ), "expected a second program: the fixed-budget blocking cannot fit in the L1 left free"
    filler.deallocate()

    # with L1 free again the fixed-budget blocking is back
    assert_with_pcc(reference, ttnn.to_torch(ttnn.matmul(a, b)).to(torch.float32), 0.999)
    assert device.num_program_cache_entries() == entries + 1


def test_matmul_auto_config_that_must_shrink_in_no_dispatch_capture(device, isolate_program_cache):
    """A NO_DISPATCH graph capture enqueues nothing, so the trace check on the shrink path must not look up the
    selected command queue: the default device has a single queue, and the capture runs under queue 1."""
    _, a, b = make_inputs(device, BIG)
    filler = occupy_l1(device, SHRUNK_FREE_L1_BYTES)

    with ttnn.command_queue(1):
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NO_DISPATCH)
        try:
            ttnn.matmul(a, b)
        finally:
            captured_graph = ttnn.graph.end_graph_capture()

    assert len(captured_graph) > 0
    filler.deallocate()
