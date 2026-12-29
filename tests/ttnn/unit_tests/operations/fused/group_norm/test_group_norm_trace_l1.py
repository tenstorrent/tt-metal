# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
group_norm under trace capture when the free L1 differs from the warm-up's.

The planner sizes the circular buffers from the free L1 of the call, so a capture that sees another L1 occupancy than
the warm-up could land on a plan the program cache has not compiled. A capture must hit the warmed program:

  * test_l1_freed_after_warmup: the capture sees more free L1 than the warm-up. Natively that is a deeper plan; the
    capture must use the warmed one.
  * test_second_tensor_after_warmup: a second L1 tensor appears after the warm-up and the plan still fits.
  * test_program_cache_cleared_after_warmup: the warmed program is gone from the program cache, so the capture refuses.
  * test_l1_shrunk_below_need: the capture sees less free L1 than the warmed plan occupies. That cannot be traced
    safely, so the op refuses with the free-L1 error instead of compiling inside the capture.

Every test drives the free L1 with an L1 interleaved ballast tensor and reads the plan the op would run
(group_norm_plan) to find the ballast sizes where it changes, so no byte threshold is hard-coded. A hit is
checked as an unchanged program-cache entry count (a compile inside the capture adds one) and by comparing the replayed
output to torch.
"""

import pytest
import torch
import ttnn

from tt_py_test_utils_common.utility_functions import skip_for_slow_dispatch

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    TOLERANCES,
    block_shard_memory_config,
    check_output,
    create_ttnn_input_tensor,
    group_norm_plan,
    torch_group_norm,
)

pytestmark = [
    pytest.mark.use_module_device({"trace_region_size": 16 * 1024 * 1024}),
    skip_for_slow_dispatch("trace capture needs fast dispatch"),
]

DRAM_OUT, L1_OUT = "dram_out", "l1_out"

# (shape, num_groups, output): the first is a partial-residency plan, whose resident depth follows the free L1 one
# chunk at a time.
INTERLEAVED_CASES = [
    pytest.param((1, 1, 131072, 512), 32, DRAM_OUT, id="partial_dram_out"),
    pytest.param((1, 1, 4096, 320), 32, L1_OUT, id="l1_out"),
]
DTYPES = [pytest.param(ttnn.bfloat16, id="bf16"), pytest.param(ttnn.float32, id="fp32")]
TORCH_DTYPE = {ttnn.bfloat16: torch.bfloat16, ttnn.float32: torch.float32}

SHARDED_CASE = ((1, 1, 1024, 1280), 32, (8, 8))

# The scalars of the plan that a different free L1 can change and that the program key holds.
PLAN_FIELDS = ("K_alloc", "stream", "T", "h", "gx", "out_writer_chunks", "in_depth", "gather_rows", "sfpu_shift")
FREE_L1_ERROR = "free L1 in trace capture"


class Case:
    """The tensors of one group_norm call, and the plan the op would run under the current free L1."""

    def __init__(self, device, shape, num_groups, dtype, output=DRAM_OUT, grid=None):
        torch.manual_seed(0)
        C = shape[-1]
        layout = ttnn.ROW_MAJOR_LAYOUT if grid is not None else ttnn.TILE_LAYOUT
        self.device, self.shape, self.num_groups, self.dtype, self.layout = device, shape, num_groups, dtype, layout
        self.kwargs = {"epsilon": EPS, "inplace": False}
        if output == L1_OUT:
            self.kwargs["memory_config"] = ttnn.L1_MEMORY_CONFIG
        self.torch_input = torch.randn(shape, dtype=torch.float32).to(TORCH_DTYPE[dtype])
        self.gamma = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
        self.beta = torch.randn((1, 1, 1, C), dtype=torch.float32).to(torch.bfloat16)
        self.expected = torch_group_norm(self.torch_input, num_groups, gamma=self.gamma, beta=self.beta, eps=EPS)
        memory_config = (
            None if grid is None else block_shard_memory_config(shape, grid, layout=layout, dtype=dtype, device=device)
        )
        self.tt_gamma = create_ttnn_input_tensor(self.gamma, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.tt_beta = create_ttnn_input_tensor(self.beta, device, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.tt_input = create_ttnn_input_tensor(
            self.torch_input, device, dtype=dtype, layout=layout, memory_config=memory_config
        )

    def run(self):
        return ttnn.group_norm(self.tt_input, self.num_groups, weight=self.tt_gamma, bias=self.tt_beta, **self.kwargs)

    def plan(self):
        """The plan scalars under the current free L1, or None where the op refuses the shape there."""
        try:
            plan = group_norm_plan(
                self.tt_input,
                self.num_groups,
                weight=self.tt_gamma,
                bias=self.tt_beta,
                epsilon=EPS,
                inplace=False,
                memory_config=self.kwargs.get("memory_config"),
            )
        except NotImplementedError:
            return None
        return plan

    def check(self, tt_output):
        check_output(
            tt_output,
            self.expected,
            shape=list(self.shape),
            dtype=self.dtype,
            expected_layout=self.layout if self.layout == ttnn.ROW_MAJOR_LAYOUT else ttnn.TILE_LAYOUT,
            tolerance=TOLERANCES[self.dtype],
        )


def plan_key(plan):
    return None if plan is None else tuple(plan[f] for f in PLAN_FIELDS)


def l1_tensor(device, tiles):
    """An uninitialized L1 interleaved tensor of `tiles` bf16 tiles, or None where the allocation fails. tiles == 0
    allocates nothing."""
    if tiles == 0:
        return None
    try:
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 32, 32 * tiles]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG
        )
    except RuntimeError:
        return None


def release(tensor):
    if tensor is not None:
        ttnn.deallocate(tensor)


def plan_under(case, ballast_tiles):
    """The plan with a ballast of this many tiles allocated; "alloc_failed" when the ballast does not fit L1."""
    ballast = l1_tensor(case.device, ballast_tiles)
    if ballast_tiles > 0 and ballast is None:
        return "alloc_failed"
    try:
        return case.plan()
    finally:
        release(ballast)


def find_plan_edge(case):
    """(n_edge, n_changed): the ballast sizes, in tiles, around the first plan change as free L1 shrinks. The plan
    with n_edge tiles of ballast is the plan with none; with n_changed it is another (or refused)."""
    base = plan_under(case, 0)
    assert base is not None, "the shape has no plan on an empty L1"
    base_key = plan_key(base)
    free_l1 = base["l1_budget"]
    hi = 1
    while True:
        under = plan_under(case, hi)
        if under == "alloc_failed":
            # Doubling overshot L1 (few L1 banks make the steps coarse, e.g. Wormhole's 64): the largest ballast that
            # fits leaves the least free L1 there is, so the plan edge is at or below it, or there is none.
            lo, top = hi // 2, hi
            while top - lo > 1:
                mid = (lo + top) // 2
                probe = l1_tensor(case.device, mid)
                release(probe)
                lo, top = (lo, mid) if probe is None else (mid, top)
            hi = lo
            under = plan_under(case, hi)
            if hi == 0 or plan_key(under) == base_key:
                pytest.fail(f"no plan change before the ballast exhausts L1 (free L1 {free_l1} B, plan {base})")
        if plan_key(under) != base_key:
            assert under is None or under["l1_budget"] < free_l1, "ballast did not shrink the planner's free L1"
            break
        hi *= 2
    lo = hi // 2  # the plan at lo is the base plan (0 when hi == 1)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        under = plan_under(case, mid)
        if under != "alloc_failed" and plan_key(under) == base_key:
            lo = mid
        else:
            hi = mid
    return lo, hi


def need_of(plan):
    """The free L1 (net of an L1 output) a plan occupies on every worker core."""
    return plan["footprint"]


def capture(case):
    """Runs group_norm once inside a trace capture. Returns (tt_output, trace_id)."""
    device = case.device
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        tt_output = case.run()
    finally:
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.synchronize_device(device)
    return tt_output, trace_id


def replay_and_check(case, tt_output, trace_id):
    ttnn.execute_trace(case.device, trace_id, cq_id=0, blocking=True)
    ttnn.release_trace(case.device, trace_id)
    case.check(tt_output)
    ttnn.deallocate(tt_output)


def warm_up(case, ballast_tiles):
    """One call outside capture with `ballast_tiles` of L1 held; returns the plan it ran and the cache entry count."""
    ballast = l1_tensor(case.device, ballast_tiles)
    plan = case.plan()
    tt_output = case.run()
    ttnn.synchronize_device(case.device)
    case.check(tt_output)
    ttnn.deallocate(tt_output)
    release(ballast)
    return plan, case.device.num_program_cache_entries()


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, num_groups, output", INTERLEAVED_CASES)
def test_l1_freed_after_warmup(device, shape, num_groups, output, dtype):
    case = Case(device, shape, num_groups, dtype, output)
    device.clear_program_cache()
    _, n_changed = find_plan_edge(case)

    warm_plan, entries = warm_up(case, n_changed)
    assert warm_plan is not None, "the warm-up plan must exist"
    assert entries >= 1

    # With the ballast gone the op would plan against more free L1, which changes the plan outside a capture.
    native_plan = case.plan()
    assert plan_key(native_plan) != plan_key(warm_plan), (native_plan, warm_plan)

    tt_output, trace_id = capture(case)
    assert device.num_program_cache_entries() == entries, "the capture compiled a program"
    replay_and_check(case, tt_output, trace_id)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, num_groups, output", INTERLEAVED_CASES)
def test_second_tensor_after_warmup(device, shape, num_groups, output, dtype):
    case = Case(device, shape, num_groups, dtype, output)
    device.clear_program_cache()
    n_edge, _ = find_plan_edge(case)

    warm_plan, entries = warm_up(case, 0)
    assert warm_plan is not None

    # Half way to the first plan change: less free L1 than the warm-up, still enough for its plan.
    second = l1_tensor(device, max(1, n_edge // 2))
    try:
        tt_output, trace_id = capture(case)
        assert device.num_program_cache_entries() == entries, "the capture compiled a program"
        replay_and_check(case, tt_output, trace_id)
    finally:
        release(second)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape, num_groups, output", INTERLEAVED_CASES)
def test_l1_shrunk_below_need(device, expect_error, shape, num_groups, output, dtype):
    case = Case(device, shape, num_groups, dtype, output)
    device.clear_program_cache()
    _, n_changed = find_plan_edge(case)

    warm_plan, entries = warm_up(case, 0)
    assert warm_plan is not None

    # Past the plan change the free L1 is below what the warmed plan occupies.
    ballast_tiles = n_changed
    while True:
        under = plan_under(case, ballast_tiles)
        if under is None or (under != "alloc_failed" and under["l1_budget"] < need_of(warm_plan)):
            break
        if under == "alloc_failed":
            # Doubling overshot L1: the largest ballast that fits leaves the least free L1 there is.
            lo, hi = ballast_tiles // 2, ballast_tiles
            while hi - lo > 1:
                mid = (lo + hi) // 2
                probe = l1_tensor(device, mid)
                release(probe)
                lo, hi = (lo, mid) if probe is None else (mid, hi)
            ballast_tiles = lo
            break
        ballast_tiles *= 2
    ballast = l1_tensor(device, ballast_tiles)
    assert ballast is not None
    try:
        trace_id = ttnn.begin_trace_capture(device, cq_id=0)
        try:
            with expect_error(RuntimeError, FREE_L1_ERROR):
                case.run()
        finally:
            ttnn.end_trace_capture(device, trace_id, cq_id=0)
        ttnn.release_trace(device, trace_id)
    finally:
        release(ballast)
    assert device.num_program_cache_entries() == entries

    # The refusal is the capture's only: outside a capture the same call plans against the shrunk L1 and runs.
    ballast = l1_tensor(device, ballast_tiles)
    try:
        if case.plan() is not None:
            tt_output = case.run()
            ttnn.synchronize_device(device)
            case.check(tt_output)
            # Freed here, not left to the frame: the expect_error above leaves the frame in a reference cycle, so
            # this L1 output would outlive the test until the next garbage collection and shrink the next test's
            # free L1 (the planner's budget is the lowest live L1 address).
            ttnn.deallocate(tt_output)
    finally:
        release(ballast)


@pytest.mark.parametrize("shape, num_groups, output", INTERLEAVED_CASES)
def test_program_cache_cleared_after_warmup(device, expect_error, shape, num_groups, output):
    """A warm-up's budget outlives a cleared program cache in the planner's store; reusing it would compile inside the
    capture, so the capture refuses instead."""
    case = Case(device, shape, num_groups, ttnn.bfloat16, output)
    device.clear_program_cache()
    warm_plan, entries = warm_up(case, 0)
    assert warm_plan is not None and entries >= 1

    device.clear_program_cache()
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    try:
        with expect_error(RuntimeError, FREE_L1_ERROR) as refused:
            case.run()
    finally:
        ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.release_trace(device, trace_id)
    assert "program is in the program cache" in str(refused.value)
    assert device.num_program_cache_entries() == 0


@pytest.mark.parametrize("dtype", [pytest.param(ttnn.bfloat16, id="bf16")])
def test_sharded_input_second_tensor_after_warmup(device, dtype):
    shape, num_groups, grid = SHARDED_CASE
    case = Case(device, shape, num_groups, dtype, DRAM_OUT, grid=grid)
    device.clear_program_cache()

    _, entries = warm_up(case, 0)

    second = l1_tensor(device, 64)
    try:
        tt_output, trace_id = capture(case)
        assert device.num_program_cache_entries() == entries, "the capture compiled a program"
        replay_and_check(case, tt_output, trace_id)
    finally:
        release(second)
