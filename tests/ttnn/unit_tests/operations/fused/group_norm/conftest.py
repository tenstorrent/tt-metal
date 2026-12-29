# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import re
from pathlib import Path

import pytest
import ttnn

from tt_py_test_utils_common.utility_functions import is_slow_dispatch

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import (
    EPS,
    group_norm_plan,
    placement_of,
    shard_memory_config,
)
from tests.ttnn.unit_tests.operations.fused.group_norm.slow_cells import NIGHTLY_ONLY, PER_PR_ONLY

_HERE = Path(__file__).parent


def _is_nightly_only(item):
    """True for a cell slow_cells.py lists as nightly-only. Never for a merge_gate test."""
    if "merge_gate" in item.keywords or not hasattr(item, "callspec"):
        return False
    key, param_id = (item.path.stem, item.originalname), item.callspec.id
    if key in PER_PR_ONLY:
        return param_id not in PER_PR_ONLY[key]
    return any(re.search(rx, param_id) for rx in NIGHTLY_ONLY.get(key, ()))


# tryfirst: tests/ttnn/conftest.py skips whatever is marked slow without --runslow, and must see this mark.
@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Marks the nightly-only cells slow. They stay in the collection (a skipped test still counts for pytest-split, so
    no other test changes fused group) and run in the nightly job with --runslow -m slow."""
    for item in items:
        if item.path.parent == _HERE and _is_nightly_only(item):
            item.add_marker(pytest.mark.slow)


@pytest.fixture(autouse=True)
def new_group_norm(monkeypatch):
    """Runs ttnn.group_norm on the new op, which TTNN_GROUP_NORM_IMPL selects until it becomes the default."""
    monkeypatch.setenv("TTNN_GROUP_NORM_IMPL", "new")


def plan_regime(plan):
    """Regime names for a planner result: residency (full / partial / stream) plus "multi" when a core runs several
    statistic units back to back (cpi = 1 and U > P)."""
    k, b = plan["K_alloc"], plan["B_max"]
    regime = {"full" if k >= b else ("stream" if k == 0 else "partial")}
    if plan["cpi"] == 1 and plan["U"] > plan["P"]:
        regime.add("multi")
    return regime


@pytest.fixture
def assert_regime():
    """Checks that the default planner puts these tensors in the regime a test is meant to cover. The regime shapes
    are sized for a 110-core Blackhole grid; on another grid the check fails instead of the test silently covering a
    different path. Slow dispatch (the simulators) frees the dispatch cores for compute, so the shapes land in other
    regimes there and the test is skipped."""

    def check(want, tt_input, num_groups, *, weight=None, bias=None, epsilon=EPS, inplace=False):
        if is_slow_dispatch():
            pytest.skip("regime shapes are sized for the fast-dispatch grid")
        plan = group_norm_plan(tt_input, num_groups, weight=weight, bias=bias, epsilon=epsilon, inplace=inplace)
        got = plan_regime(plan)
        assert got == set(want), f"planner regime {sorted(got)} != {sorted(want)}: {plan}"

    return check


@pytest.fixture
def assert_inputs_regime(device, assert_regime):
    """assert_regime for an `inputs` tuple as run_group_norm takes it. Allocates uninitialized tensors (no host
    transfer) just for the plan, then frees them."""

    def check(want, inputs, *, dtype, layout, affine_dtype, affine_layout, inplace=False):
        shape, num_groups = inputs[0], inputs[1]
        if placement_of(inputs) is not None:
            mem = shard_memory_config(inputs, layout=layout, dtype=dtype, device=device)
        elif len(inputs) > 2 and inputs[2] == "L1":
            mem = ttnn.L1_MEMORY_CONFIG
        else:
            mem = ttnn.DRAM_MEMORY_CONFIG
        x = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, mem)
        g = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 1, shape[-1]]), affine_dtype, affine_layout, device, ttnn.DRAM_MEMORY_CONFIG
        )
        try:
            assert_regime(want, x, num_groups, weight=g, bias=g, inplace=inplace)
        finally:
            x.deallocate()
            g.deallocate()

    return check
