# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/fused/router_tail.py without a device: the top-k lanes copy against this tree's LLK, the lane plan,
the placement and the support check. The device checks are in test_galaxy_moe.py (test_fused_router_tail_*)."""

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.qwen38_flash_next.tt import run_config as rc
from models.demos.qwen38_flash_next.tt.fused import router_tail as rt
from models.demos.qwen38_flash_next.tt.fused import topk_lanes_gen as gen


def test_the_lanes_copy_is_this_trees_llk_with_the_pass_guard():
    """kernels/router_tail/topk_lanes.h holds _bitonic_topk_phases_steps of this tree's LLK, renamed, with pass_mask
    and the guard; a changed LLK fails here (regenerate with tt/fused/topk_lanes_gen.py)."""
    header = gen.HEADER.read_text()
    expected = gen.lanes_copy(gen.LLK.read_text())
    assert gen.normalized(gen.generated_block(header)) == gen.normalized(expected)
    assert "if(pass_mask&(1u<<(face*2+col)))" in gen.normalized(expected)


def test_the_guard_leaves_the_dst_advance_unguarded():
    copy = gen.normalized(gen.lanes_copy(gen.LLK.read_text()))
    guard = copy.index("if(pass_mask&(1u<<(face*2+col)))")
    advance = copy.index("dst_addr_offset+=2;")
    # the guarded block closes right before the advance
    assert guard < advance and copy[advance - 1] == "}"


def test_the_kernels_exist_and_take_no_upstream_only_headers():
    for source in rt.KERNELS.values():
        text = (gen.REPO_ROOT / source).read_text()
        assert '#include "api/compute/topk.h"' not in text
    compute = (gen.REPO_ROOT / rt.KERNELS["compute"]).read_text()
    assert "sub_bcast_cols_init_short(" in compute and "mul_bcast_cols_init_short(" in compute


@pytest.mark.parametrize(
    "rows, cores",
    [(1, 1), (2, 2), (4, 2), (16, 2), (17, 3), (18, 4), (32, 4)],
)
def test_one_core_per_pass_that_holds_a_live_token(rows, cores):
    plan = rt.lanes_plan(rows)
    assert len(plan) == cores
    owned = 0
    for pass_mask, token_mask in plan:
        assert bin(pass_mask).count("1") == 1
        assert owned & token_mask == 0
        owned |= token_mask
    assert owned == (1 << rows) - 1  # every live token on exactly one core, no dead token


def test_the_pass_token_sets_partition_the_tile():
    tokens = [t for s in rt.PASS_TOKENS for t in s]
    assert sorted(tokens) == list(range(32))


def test_the_lane_run_avoids_the_reserved_cores():
    reserved = {(x, 0) for x in range(5)} | {(11, 9), (10, 9), (9, 9), (8, 9)}
    x0, y = rt.free_run(12, 10, reserved, 4)
    assert not any((x, y) in reserved for x in range(x0, x0 + 4))
    assert (x0, y) == (8, 8)  # rightmost run first, then the lowest row that is free


def test_the_lanes_take_only_the_live_passes():
    # 4 tokens per row (slot decode) live in two sort passes, so two cores are placed, even where four do not fit.
    assert len(rt.lanes_plan(4)) == 2
    prepared = rt.Prepared(index_template=None, grid=(4, 1), reserved=frozenset({(1, 0)}))
    assert [(c.x, c.y) for c in prepared.lane_cores(2)] == [(2, 0), (3, 0)]


def test_no_run_fits_raises(expect_error):
    with expect_error(RuntimeError, "no 4 free cores"):
        rt.free_run(4, 1, {(1, 0)}, 4)


def _logits(rows=4, width=512, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    return SimpleNamespace(shape=(1, 1, rows, width), dtype=dtype, layout=layout)


@pytest.mark.parametrize(
    "logits, n_experts, top_k, norm, ok",
    [
        (_logits(), 512, 10, True, True),
        (_logits(rows=1), 512, 10, True, True),
        (_logits(rows=32, dtype=ttnn.bfloat16), 512, 10, True, True),
        (_logits(rows=33), 512, 10, True, False),  # prefill: more than one tile row
        (_logits(width=64), 64, 10, True, False),  # the test configs with 64 experts
        (_logits(), 512, 10, False, False),  # softmax over all experts without renormalization
        (_logits(), 512, 17, True, False),
        (_logits(layout=ttnn.ROW_MAJOR_LAYOUT), 512, 10, True, False),
    ],
)
def test_the_fused_tail_takes_only_the_decode_shape(logits, n_experts, top_k, norm, ok):
    assert rt.supports(logits, n_experts=n_experts, top_k=top_k, norm_topk_prob=norm) is ok


def test_the_switch_is_on_by_default_and_reaches_the_moe_args():
    assert rc.FUSED_ROUTER_TAIL_ENV in rc.SWITCH_ENVS
    assert rc.RunConfig.from_env({}).fused_router_tail is True
    assert rc.RunConfig.from_env({rc.FUSED_ROUTER_TAIL_ENV: "0"}).fused_router_tail is False
    config = rc.RunConfig.from_env({rc.FUSED_ROUTER_TAIL_ENV: "1"})
    args = SimpleNamespace()
    config.apply_to_args(args)
    assert args.moe_fused_router_tail is True
