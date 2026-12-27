# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""routed_experts_combine host math (C++, bound in ttnn.experimental.moe_block), no device: the credit policy and what
combine_auto picks.

    pytest tests/ttnn/unit_tests/operations/experimental/moe_block/routed_experts_combine/test_routed_experts_combine_host.py
"""

import collections
import itertools

import ttnn

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

# (N, S, W): the matrix models' exchange shapes (GLM-5.3, K3 latent, DSv4.1 H) on LoudBox / Galaxy meshes + edges
SHAPES = [
    (8, 640, 4096),
    (32, 160, 4096),
    (32, 160, 3584),
    (8, 2560, 3584),
    (32, 640, 3584),
    (4, 1280, 2048),
    (16, 320, 5120),
    (2, 64, 1024),
]
ARENAS = [64 << 10, 400 << 10, 900 << 10, 1200 << 10, 1400 << 10]


def test_credit_policy():
    """How often a source chip gets its landing-slot credits back (in consumed rows), by chip count N: > 16 chips (a
    Galaxy) every 8 rows (idle snapshots also batched: 8 rows or 8100 cycles old); 16 chips (a 4x4 sub-torus) with
    landing rings - each source its own receive slots - every 4; a shared landing (one receive pool for all sources)
    at <= 16 chips every row; fewer chips with rings at most half a source's slots (D); a config's credit_batch wins."""
    assert moe_block_utils.combine_credit_policy() == (8, 8, 8100)
    assert moe_block_utils.combine_credit_policy(N=32, landing_slots_per_source=2) == (8, 8, 8100)
    assert moe_block_utils.combine_credit_policy(N=32, landing_slots_per_source=2, shared_landing=True) == (8, 8, 8100)
    # (a Galaxy 4x4 sub-torus: 15 sources)
    assert moe_block_utils.combine_credit_policy(N=16, landing_slots_per_source=2) == (4, 4, 8100)
    assert moe_block_utils.combine_credit_policy(N=16, landing_slots_per_source=2, shared_landing=True) == (1, 1, 8100)
    assert moe_block_utils.combine_credit_policy(N=8, landing_slots_per_source=8) == (4, 4, 8100)
    assert moe_block_utils.combine_credit_policy(N=8, landing_slots_per_source=2) == (1, 1, 8100)
    assert moe_block_utils.combine_credit_policy(N=8, landing_slots_per_source=24) == (8, 8, 8100)
    assert moe_block_utils.combine_credit_policy(N=8, landing_slots_per_source=8, shared_landing=True) == (1, 1, 8100)
    assert moe_block_utils.combine_credit_policy(N=32, landing_slots_per_source=2, batch=1) == (1, 1, 8100)


def test_auto_invariants():
    """Self-contained (no reference): what combine_auto picks fits the arena and holds a slot per source chip."""
    for (N, S, W), arena in itertools.product(SHAPES, ARENAS):
        for free_cores, ports in ((19, 8), (30, 8), (40, 8)):
            got = moe_block_utils.combine_auto(N, S, W, free_cores, ports, arena_bytes=arena)
            if not got["fits"]:
                assert got["why"]
                continue
            lay = got["layout"]
            assert (
                lay["fits"]
                and lay["landing_slots_per_accumulator"] >= N - 1
                and lay["landing_slots_per_accumulator"] < 4096
            )
            assert max(lay["accumulator_core_bytes"], lay["port_core_bytes"]) <= arena
            assert 1 <= got["accumulator_count"] <= 32  # (kAccMax)
            # (the y writers' hand-off destinations: ports, then accumulators)
            assert got["accumulator_count"] + ports <= 32
    counts = collections.Counter(len(moe_block_utils.combine_state_layout(N, A)) for N in (8, 32) for A in (1, 16))
    assert counts == {10: 4}


def test_auto_shared_landing():
    """The shared landing pool, accumulators apart from or on the ports: in the accumulators' L1 under 255 slots an
    accumulator, on the flat expert cores (SharedFlatCores) up to 1024; the grant rings' state no larger than rings' by more
    than the grant words and snapshots."""
    for (N, S, W), arena in itertools.product(SHAPES, ARENAS):
        for free_cores, ports in ((19, 8), (30, 8)):
            for landing, pool, cap in (
                (moe_block_utils.CombineLanding.Shared, 0, 254),
                (moe_block_utils.CombineLanding.SharedFlatCores, 20000, 1024),
            ):
                got = moe_block_utils.combine_auto(
                    N, S, W, free_cores, ports, arena_bytes=arena, landing=landing, pool_slots=pool, depth=64
                )
                if not got["fits"]:
                    assert got["why"]
                    continue
                lay = got["layout"]
                assert got["shared_landing"]
                assert lay["fits"] and N - 1 <= lay["landing_slots_per_accumulator"] <= cap
                assert max(lay["accumulator_core_bytes"], lay["port_core_bytes"]) <= arena


def test_narrow_rows_sums():
    """Narrow rows (W = 1024 / r) share 4 KB sums tiles, r tokens each, so 256-wide rows fit where 1024-wide rows do not."""
    N, S = 8, 2000
    for W, r in ((1024, 1), (512, 2), (256, 4)):
        got = moe_block_utils.combine_auto(N, S, W, 30, 8, arena_bytes=1400 << 10, a_max=8)
        assert got["fits"], got.get("why")
        tokens = -(-S // got["accumulator_count"])
        assert got["layout"]["accumulator_fp32_bytes"] == -(-tokens // r) * 4096, (W, got["layout"])
    narrow = moe_block_utils.combine_auto(N, 22000, 256, 30, 8, arena_bytes=1400 << 10)
    wide = moe_block_utils.combine_auto(N, 22000, 1024, 30, 8, arena_bytes=1400 << 10)
    assert narrow["fits"] and not wide["fits"], (narrow.get("why"), wide.get("why"))


def test_zero_width_rejected(expect_error):
    with expect_error(RuntimeError, "row width must be positive"):
        moe_block_utils.combine_auto(8, 2000, 0, 30, 8, arena_bytes=1400 << 10)
