# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The per-NEO regime of matmul (`per_neo`: each NEO reads its own strips of a and b), with the thread plan, the unit
and the other choices of its plan pinned.

A call through the public entry point runs the one plan the op picks for it. These tests pin the other paths through
the planning knobs of `create_program_artifacts`:
  - one thread of each kind a cluster (plan (1, 1, 1), fewer units than C) and the full thread plan (4, 4, 2);
  - padded last rounds; several rounds per cluster (`max_clusters`);
  - units larger than one tile (`sub_block`), which exercise the ring-stride-scaled matmul indices at C = 4;
  - several K-chunks per unit; other thread plans (readers / writers serving several NEOs);
  - that every NEO of the plan ran (`tag_threads`), and the op in one device session with other programs.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    allocate_result,
    check,
    put,
    random_operands,
    read,
    read_untilized,
    reference,
    run_program,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import (
    THREAD_PLAN,
    blocking,
    plan_ladder,
    unit_owners,
)

# (M, K, N, knobs, expected (plan, sub_block, k_block_tiles, num_units)) on Quasar's 32 clusters.
# The op picks the thread plan and the unit shape together, by data-movement cost (`choose_blocking`): cases that
# exist to exercise a C > 1 path pin `threads`, and the planner picks the unit for that plan. Where the op's own pick
# is the shared regime (shared strips, test_matmul_shared.py), the case pins `shared=False`: the per-NEO regime's own
# pick.
CASES = {
    # one unit, one thread of each kind
    "per_neo_plan111_32x64x32": (32, 64, 32, {}, ((1, 1, 1), (1, 1), 1, 1)),
    "per_neo_plan111_wide_k": (32, 4096, 32, {"shared": False}, ((1, 1, 1), (1, 1), 64, 1)),
    # the full thread plan: 6 units -> 2 rounds on 2 clusters, the last round padded by 2 NEOs
    "per_neo_plan442_padded_64x128x96": (64, 128, 96, {"threads": THREAD_PLAN}, (THREAD_PLAN, (1, 1), 2, 6)),
    # ... which the planner itself deals to 6 clusters at (1, 1, 1): no padding, more harts
    "derived_64x128x96": (64, 128, 96, {}, ((1, 1, 1), (1, 1), 2, 6)),
    # several rounds per cluster: 128 units on 4 clusters = 8 rounds each
    "multi_round_max4": (
        2048,
        64,
        64,
        {"max_clusters": 4, "sub_block": (1, 1), "shared": False},
        (THREAD_PLAN, (1, 1), 1, 128),
    ),
    # on 4 clusters the planner engages four NEOs and a 4 x 2 unit (16 units = one round per cluster)
    "auto_sub_block_max4": (2048, 64, 64, {"max_clusters": 4}, (THREAD_PLAN, (4, 2), 1, 16)),
    # units larger than a tile at C = 4: stride-scaled indices at local index > 0, several K-chunks
    "sub_block_2x4": (128, 512, 256, {"sub_block": (2, 4), "threads": THREAD_PLAN}, (THREAD_PLAN, (2, 4), 8, 4)),
    "sub_block_4x2": (128, 512, 256, {"sub_block": (4, 2), "threads": THREAD_PLAN}, (THREAD_PLAN, (4, 2), 8, 4)),
    # the op's own picks on two shapes of many units: coarse units, one thread of each kind, many clusters
    "derived_128x512x256": (128, 512, 256, {"shared": False}, ((1, 1, 1), (1, 2), 8, 16)),
    "derived_2048x64x64": (2048, 64, 64, {}, ((1, 1, 1), (4, 2), 1, 16)),
    "plan_2_2_2_2048x64x64": (2048, 64, 64, {"threads": (2, 2, 2)}, ((2, 2, 2), (4, 2), 1, 16)),
    # long K: 128 tiles of K summed in a 16-bit DEST, 2 chunks of 64, one unit per cluster on 4 clusters
    "long_k": (64, 4096, 64, {"shared": False}, ((1, 1, 1), (1, 1), 64, 4)),
    # C = 1 against C = 4 on one shape
    "c1_64x64x64": (64, 64, 64, {"threads": (1, 1, 1)}, ((1, 1, 1), (1, 1), 1, 4)),
    "c4_64x64x64": (64, 64, 64, {"threads": THREAD_PLAN}, (THREAD_PLAN, (1, 1), 1, 4)),
    # readers and writers serving several NEOs each (group > 1 in both rotations), with a 2 x 2 unit
    "plan_1_4_1_sub_2x2": (128, 256, 128, {"threads": (1, 4, 1), "sub_block": (2, 2)}, ((1, 4, 1), (2, 2), 4, 4)),
    "plan_2_4_2_multi_round": (
        256,
        128,
        128,
        {"threads": (2, 4, 2), "max_clusters": 2, "sub_block": (1, 1)},
        ((2, 4, 2), (1, 1), 2, 32),
    ),
    # a product large enough that DRAM traffic binds: the coarsest unit DEST holds
    "auto_sub_block_512": (512, 128, 512, {"shared": False}, ((1, 1, 1), (2, 4), 2, 32)),
}


@pytest.mark.parametrize("name", list(CASES))
def test_regime(device, name):
    M, K, N, knobs, (plan, sub_block, kb, units) = CASES[name]
    ta, tb, a, b = random_operands(device, (1, 1, M, K), (1, 1, K, N))
    k = blocking(a, b, allocate_result(a, b), False, **knobs)
    assert (k["threads"], (k["sub_block_m"], k["sub_block_n"]), k["k_block_tiles"], k["num_units"]) == (
        plan,
        sub_block,
        kb,
        units,
    )
    check(read(run_program(a, b, allocate_result(a, b), **knobs)), reference(ta, tb), 0.998)


@pytest.mark.parametrize("plan", [p for p in plan_ladder() if p[1] > 1], ids=str)
def test_each_neo_computes_its_own_units(device, plan):
    """With tag_threads, odd NEOs issue every product twice: each unit must come out as 1x or 2x the product
    according to the NEO the host dealt it to. A correct result alone would not show that the C NEOs ran.
    Every plan with C > 1 the planner can return (`plan_ladder`), pinned on 128 units of one tile."""
    M, K, N = 2048, 64, 64
    knobs = {"threads": plan, "sub_block": (1, 1)}
    ta, tb, a, b = random_operands(device, (1, 1, M, K), (1, 1, K, N))
    k, owner = unit_owners(a, b, allocate_result(a, b), False, **knobs)
    assert k["threads"] == plan and len(owner) == k["num_units"] == 128
    assert set(owner.values()) == set(range(plan[1]))
    got = read(run_program(a, b, allocate_result(a, b), tag_threads=True, **knobs))
    ref = reference(ta, tb)
    sm, sn, Mb = k["sub_block_m"], k["sub_block_n"], k["Mt"] // k["sub_block_m"]
    doubled = 0
    for unit, neo in owner.items():
        mb, nb = unit % Mb, unit // Mb
        at = (0, 0, slice(mb * sm * 32, (mb + 1) * sm * 32), slice(nb * sn * 32, (nb + 1) * sn * 32))
        factor = 2.0 if neo & 1 else 1.0
        doubled += neo & 1
        assert_with_pcc(factor * ref[at], got[at], 0.998)
        assert torch.allclose(got[at], factor * ref[at], rtol=0.05, atol=0.5 * factor), (unit, neo)
    assert doubled == 64  # half of the 128 units go to odd NEOs at C = 2 and at C = 4


def test_one_device_session(device):
    """The op after other programs (tt-metal's tilize, a first matmul) and before a program of tt-metal's own
    (to_layout to row-major, an untilize with untagged transfers), in one device session: the kernels hand
    their NoC tag back. (ttnn.add is a Metal 1 op and does not run on Quasar; to_layout does.)"""
    torch.manual_seed(0)
    ta = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    tb = torch.randn(1, 1, 128, 96, dtype=torch.bfloat16)
    a = ttnn.to_layout(put(ta, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)  # tt-metal's tilize first
    b = ttnn.to_layout(put(tb, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    first = matmul(a, b)
    check(read(first), reference(ta, tb), 0.998)
    second = matmul(a, b)
    check(read_untilized(second), reference(ta, tb), 0.998)
    # the plan (1, 1, 1) path, then tt-metal again
    tc, td, c, d = random_operands(device, (1, 1, 32, 64), (1, 1, 64, 32), seed=1)
    out = matmul(c, d)
    check(read_untilized(out), reference(tc, td), 0.998)
