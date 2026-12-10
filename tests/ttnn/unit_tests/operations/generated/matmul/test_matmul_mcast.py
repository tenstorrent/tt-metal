# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The multicast regime of matmul (`mcast`): each cluster owns one block of the output, walked in the shared regime's
rounds, and the blocks are dealt over a cluster layout (GM, GN, share_a, share_b): cluster i of the first GM * GN
row-wise owns block (i % GM, i // GM). One strip reader per operand (matmul_reader_mcast.cpp, one thread each) fills
its ring with explicit sync; a shared strip's chunk c is injected by member c % group of its group (rotating senders,
`ttnn.Mcast`) and multicast to the others, a private one is read by every cluster itself.

Pinned through the planning knobs of `create_program_artifacts` (`mcast`, `threads`, `shared`, `sub_block`,
`k_block_tiles`, `max_clusters`):
  - the 2-D layout (a down grid columns, b along grid rows), whole grid and fewer rows;
  - a shared by every cluster (GM = 1) and b shared by every cluster (GN = 1), each with the other strip private;
  - both strips private (per-operand readers, no channel);
  - several rounds per cluster and more chunks than a group has members (the injector rotation wraps);
  - C = 1, 2, 4 NEOs under a round (the ALL rings with one producer);
  - an L1 a and a sharded b (the accessor path), a narrowed grid;
  - that every NEO computed its own unit (`tag_threads`), and one device session with tt-metal's own programs.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    allocate_result,
    check,
    put,
    random_operands,
    read,
    read_untilized,
    reference,
    run_program,
    sharded_memory_config,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul.matmul_program_artifacts import (
    blocking,
    strip_groups,
    unit_origin,
    unit_owners,
)

# id -> (a's shape, b's shape, knobs, expected (layout, plan, sub_block, round, k_block_tiles, rounds per cluster))
CASES = {
    # the 2-D layout on the whole 8 x 4 grid: a's strips down each column (4), b's along each row (8); one NEO
    "grid8x4_plan211_256x256x256": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        {"mcast": (8, 4), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 2)},
        ((8, 4, True, True), (2, 1, 1), (1, 2), (1, 1), 4, 1),
    ),
    # four NEOs under a 2 x 2 round, at the K-chunk the planner derives
    "grid8x4_plan242_512x1024x512": (
        (1, 1, 512, 1024),
        (1, 1, 1024, 512),
        {"mcast": (8, 4), "threads": (2, 4, 2), "shared": (2, 2), "sub_block": (1, 2)},
        ((8, 4, True, True), (2, 4, 2), (1, 2), (2, 2), 16, 1),
    ),
    # two NEOs, 1 x 2 round; 16 one-tile chunks: each 4-member group's injectors rotate four times
    "grid8x4_plan222_kb1_256x512x256": (
        (1, 1, 256, 512),
        (1, 1, 512, 256),
        {"mcast": (8, 4), "threads": (2, 2, 2), "shared": (1, 2), "sub_block": (1, 1), "k_block_tiles": 1},
        ((8, 4, True, True), (2, 2, 2), (1, 1), (1, 2), 1, 1),
    ),
    # two grid rows (16 clusters) and four rounds per cluster: the chunk counter runs across rounds
    "grid8x2_rounds_256x128x512": (
        (1, 1, 256, 128),
        (1, 1, 128, 512),
        {"mcast": (8, 2), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 2)},
        ((8, 2, True, True), (2, 1, 1), (1, 2), (1, 1), 2, 4),
    ),
    # a shared by every cluster (one 8 x 4 group), b private
    "a_shared_1x32_32x256x2048": (
        (1, 1, 32, 256),
        (1, 1, 256, 2048),
        {"mcast": (1, 32), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 2)},
        ((1, 32, True, False), (2, 1, 1), (1, 2), (1, 1), 4, 1),
    ),
    # b shared by the 16 clusters of two grid rows, a private
    "b_shared_16x1_1024x256x64": (
        (1, 1, 1024, 256),
        (1, 1, 256, 64),
        {"mcast": (16, 1), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (2, 2)},
        ((16, 1, False, True), (2, 1, 1), (2, 2), (1, 1), 4, 1),
    ),
    # both strips private: per-operand readers without a channel
    "private_1x32_32x32x4096": (
        (1, 1, 32, 32),
        (1, 1, 32, 4096),
        {"mcast": (1, 32, False, False), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 4)},
        ((1, 32, False, False), (2, 1, 1), (1, 4), (1, 1), 1, 1),
    ),
    # a narrowed grid (4 clusters, one row): b shared along it, a private
    "narrowed_4x1_256x128x64": (
        (1, 1, 256, 128),
        (1, 1, 128, 64),
        {"mcast": (4, 1), "threads": (2, 4, 2), "shared": (2, 2), "sub_block": (1, 1), "max_clusters": 4},
        ((4, 1, False, True), (2, 4, 2), (1, 1), (2, 2), 2, 1),
    ),
    # one b for a batch of a (broadcast_b folds into M: a single image)
    "broadcast_b_2x4x64x128": (
        (2, 4, 64, 128),
        (1, 1, 128, 256),
        {"mcast": (8, 2), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (2, 4)},
        ((8, 2, True, True), (2, 1, 1), (2, 4), (1, 1), 2, 1),
    ),
    # the op's own picks (no knobs)
    "derived_512x128x512": (
        (1, 1, 512, 128),
        (1, 1, 128, 512),
        {},
        ((8, 4, True, True), (2, 1, 1), (2, 4), (1, 1), 2, 1),
    ),
    "derived_256x256x256": (
        (1, 1, 256, 256),
        (1, 1, 256, 256),
        {},
        ((8, 4, True, True), (2, 1, 1), (1, 2), (1, 1), 4, 1),
    ),
}


@pytest.mark.parametrize("name", list(CASES))
def test_mcast(device, name):
    shape_a, shape_b, knobs, expected = CASES[name]
    ta, tb, a, b = random_operands(device, shape_a, shape_b)
    k = blocking(a, b, allocate_result(a, b), False, **knobs)
    assert (
        k["mcast"],
        k["threads"],
        (k["sub_block_m"], k["sub_block_n"]),
        (k["round_m"], k["round_n"]),
        k["k_block_tiles"],
        k["block_m_groups"] * k["block_n_groups"],
    ) == expected
    check(read(run_program(a, b, allocate_result(a, b), **knobs)), reference(ta, tb), 0.998)


def test_strip_groups():
    """Which channel each layout gets: a down the grid's columns and b along its rows in 2-D; one group of every
    cluster for the strip a 1-D layout shares; none for a private strip."""
    col, row = ttnn.McastCoreOrder.ColumnMajor, ttnn.McastCoreOrder.RowMajor
    assert strip_groups((8, 4, True, True)) == {"reader_a": (col, 4), "reader_b": (row, 8)}
    assert strip_groups((1, 32, True, False)) == {"reader_a": (row, 32), "reader_b": None}
    assert strip_groups((16, 1, False, True)) == {"reader_a": None, "reader_b": (row, 16)}
    assert strip_groups((8, 4, False, False)) == {"reader_a": None, "reader_b": None}


@pytest.mark.parametrize(
    "where_a, where_b",
    [("L1", "width"), ("height", "DRAM")],
    ids=["a_l1_b_width_sharded", "a_height_sharded"],
)
def test_mcast_placements(device, where_a, where_b):
    """The strip readers read through each operand's accessor: an L1 or sharded operand takes the same multicast
    path."""
    M, K, N = 256, 256, 256
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, M, K, dtype=torch.bfloat16), torch.randn(1, 1, K, N, dtype=torch.bfloat16)

    def place(t, where, shard):
        if where == "DRAM":
            return put(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if where == "L1":
            return put(t, device, memory_config=ttnn.L1_MEMORY_CONFIG)
        strategy = ttnn.ShardStrategy.WIDTH if where == "width" else ttnn.ShardStrategy.HEIGHT
        return put(t, device, memory_config=sharded_memory_config(strategy, shard, cores=(8, 1)))

    a = place(ta, where_a, (32, K))
    b = place(tb, where_b, (K, 32))
    knobs = {"mcast": (8, 4), "threads": (2, 1, 1), "shared": (1, 1), "sub_block": (1, 2)}
    got = read(run_program(a, b, allocate_result(a, b), **knobs))
    assert_with_pcc(reference(ta, tb), got, 0.998)


@pytest.mark.parametrize("plan, rect", [((2, 4, 2), (2, 2)), ((2, 2, 2), (2, 1))], ids=["plan242", "plan222"])
def test_each_neo_computes_its_own_unit_under_mcast(device, plan, rect):
    """With tag_threads, odd NEOs issue every product twice: each unit must come out as 1x or 2x the product
    according to the NEO the host dealt it to (unit_owners / unit_origin under the multicast regime's block map)."""
    M, K, N = 512, 128, 256
    knobs = {"mcast": (8, 4), "threads": plan, "shared": rect, "sub_block": (1, 1)}
    ta, tb, a, b = random_operands(device, (1, 1, M, K), (1, 1, K, N))
    k, owner = unit_owners(a, b, allocate_result(a, b), False, **knobs)
    assert k["mcast"] == (8, 4, True, True) and set(owner.values()) == set(range(plan[1]))
    assert len(owner) == k["num_units"]
    got = read(run_program(a, b, allocate_result(a, b), tag_threads=True, **knobs))
    ref = reference(ta, tb)
    for unit, neo in owner.items():
        _, m0, n0 = unit_origin(k, unit)
        at = (0, 0, slice(m0 * 32, (m0 + k["sub_block_m"]) * 32), slice(n0 * 32, (n0 + k["sub_block_n"]) * 32))
        factor = 2.0 if neo & 1 else 1.0
        assert torch.allclose(got[at], factor * ref[at], rtol=0.05, atol=0.5 * factor), (unit, neo)


def test_mcast_in_one_device_session(device):
    """The op in its multicast regime (the op's own pick here) after tt-metal's tilize and before its untilize
    (to_layout), in one session: the strip readers' multicasts and semaphore writes leave the NoC tag at the user
    id."""
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, 512, 128, dtype=torch.bfloat16), torch.randn(1, 1, 128, 512, dtype=torch.bfloat16)
    a = ttnn.to_layout(put(ta, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    b = ttnn.to_layout(put(tb, device, layout=ttnn.ROW_MAJOR_LAYOUT), ttnn.TILE_LAYOUT)
    assert blocking(a, b, allocate_result(a, b), False)["mcast"]  # the op's own pick on this shape is this regime
    ref = reference(ta, tb)
    first = read(matmul(a, b, compute_kernel_config=HIFI4))
    assert_with_pcc(ref, first, 0.998)
    second = matmul(a, b, compute_kernel_config=HIFI4)
    assert_with_pcc(ref, read_untilized(second), 0.998)
