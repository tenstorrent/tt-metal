# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""A stationary strip in the multicast regime of matmul (`mcast+stationary`): the multicast regime's blocks, rounds
and streamed strip, with one operand's block strip (a's (Mt / GM) x Kt tiles, or b's Kt x (Nt / GN)) read and
multicast once, as num_k_blocks chunks back to back in a ring that holds them all, and indexed by the NEOs on every
round of the block. Also the strip reader's read-ahead (the injector of chunk c + 1 issues its reads before it waits
for chunk c), which runs with and without a stationary strip.

- Llama's prefill projection (1024 x 2048 x 8192: bfloat16, DRAM interleaved, HiFi2, a 16-bit DEST) through the op
  itself, whose pick must be a stationary a;
- small calls pinned through the planning knobs of `create_program_artifacts` (`stationary` "a" / "b", the layout,
  plan, round, unit and K-chunk): several rounds along each axis, more chunks than a group has members (the read-ahead
  wraps the ring), C = 1, 2, 4, matmul_tiles and matmul_block, a shared and a private stationary strip, a layout of
  one grid row (GM = 1) and of one column group (GN = 1);
- one device session: the op's call before, a tt-metal program (`ttnn.to_layout`) after;
- the transposed layouts (cluster (x, y) owning block (y, x), a shared along a grid row, b along a grid column) pinned
  on small calls, and a stationary a strip over two rings (`stationary_split`) on Llama's prefill projection (4 x 8)
  and on 2048^3 (8 x 4) through the op itself;
- each block's last round as two rounds of half-width units (`tail_split`), taken on Llama's prefill projection (b's
  group 4) and not on 2048^3 (b's group 8), pinned on small calls (one round along M with a 4 x 1 round; two rounds
  along M with a 2 x 2 round, where the second half reads the last round's rows of a), and bit-identical to the same
  call without it.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.matmul.matmul_test_utils import (
    HIFI4,
    allocate_result,
    check,
    compute_config,
    put,
    random_operands,
    read,
    read_untilized,
    reference,
    run_program,
)
from tests.ttnn.utils_for_testing import assert_with_pcc
from ttnn.operations.generated.matmul import matmul
from ttnn.operations.generated.matmul import matmul_program_artifacts as P
from ttnn.operations.generated.matmul.matmul_program_artifacts import blocking, create_program_artifacts

HIFI2 = compute_config(math_fidelity=ttnn.MathFidelity.HiFi2)


@pytest.mark.timeout(3600)
def test_llama_prefill_projection(device):
    """Llama's prefill projection, 1024 x 2048 x 8192, through the op itself at HiFi2."""
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, 1024, 2048), torch.randn(1, 1, 2048, 8192)
    a = put(ta, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b = put(tb, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out = allocate_result(a, b)
    k = blocking(a, b, out, False)
    assert k["split"] == "mcast+stationary" and k["stationary"] == "a", k
    # The transposed 4 x 8 layout (blocks of 8 x 32 tiles), a's 8 x 64 strip (1 MiB) over two rings.
    assert k["mcast"] == (4, 8, True, True), k
    assert (k["round_m"], k["round_n"]) == (4, 1) and k["stationary_split"] == 2, k
    # b streams on a third slot and both strips' chains run two chunks in flight (a second channel each).
    assert k["in_buffer_depth"] == P.STREAM_DEPTH, k
    # b's group is 4, so the last round runs in two halves.
    assert P.tail_split_applies(k, P.block_matmul_wins(k, a, b), None, out, False), k
    spec, _, _ = create_program_artifacts(a, b, out, HIFI2)
    assert all(P.strip_chunks(spec, r) >= P.TWO_FLIGHT_MIN_CHUNKS for r in ("reader_a", "reader_b"))
    rings = {d.unique_id: d.num_entries for d in spec.dataflow_buffers}
    assert rings["in0_tiles"] == rings["in0_hi"] == 256, rings
    got = read(matmul(a, b, compute_kernel_config=HIFI2))
    assert_with_pcc(reference(ta.bfloat16(), tb.bfloat16()), got, 0.99)


# (shape a, shape b, knobs, (block_m_groups, block_n_groups))
CASES = {
    # 4 rounds along N, 2 along M, plan (2, 1, 1), 4 chunks over a group of 4 (a) and 8 (b)
    "a_8x4_c1_rounds2x4": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (8, 4),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
        },
        (2, 4),
    ),
    "b_8x4_c1_rounds2x4": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (8, 4),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "b",
        },
        (2, 4),
    ),
    # C = 4 on a 2 x 2 round, matmul_tiles and matmul_block, stationary a with 2 rounds along N
    "a_8x4_c4_tiles": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (8, 4),
            "threads": (2, 4, 2),
            "shared": (2, 2),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
            "block_matmul": False,
        },
        (1, 2),
    ),
    "a_8x4_c4_block": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (8, 4),
            "threads": (2, 4, 2),
            "shared": (2, 2),
            "sub_block": (1, 2),
            "k_block_tiles": 4,
            "stationary": "a",
            "block_matmul": True,
        },
        (1, 2),
    ),
    # stationary b with 2 rounds along M (C = 4, block), and with C = 2
    "b_8x4_c4_block": (
        (1, 1, 1024, 256),
        (1, 1, 256, 512),
        {
            "mcast": (8, 4),
            "threads": (2, 4, 2),
            "shared": (2, 2),
            "sub_block": (1, 2),
            "k_block_tiles": 4,
            "stationary": "b",
            "block_matmul": True,
        },
        (2, 1),
    ),
    "b_8x4_c2_tiles": (
        (1, 1, 1024, 256),
        (1, 1, 256, 512),
        {
            "mcast": (8, 4),
            "threads": (2, 2, 2),
            "shared": (1, 2),
            "sub_block": (2, 1),
            "k_block_tiles": 8,
            "stationary": "b",
            "block_matmul": False,
        },
        (2, 2),
    ),
    # a private stationary strip (no a channel) beside a shared b
    "a_private_8x4": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (8, 4, False, True),
            "threads": (2, 4, 2),
            "shared": (2, 2),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
        },
        (1, 2),
    ),
    # a shared by every cluster of one grid row group (GM = 1), b private
    "a_1x32": (
        (1, 1, 32, 256),
        (1, 1, 256, 4096),
        {
            "mcast": (1, 32),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
        },
        (1, 2),
    ),
    # b shared by every cluster (GN = 1), a private
    "b_16x1": (
        (1, 1, 1024, 256),
        (1, 1, 256, 64),
        {
            "mcast": (16, 1),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 4,
            "stationary": "b",
        },
        (2, 1),
    ),
    # the transposed layout 4 x 8 (a shared along a grid row of 8, b along a grid column of 4): 2 x 2 rounds a block,
    # 4 chunks a strip (two flights), stationary a, stationary b, and streamed both
    "a_4x8_transposed": (
        (1, 1, 256, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (4, 8),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
        },
        (2, 2),
    ),
    "b_4x8_transposed": (
        (1, 1, 256, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (4, 8),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "b",
        },
        (2, 2),
    ),
    "mcast_4x8_transposed": (
        (1, 1, 256, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (4, 8),
            "threads": (2, 4, 2),
            "shared": (2, 2),
            "sub_block": (1, 1),
            "k_block_tiles": 2,
            "stationary": False,
        },
        (1, 2),
    ),
    # the read-ahead in the plain multicast regime (no stationary strip): 16 chunks a cluster, 1-tile chunks, the ring
    # wraps
    "mcast_streamed_16_chunks": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (8, 4),
            "threads": (2, 1, 1),
            "shared": (1, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 1,
            "stationary": False,
        },
        (2, 4),
    ),
    # the last round in two half-width rounds, on the transposed 4 x 8 layout (b's group 4), C = 4, the block matmul,
    # b's two-flight loop (8 and 16 chunks a cluster): a 4 x 1 round with one round along M, and a 2 x 2 round with
    # two rounds along M (the second half is a fifth round of a four-round block, on the fourth round's rows of a)
    "tail_4x8_round4x1": (
        (1, 1, 512, 256),
        (1, 1, 256, 1024),
        {
            "mcast": (4, 8),
            "threads": (2, 4, 2),
            "shared": (4, 1),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
            "block_matmul": True,
            "tail_split": True,
        },
        (1, 2),
    ),
    "tail_4x8_round2x2_bmg2": (
        (1, 1, 512, 256),
        (1, 1, 256, 2048),
        {
            "mcast": (4, 8),
            "threads": (2, 4, 2),
            "shared": (2, 2),
            "sub_block": (1, 2),
            "k_block_tiles": 2,
            "stationary": "a",
            "block_matmul": True,
            "tail_split": True,
        },
        (2, 2),
    ),
}

HOST_ONLY = ("block_matmul", "tail_split")  # create_program_artifacts' knobs that blocking does not take


@pytest.mark.parametrize("name", list(CASES))
def test_pinned(device, name):
    shape_a, shape_b, knobs, groups = CASES[name]
    ta, tb, a, b = random_operands(device, shape_a, shape_b)
    plan_knobs = {k: v for k, v in knobs.items() if k not in HOST_ONLY}
    k = blocking(a, b, allocate_result(a, b), False, **plan_knobs)
    assert (k["stationary"] or False) == knobs["stationary"], k
    assert (k["block_m_groups"], k["block_n_groups"]) == groups, k
    assert k["split"] == ("mcast+stationary" if knobs["stationary"] else "mcast"), k
    check(read(run_program(a, b, allocate_result(a, b), **knobs)), reference(ta, tb), 0.998)


@pytest.mark.parametrize("name", [n for n in CASES if n.startswith("tail_")])
def test_tail_split_identical(device, name):
    """The half-width last round multiplies the same tiles in the same K order, so the result is bit-identical to the
    same plan without it; and the op takes it on this plan (b's group 4 <= TAIL_SPLIT_MAX_GROUP)."""
    shape_a, shape_b, knobs, _ = CASES[name]
    _, _, a, b = random_operands(device, shape_a, shape_b, seed=1)
    plan_knobs = {k: v for k, v in knobs.items() if k not in HOST_ONLY}
    out = allocate_result(a, b)
    k = blocking(a, b, out, False, **plan_knobs)
    assert P.tail_split_applies(k, True, None, out, False), k
    on = ttnn.to_torch(run_program(a, b, allocate_result(a, b), **knobs))
    off = ttnn.to_torch(run_program(a, b, allocate_result(a, b), **{**knobs, "tail_split": False}))
    assert torch.equal(on, off)


def test_session(device):
    """The op's own call, then a call pinned to a stationary strip, then a tt-metal program on its result, in one
    device session."""
    ta, tb, a, b = random_operands(device, (1, 1, 512, 256), (1, 1, 256, 1024))
    ref = reference(ta, tb)
    first = read(matmul(a, b, compute_kernel_config=HIFI4))
    out = run_program(a, b, allocate_result(a, b), **CASES["a_8x4_c4_block"][2])
    untilized = read_untilized(out)
    assert_with_pcc(ref, first, 0.998)
    assert_with_pcc(ref, untilized, 0.998)


def test_layout_units():
    """Host-side checks of the transposed layouts, their channels, and the stationary strip's rings."""
    grids = P.cluster_grids(32, 8)
    assert (4, 8, True, True) in grids and (2, 8, False, True) in grids and (8, 8, True, True) not in grids
    assert grids.index((4, 8, True, True)) > grids.index((8, 4, True, True))  # a tie keeps the row-wise layouts
    assert P.transposed_layout(4, 8, 8) and not P.transposed_layout(8, 4, 8) and not P.transposed_layout(1, 8, 8)
    row, col = ttnn.McastCoreOrder.RowMajor, ttnn.McastCoreOrder.ColumnMajor
    assert P.strip_groups((4, 8, True, True), 8) == {"reader_a": (row, 8), "reader_b": (col, 4)}
    assert P.strip_groups((8, 4, True, True), 8) == {"reader_a": (col, 4), "reader_b": (row, 8)}
    assert P.stationary_split(256, 2048, 4) == 0  # one ring
    assert P.stationary_split(512, 2048, 4) == 2  # 1 MiB: 16 B over one ring
    assert P.stationary_split(512, 2048, 1) is None
    assert P.stationary_split(2048, 2048, 4) is None  # 2 MiB a half


@pytest.mark.timeout(3600)
def test_two_rings_8x4(device):
    """2048^3 through the op: a stationary a on the 8 x 4 layout with a 4 x 1 round, a's 8 x 64 strip (1 MiB) over
    two rings."""
    torch.manual_seed(0)
    ta, tb = torch.randn(1, 1, 2048, 2048), torch.randn(1, 1, 2048, 2048)
    a = put(ta, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b = put(tb, device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    k = blocking(a, b, allocate_result(a, b), False)
    assert k["split"] == "mcast+stationary" and k["mcast"] == (8, 4, True, True) and k["stationary_split"] == 2, k
    # b's group is 8 (> TAIL_SPLIT_MAX_GROUP): the half-width last round is built for this plan, and the op does not
    # take it.
    out = allocate_result(a, b)
    assert P.tail_split_built(k, True, None, out, False) and not P.tail_split_applies(k, True, None, out, False), k
    got = read(matmul(a, b, compute_kernel_config=HIFI4))
    assert_with_pcc(reference(ta.bfloat16(), tb.bfloat16()), got, 0.999)
