# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""permute's regimes and thread plans: which program a call gets, and that every thread of it does its share.

1. Every thread ran: the program is built through create_program_artifacts with a thread plan and a 1x1 grid,
   into an output pre-filled with a sentinel, on a shape whose units are not a multiple of the plan's thread
   counts. The kernels size their loops from the plan's counts, so a thread that did not run leaves its units
   holding the sentinel. Every plan a regime can take, and one thread of each kind (the helpers at C = 1).
2. Device session: a tt-metal program before permute, and one after it on permute's output, in one session,
   for every regime (the explicit- and implicit-sync kernels hand their transaction tag back differently).
3. Regime-pinned: one case per regime (and per reader/writer mode) asserting the regime the op selects and the
   result, in DRAM and in L1; the chunked-W RowTranspose with the stripe width capped at 16 tiles.
4. RowTranspose's bank runs: calls inside and outside `bank_run_domain`, asserting the writer mode the
   plan picks and the result, into a sentinel.
5. RowTranspose's stripe rule: the stripe width, the w-chunks, the clusters engaged, the thread plan and
   the transaction ids the plan picks, pinned for the kinds of call the rule tells apart; the unit order
   (b1, k, b2, i) is checked by the chunked cases of test 4 (both slab dims and several chunks).
6. TileTransposeInPlace: every whole-tile-read call (p[3] = 2) of a bank-local L1 input is its, in tile
   layout; every plan (0, C, W) it can take ran every thread, on a bank count that is not a multiple of C (the slot
   past the ring) and with banks of fewer pages (their unused slot); one device session with tt-metal programs.
"""

import pytest
import torch

import ttnn
from ttnn.operations.generated.permute import permute
from ttnn.operations.generated.permute.permute_program_artifacts import (
    DRAM_BOUND_CLUSTERS,
    NOC_MAX_BURST_BYTES,
    create_program_artifacts,
    plan_call,
    transaction_ids,
)
from ttnn.operations.generated.permute.regimes import GATHER_MAX_COLUMNS


def _generic_op(io, spec, run_args, tensor_indices):
    """ttnn.experimental.generic_op, each tensor parameter bound by name to its entry of io."""
    run_args.tensor_args = {name: io[i] for name, i in tensor_indices.items()}
    return ttnn.experimental.generic_op(io, spec, run_args)


SENTINEL = -3.0e38

DRAM = ttnn.DRAM_MEMORY_CONFIG
L1 = ttnn.L1_MEMORY_CONFIG


def _input(device, shape, layout, memory=DRAM, seed=0):
    torch.manual_seed(seed)
    t = torch.randn(shape, dtype=torch.bfloat16)
    return t, ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=layout, device=device, memory_config=memory)


def _run_pinned_plan(device, x, dims, threads, **knobs):
    """permute through the artifacts factory, with a thread plan and the grid as given, into a sentinel."""
    out_shape = [x.shape[d] for d in dims]
    sentinel = torch.full(out_shape, SENTINEL, dtype=torch.bfloat16)
    out = ttnn.from_torch(
        sentinel, dtype=ttnn.bfloat16, layout=x.layout, device=device, memory_config=x.memory_config()
    )
    spec, run_args, indices = create_program_artifacts(x, out, list(dims), threads=threads, **knobs)
    return ttnn.to_torch(_generic_op([x, out], spec, run_args, indices))


def _check(got, t, dims):
    ref = t.permute(dims)
    assert got.shape == ref.shape, (got.shape, ref.shape)
    assert not (got == SENTINEL).any(), f"{(got == SENTINEL).sum().item()} elements never written"
    assert torch.equal(got, ref), f"{(got != ref).sum().item()} of {ref.numel()} elements differ"


# (regime, shape, dims, layout, plans). Units on one cluster are not a multiple of the plans' thread counts.
TM, RM = ttnn.TILE_LAYOUT, ttnn.ROW_MAJOR_LAYOUT
THREAD_CASES = [
    ("PageCopy", (1, 3, 5, 40), (0, 2, 1, 3), RM, [(1, 0, 1), (2, 0, 2), (3, 0, 3)]),  # 15 rows
    ("PageCopy", (1, 3, 64, 64), (1, 0, 2, 3), TM, [(1, 0, 1), (2, 0, 2), (3, 0, 3)]),  # 12 tiles
    ("TileRowGather", (1, 32, 40, 32), (0, 2, 1, 3), TM, [(3, 0, 3), (1, 0, 1), (2, 0, 2)]),  # 40 tiles
    (
        "RowTranspose",
        (1, 5, 19, 20),
        (0, 2, 3, 1),
        RM,
        [(2, 4, 4), (4, 4, 2), (1, 1, 1), (2, 2, 2), (1, 4, 1)],
    ),  # 19 stripes
    (
        "TileTranspose",
        (1, 3, 64, 96),
        (0, 1, 3, 2),
        TM,
        [(2, 2, 2), (2, 4, 2), (1, 1, 1), (4, 4, 2), (1, 2, 1)],
    ),  # 18 tiles
    ("TileSlabTranspose", (1, 40, 7, 32), (0, 2, 3, 1), TM, [(4, 4, 2), (2, 4, 4), (1, 1, 1)]),  # 14 M tiles, gather
    (
        "TileSlabTranspose",
        (1, 3, 400, 3),
        (0, 3, 1, 2),
        TM,
        [(2, 2, 2), (2, 4, 4), (4, 4, 2), (1, 1, 1)],
    ),  # 39 M tiles, scatter
    # One cluster of a 32-bank part: the read path (the in-place path needs every bank on an engaged cluster).
    ("TileColumnGather", (1, 3, 400, 1), (0, 3, 1, 2), TM, [(6, 0, 0), (4, 0, 0), (1, 0, 0)]),  # 39 tiles
]


def _thread_params():
    for regime, shape, dims, layout, plans in THREAD_CASES:
        for plan in plans:
            yield pytest.param(
                regime,
                shape,
                dims,
                layout,
                plan,
                id=f"{regime}-{'x'.join(map(str, shape))}-R{plan[0]}C{plan[1]}W{plan[2]}",
            )


@pytest.mark.parametrize("regime,shape,dims,layout,threads", list(_thread_params()))
def test_every_thread_ran(device, regime, shape, dims, layout, threads):
    t, x = _input(device, shape, layout)
    grid = ttnn.CoreCoord(1, 1)
    plan = plan_call(x, list(dims), grid=grid, threads=threads)
    assert plan.regime == regime and plan.threads == threads and len(plan.counts) == 1
    if threads[1] and plan.round_size == 1:  # tiles dealt one at a time: ragged against the four NEOs
        assert plan.num_units % 4 != 0, "the shape must leave a ragged last round"
    _check(_run_pinned_plan(device, x, dims, threads, grid=grid), t, dims)


def _in_place_call(shape, dims, layout, memory):
    """Whether the call is TileTransposeInPlace's on the full grid of the test device: tile layout, an input in L1
    (one bank a cluster on this part), and the output's last dim the input's H (whole-tile reads)."""
    rank = len(shape)
    return layout == TM and memory is L1 and dims[-1] % rank == rank - 2


# (regime, shape, dims, layout): one case per regime and reader / writer mode (test 3). In L1 a call of
# TileTransposeInPlace's predicate is its (test 6): the regime named is the one a DRAM input takes.
PINNED = [
    ("PageCopy", (4, 8, 32, 256), (1, 0, 2, 3), RM),
    ("PageCopy", (1, 1, 64, 128), (0, 1, 2, 3), TM),
    ("TileRowGather", (2, 32, 64, 128), (0, 2, 1, 3), TM),
    ("RowTranspose", (1, 16, 20, 20), (0, 2, 3, 1), RM),
    ("RowTranspose", (2, 1, 100, 47), (0, 1, -1, -2), RM),  # S_q > 32: several segments per output row
    ("TileTranspose", (1, 4, 16, 400), (0, 1, 3, 2), TM),
    ("TileTranspose", (1, 400, 144), (0, 2, 1), TM),  # in place: M = 3 slots a bank, odd (the slot past the ring)
    ("TileTranspose", (1, 3, 64, 96), (0, 1, 3, 2), TM),  # in place: 18 pages on 32 banks (M = 1)
    ("TileTranspose", (2, 3, 64, 96), (1, 0, 3, 2), TM),  # leading dims swapped as well
    ("TileTranspose", (1, 2, 1024, 288), (0, 1, 3, 2), TM),  # in place: M = 18
    ("TileSlabTranspose", (1, 32, 32, 64), (0, 2, 3, 1), TM),  # gather only
    ("TileSlabTranspose", (1, 4, 400, 3), (0, 3, 1, 2), TM),  # scatter only
    ("TileSlabTranspose", (2, 3, 4, 5), (3, 2, 1, 0), TM),  # gather and scatter
    ("TileColumnGather", (1, 4, 400, 1), (0, 3, 1, 2), TM),  # L1: in place; DRAM: valid faces read first
    ("TileColumnGather", (1, 2, 70, 2), (0, 3, 1, 2), TM),  # two columns, 6 valid rows in the last tile row
]


@pytest.mark.parametrize("memory", [DRAM, L1], ids=["DRAM", "L1"])
@pytest.mark.parametrize(
    "regime,shape,dims,layout", PINNED, ids=lambda v: "x".join(map(str, v)) if isinstance(v, tuple) else str(v)
)
def test_regime_pinned(device, regime, shape, dims, layout, memory):
    t, x = _input(device, shape, layout, memory)
    expected = "TileTransposeInPlace" if _in_place_call(shape, dims, layout, memory) else regime
    assert plan_call(x, list(dims)).regime == expected
    y = permute(x, dims)
    assert y.memory_config().buffer_type == memory.buffer_type  # the output is allocated where the input is
    canon = [d % len(shape) for d in dims]
    _check(ttnn.to_torch(y), t, canon)


@pytest.mark.parametrize("memory", [DRAM, L1], ids=["DRAM", "L1"])
def test_row_transpose_chunked_width(device, memory):
    """W = 4096 is 128 tiles: with the stripe width capped at 16 tiles a row is read in 8 chunks (Kw = 8)."""
    shape, dims = (1, 1, 32, 4096), (0, 1, 3, 2)
    t, x = _input(device, shape, RM, memory)
    plan = plan_call(x, list(dims), swt_cap=16)
    assert plan.regime == "RowTranspose" and plan.knobs["stripe_width_tiles"] == 16 and plan.knobs["w_chunks"] == 8
    _check(_run_pinned_plan(device, x, dims, plan.threads, swt_cap=16), t, dims)


def test_row_transpose_row_above_one_packet(device, expect_error):
    """validate() refuses a row-major row above one NoC packet (64 KiB) only where a whole row is one ring entry
    (PageCopy). RowTranspose moves row chunks of at most one stripe, so a 66,048-B row runs (Kw > 1)."""
    shape, dims = (1, 1, 32, 33024), (0, 1, 3, 2)
    t, x = _input(device, shape, RM)
    assert x.buffer_page_size() > NOC_MAX_BURST_BYTES
    plan = plan_call(x, list(dims))
    assert plan.regime == "RowTranspose" and plan.knobs["w_chunks"] > 1
    _check(ttnn.to_torch(permute(x, dims)), t, list(dims))
    with expect_error(NotImplementedError, "exceeds one NoC packet"):
        permute(x, (1, 0, 2, 3))  # PageCopy: a whole row per entry


SESSION = [
    ("PageCopy", (2, 4, 17, 50), (1, 0, -2, -1), RM),
    ("PageCopy", (1, 1, 64, 128), (0, 1, 2, 3), TM),
    ("TileRowGather", (2, 32, 64, 128), (0, 2, 1, 3), TM),
    ("RowTranspose", (1, 16, 20, 20), (0, 2, 3, 1), RM),
    ("TileTranspose", (1, 400, 144), (0, 2, 1), TM),
    ("TileColumnGather", (1, 4, 400, 1), (0, 3, 1, 2), TM),
    ("TileSlabTranspose", (1, 4, 400, 3), (0, 3, 1, 2), TM),
    ("TileSlabTranspose", (1, 32, 32, 64), (0, 2, 3, 1), TM),
]


@pytest.mark.parametrize(
    "regime,shape,dims,layout", SESSION, ids=lambda v: "x".join(map(str, v)) if isinstance(v, tuple) else str(v)
)
def test_device_session(device, regime, shape, dims, layout):
    """In one device session: a tt-metal program (to_layout) builds permute's input, then permute, then a
    tt-metal program (to_layout to the other layout) reads permute's output."""
    torch.manual_seed(0)
    t = torch.randn(shape, dtype=torch.bfloat16)
    other = TM if layout == RM else RM
    staged = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=other, device=device)
    x = ttnn.to_layout(staged, layout)  # a tt-metal program before permute
    assert plan_call(x, list(dims)).regime == regime
    y = permute(x, dims)
    z = ttnn.to_layout(y, other)  # a tt-metal program after permute, on its output
    canon = [d % len(shape) for d in dims]
    _check(ttnn.to_torch(ttnn.from_device(z)), t, canon)
    # and permute once more after that program, in the same session
    _check(ttnn.to_torch(permute(x, dims)), t, canon)


# (id, shape, dims, memory, knobs, bank runs expected). Inside bank_run_domain the transposed tile is packed
# whole and the writer stores each DRAM bank's run of output pages in one write; outside, the row-segment writer.
G6 = ttnn.CoreCoord(3, 2)
G1 = ttnn.CoreCoord(1, 1)
BANK_RUN_CASES = [
    ("stem_640", (1, 16, 640, 640), (0, 2, 3, 1), DRAM, {}, True),
    ("stem_20_6_clusters", (1, 16, 20, 20), (0, 2, 3, 1), DRAM, {"grid": G6}, True),
    ("dfl_transpose_8400_6_clusters", (1, 4, 16, 8400), (0, 1, 3, 2), DRAM, {"grid": G6}, True),
    ("dfl_transpose_400_6_clusters", (1, 4, 16, 400), (0, 1, 3, 2), DRAM, {"grid": G6}, True),
    ("dfl_to_nchw_8400_6_clusters", (1, 4, 8400, 1), (0, 3, 1, 2), DRAM, {"grid": G6}, False),  # page of 8400
    ("w47_odd_slab_base", (4, 8, 32, 47), (0, 2, 3, 1), DRAM, {}, True),  # runs start in either bank
    ("sq3_w50", (1, 3, 17, 50), (0, 2, 3, 1), DRAM, {}, True),  # a 6-B page in a 64-B slot
    ("rank3_sq32", (1, 32, 40), (0, 2, 1), DRAM, {}, False),  # a 64-B page: two face rows
    ("sq17", (1, 1, 17, 64), (0, 1, 3, 2), DRAM, {}, False),
    ("sq100_qs4", (2, 1, 100, 47), (0, 1, 3, 2), DRAM, {}, False),
    ("l1_stem_20", (1, 16, 20, 20), (0, 2, 3, 1), L1, {}, False),  # an L1 output
    ("padded_round_1x1", (1, 16, 19, 20), (0, 2, 3, 1), DRAM, {"grid": G1}, True),
    ("padded_round_1x1_C1", (1, 5, 19, 20), (0, 2, 3, 1), DRAM, {"grid": G1, "threads": (1, 1, 1)}, True),
    ("padded_round_1x1_442", (1, 5, 19, 20), (0, 2, 3, 1), DRAM, {"grid": G1, "threads": (4, 4, 2)}, True),
    ("chunked_sq16", (1, 1, 16, 4096), (0, 1, 3, 2), DRAM, {"swt_cap": 16}, True),
    ("chunked_sq32", (1, 1, 32, 4096), (0, 1, 3, 2), DRAM, {"swt_cap": 16}, False),
    ("ow_not_1", (2, 16, 8, 40), (3, 0, 2, 1), DRAM, {}, False),
    # Units (b1, k, b2, i): both slab dims and several w-chunks, with runs, with segments (Qs = 2), in L1.
    ("chunked_slabs", (2, 16, 6, 300), (0, 2, 3, 1), DRAM, {"swt_cap": 4}, True),
    ("chunked_slabs_sq40", (2, 40, 3, 200), (0, 2, 3, 1), DRAM, {"swt_cap": 2}, False),
    ("chunked_slabs_l1", (2, 16, 6, 300), (0, 2, 3, 1), L1, {"swt_cap": 4}, False),
    ("chunked_slabs_1x1", (2, 16, 5, 300), (0, 2, 3, 1), DRAM, {"grid": G1, "swt_cap": 4}, True),  # padded rounds
]


@pytest.mark.parametrize("case_id,shape,dims,memory,knobs,runs", BANK_RUN_CASES, ids=[c[0] for c in BANK_RUN_CASES])
def test_row_transpose_bank_runs(device, case_id, shape, dims, memory, knobs, runs):
    t, x = _input(device, shape, RM, memory)
    plan = plan_call(x, list(dims), **{k: v for k, v in knobs.items() if k in ("grid", "threads", "swt_cap")})
    assert plan.regime == "RowTranspose"
    assert plan.knobs["bank_runs"] == runs and plan.write_runs == runs, plan.knobs
    knobs = {"threads": plan.threads, **knobs}
    _check(_run_pinned_plan(device, x, dims, **knobs), t, list(dims))


G32 = ttnn.CoreCoord(8, 4)
G2 = ttnn.CoreCoord(2, 1)
# (id, shape, dims, memory, grid, stripe_width_tiles, w_chunks, clusters engaged, thread plan, DRAM-bound).
STRIPE_RULE_CASES = [
    # DRAM-bound: the narrowest stripe (one NoC word of a row: 4 bf16 tiles) on at most DRAM_BOUND_CLUSTERS clusters;
    # as many row reads as bank runs, and the tie goes to the writers.
    ("stem_640", (1, 16, 640, 640), (0, 2, 3, 1), DRAM, G32, 4, 5, DRAM_BOUND_CLUSTERS, (2, 4, 4), True),
    # Half the width: DRAM-bound on DRAM_BOUND_CLUSTERS (20) clusters and not on 16; more row reads than bank runs, so
    # the readers get the harts.
    ("stem_640x320", (1, 16, 640, 320), (0, 2, 3, 1), DRAM, G32, 4, 3, DRAM_BOUND_CLUSTERS, (4, 4, 2), True),
    # The same call on tensors in L1 is never DRAM-bound: the whole W and the whole grid.
    ("stem_128_l1", (1, 16, 128, 640), (0, 2, 3, 1), L1, G32, 20, 1, 32, (2, 4, 4), False),
    # Occupancy: one slab of 128 tiles is cut down to one NoC word a row, 32 stripes on 8 clusters.
    ("one_slab_4096", (1, 32, 4096), (0, 2, 1), DRAM, G32, 4, 32, 8, (2, 4, 4), False),
    # Occupancy on 2 clusters: 4 slabs of 13 tiles become 8 stripes of 7, a round for each cluster.
    ("dfl_transpose_400_2_clusters", (1, 4, 16, 400), (0, 1, 3, 2), DRAM, G2, 7, 2, 2, (2, 4, 4), False),
    # Enough slabs for every cluster and not DRAM-bound: the coarsest stripe that fits.
    ("dfl_transpose_8400_2_clusters", (1, 4, 16, 8400), (0, 1, 3, 2), DRAM, G2, 53, 5, 2, (2, 4, 4), False),
    ("sq32_256", (1, 32, 256, 256), (0, 2, 3, 1), DRAM, G32, 8, 1, 32, (2, 4, 4), False),
    ("stem_20_2_clusters", (1, 16, 20, 20), (0, 2, 3, 1), DRAM, G2, 1, 1, 2, (4, 4, 2), False),
]


@pytest.mark.parametrize(
    "case_id,shape,dims,memory,grid,swt,kw,clusters,threads,dram_bound",
    STRIPE_RULE_CASES,
    ids=[c[0] for c in STRIPE_RULE_CASES],
)
def test_row_transpose_stripe_rule(device, case_id, shape, dims, memory, grid, swt, kw, clusters, threads, dram_bound):
    """What stripe_width_tiles_of and thread_plan_of pick (the plan only; the results are tests 3 and 4's)."""
    _, x = _input(device, shape, RM, memory)
    plan = plan_call(x, list(dims), grid=grid)
    assert plan.regime == "RowTranspose"
    assert (plan.knobs["stripe_width_tiles"], plan.knobs["w_chunks"]) == (swt, kw), plan.knobs
    assert len(plan.counts) == clusters and plan.threads == threads, (len(plan.counts), plan.threads)
    assert plan.dram_bound == dram_bound


def test_transaction_ids():
    """Every explicit-sync hart of a cluster an id of its own among the user ids; an implicit-sync side tags nothing
    itself and keeps 0."""
    assert transaction_ids(2, 4, True, True) == {
        "reader_trid_base": 1,
        "reader_trid_step": 1,
        "writer_trid_base": 3,
        "writer_trid_step": 1,
    }
    assert transaction_ids(4, 2, True, True)["writer_trid_base"] == 5
    assert transaction_ids(2, 2, True, True)["writer_trid_base"] == 3
    assert transaction_ids(3, 3, True, False) == {
        "reader_trid_base": 1,
        "reader_trid_step": 1,
        "writer_trid_base": 0,
        "writer_trid_step": 0,
    }
    for R, W in ((2, 4), (4, 2), (1, 1)):
        assert set(transaction_ids(R, W, False, False).values()) == {0}
        assert transaction_ids(R, W, False, True) == {
            "reader_trid_base": 0,
            "reader_trid_step": 0,
            "writer_trid_base": 1 + R,
            "writer_trid_step": 1,
        }


@pytest.mark.parametrize(
    "shape,regime",
    [
        ((1, 4, 8400, 1), "TileColumnGather"),
        ((1, 4, 400, 2), "TileColumnGather"),
        ((1, 4, 400, 3), "TileSlabTranspose"),
    ],
    ids=["W1", "W2", "W3"],
)
def test_tile_column_gather_rule(device, shape, regime):
    """A whole-tile-read, scattered-row call of at most GATHER_MAX_COLUMNS valid columns is TileColumnGather's, a wider
    one TileSlabTranspose's: so in DRAM. In L1 (bank-local on this part) both are TileTransposeInPlace's. Every regime
    named takes a call its predicate holds for, and the result is exact."""
    dims = (0, 3, 1, 2)
    t, x = _input(device, shape, TM, DRAM)
    plan = plan_call(x, list(dims))
    assert plan.regime == regime and (shape[-1] <= GATHER_MAX_COLUMNS) == (regime == "TileColumnGather")
    if regime == "TileColumnGather":
        assert not plan.gather["own"] and plan.threads == (6, 0, 0)
    _check(ttnn.to_torch(permute(x, dims)), t, list(dims))
    t, x = _input(device, shape, TM, L1)
    assert plan_call(x, list(dims)).regime == "TileTransposeInPlace"
    for split in ("TileColumnGather", "TileSlabTranspose", "TileTransposeInPlace"):
        out = ttnn.allocate_tensor_on_device(
            ttnn.TensorSpec(ttnn.Shape([shape[d] for d in dims]), x.dtype, TM, L1), device
        )
        spec, run_args, indices = create_program_artifacts(x, out, list(dims), split=split)
        _check(ttnn.to_torch(_generic_op([x, out], spec, run_args, indices)), t, dims)


# Test 6: TileTransposeInPlace's plans (0, C, W) on 133 pages, M = 5 slots a bank (5 on banks 0-4, 4 elsewhere):
# a slot past the ring for C = 2 and C = 4, an unused last slot on 27 banks; W = C, 2 C, 3 C and 4 C.
IN_PLACE_PLANS = [(0, 1, 1), (0, 1, 4), (0, 2, 2), (0, 2, 4), (0, 2, 6), (0, 4, 4)]


@pytest.mark.parametrize("threads", IN_PLACE_PLANS, ids=lambda t: f"C{t[1]}W{t[2]}")
@pytest.mark.parametrize(
    "shape,dims", [((1, 7, 608, 32), (0, 1, 3, 2)), ((1, 7, 608, 3), (0, 3, 1, 2))], ids=["whole", "scatter"]
)
def test_in_place_every_thread_ran(device, shape, dims, threads):
    t, x = _input(device, shape, TM, L1)
    plan = plan_call(x, list(dims), threads=threads)
    assert plan.regime == "TileTransposeInPlace" and plan.threads == threads
    assert plan.in_place["slots"] == 5 and plan.ct_args["scatter"] == (dims[2] != 3)
    _check(_run_pinned_plan(device, x, dims, threads), t, dims)


def test_in_place_session_l1(device):
    """TileTransposeInPlace in one device session: a tt-metal program writes the L1 input that the NEOs read where it
    lies, permute, a tt-metal program reads the output, permute again on an input another program rewrote; whole
    and scattered writes."""
    for shape, dims in (((1, 400, 144), (0, 2, 1)), ((1, 4, 400, 1), (0, 3, 1, 2))):
        for seed in (0, 1):
            torch.manual_seed(seed)
            t = torch.randn(shape, dtype=torch.bfloat16)
            staged = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=RM, device=device, memory_config=L1)
            x = ttnn.to_layout(staged, TM)  # a tt-metal program before permute
            assert plan_call(x, list(dims)).regime == "TileTransposeInPlace"
            y = permute(x, dims)
            z = ttnn.to_layout(y, RM)  # a tt-metal program after permute, on its output
            _check(ttnn.to_torch(ttnn.from_device(z)), t, list(dims))
            _check(ttnn.to_torch(permute(x, dims)), t, list(dims))


def _gather_in_place(device, x, dims):
    """permute as TileColumnGather builds it: the op itself picks TileTransposeInPlace for an L1 input, so the regime
    is named to the program builder, into an output allocated as permute allocates it."""
    out_spec = ttnn.TensorSpec(ttnn.Shape([x.shape[d] for d in dims]), x.dtype, x.layout, L1, tile=x.tile)
    out = ttnn.allocate_tensor_on_device(out_spec, device)
    spec, run_args, indices = create_program_artifacts(x, out, list(dims), split="TileColumnGather")
    return _generic_op([x, out], spec, run_args, indices)


def test_tile_column_gather_session_l1(device):
    """TileColumnGather's in-place path in one device session: a tt-metal program writes the L1 input (the
    data-movement caches do not see the NoC's writes, so stale lines would show), permute, a tt-metal program reads
    the output, permute again on an input another program rewrote in between."""
    shape, dims = (1, 4, 400, 1), (0, 3, 1, 2)
    for seed in (0, 1):
        torch.manual_seed(seed)
        t = torch.randn(shape, dtype=torch.bfloat16)
        staged = ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=RM, device=device, memory_config=L1)
        x = ttnn.to_layout(staged, TM)  # a tt-metal program before permute
        plan = plan_call(x, list(dims), split="TileColumnGather")
        assert plan.regime == "TileColumnGather" and plan.gather["own"]
        y = _gather_in_place(device, x, dims)
        z = ttnn.to_layout(y, RM)  # a tt-metal program after permute, on its output
        _check(ttnn.to_torch(ttnn.from_device(z)), t, list(dims))
        _check(ttnn.to_torch(_gather_in_place(device, x, dims)), t, list(dims))
