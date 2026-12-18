# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Contract: the read returns the same bits every time, from inputs it leaves alone.

`test_attn_res.py` measures what one read computes. Nothing there measures what a read
leaves behind, and the two are independent — a read that corrupts state it shares with the
next read still agrees with its own oracle, and PCC against torch is computed per read.

`TtAttnRes` carries three things across reads, each documented in `tt/attn_res/attn_res.py`
as safe to reuse and none of it measured until here:

  * `_exchange_scratch` — one `[1, 2 * tp, N, 1]` buffer per token count, which every read
    writes its own statistics and its peers' planes into. Its docstring's claim is that it
    "carries nothing between reads".
  * `_exchange_semaphore` — one global arrival semaphore for the whole walk, deliberately
    not program-local, reset in kernel after the wait rather than at launch.
  * `_score_columns` — the block's stacked query columns, memoized on the queries' `id`s, so
    a second run of a block takes a different host path to the same operand than its first.

A second run of an identical read is what tests all three at once, and it needs no oracle:
same inputs, same state, same program, so the only correct answer is the same bits. The
same run also gives the other two properties for free — a borrowed input read back
afterwards must be unchanged, and a warm program cache must not grow.

Random queries throughout. What is under test is repetition, which the weights cannot
influence: any query at all exercises the same scratch, semaphore and memo.
"""

import pytest
from loguru import logger

import ttnn
from models.demos.deepseek_v3_d_p.reference.kimi_k3.attn_res.attn_res import EPS
from models.demos.deepseek_v3_d_p.tests.attn_res.assertions import assert_bit_identical
from models.demos.deepseek_v3_d_p.tests.attn_res.model.harness import (
    FABRIC,
    HIDDEN_SIZE,
    L1_SMALL_SIZE,
    PER_CHIP_TOKENS,
    blackhole_only,
    compose,
    generator,
    place_case,
    placements,
    random_case,
    random_queries,
    stage_4x4_placements,
)
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import (
    fabric2d_device_params,
    torus_x_device_params,
    torus_xy_device_params,
)
from models.demos.deepseek_v3_d_p.tests.measure.determinism import (
    device_mismatch_marker_is_set,
    fold_mismatches,
    mismatch_report,
)
from models.demos.deepseek_v3_d_p.tests.measure.trace import TracedStep
from models.demos.deepseek_v3_d_p.tt.attn_res.attn_res import TtAttnRes

# The constructor makes two global semaphores: `attn_res_block_stats` counts its peers'
# arrivals on one of the op's own (consumed by subtraction, so not one to share), and the
# read's exchange counts its peers' statistics on the other. Peers increment both by
# address, so neither may be made (and reset) on first use.
CONSTRUCTOR_SEMAPHORES = 2

# One full 12-layer block of read sites against the widest sealed set the walk reaches, so
# the batch axis, the site-major permute and every candidate-axis kernel are all live.
READ_SITES = 24
NUM_SEALED = 8
# Back-to-back runs of that block with no sync between them; the first is the reference.
REPEATS = 50

# Trace capture needs its own region; the rest of the suite runs eager and does not reserve one.
TRACE_REGION_SIZE = 23887872
TRACED = {**FABRIC, "trace_region_size": TRACE_REGION_SIZE}

on_mesh = pytest.mark.parametrize(
    "mesh_device, device_params, sp_axis", placements(), indirect=["mesh_device", "device_params"]
)
# The traced arms mirror `placements()` rather than sampling it: a trace freezes the
# fabric routes its captured programs resolved, so a route that only goes wrong on a
# wrapped axis stays wrong for the whole replay and cannot be caught on the other arms.
_TRACED_BOX = {"trace_region_size": TRACE_REGION_SIZE, "require_exact_physical_num_devices": True}

on_traced_mesh = pytest.mark.parametrize(
    "mesh_device, device_params, sp_axis",
    [
        pytest.param((2, 4), TRACED, 0, id="mesh-2x4"),
        pytest.param(
            (8, 4),
            fabric2d_device_params(l1_small_size=L1_SMALL_SIZE, **_TRACED_BOX),
            0,
            id="mesh-8x4",
        ),
        pytest.param(
            (8, 4),
            torus_x_device_params(l1_small_size=L1_SMALL_SIZE, **_TRACED_BOX),
            0,
            id="torusx-mesh-8x4",
        ),
        pytest.param(
            (8, 4),
            torus_xy_device_params(l1_small_size=L1_SMALL_SIZE, **_TRACED_BOX),
            0,
            id="torusxy-mesh-8x4",
        ),
        *stage_4x4_placements(trace_region_size=TRACE_REGION_SIZE),
    ],
    indirect=["mesh_device", "device_params"],
)

pytestmark = blackhole_only


def _host_inputs(num_tokens, seed=0):
    """One block's inputs on host: the live stream, the sealed set, and a query per site."""
    rng = generator(seed)
    running_sum, block_residual = random_case(rng, num_tokens, NUM_SEALED)
    return running_sum, block_residual, random_queries(rng, READ_SITES)


def _read_block_on_device(op, tt_block, tt_prefix, tt_queries):
    """Every read site of one block, in the order the walk issues them, left on device.

    `read_block` without the host: composing each site would sync the chips 24 times a block
    and hide the skew a reuse race needs.
    """
    partials, shifts, masses, _ = op.inter_block(tt_block, tt_queries)
    reads = [op.merge(partials, shifts, masses, tt_prefix, q, site) for site, q in enumerate(tt_queries)]
    for tensor in (partials, shifts, masses):
        ttnn.deallocate(tensor)
    return reads


@on_mesh
def test_read_repeats_exactly_without_disturbing_its_inputs(mesh_device, device_params, sp_axis):
    """`REPEATS` back-to-back runs of a 24-site block, no sync between them: same bits out,
    same bits left behind.

    Every run after the first carries the signal. It reuses the scratch, the gathered
    statistics and the semaphores the run before wrote, and takes the memoized query stack
    rather than building one. A stale plane in the scratch, a semaphore left off zero, a
    peer writing a buffer this chip is still reading, or a freed memo entry all show up as
    a run that disagrees with the first. The first run's reads stay on device as the
    reference and each later run's mismatch folds into one device marker, read back once at
    the end, so the chips are free to drift apart (`tests/measure/determinism.py`).

    Inputs are borrowed by both `inter_block` and `merge`, so they are also compared, on
    device, against copies made up front. The op reaches its operands through slices that
    share their parent's buffer, which makes an accidental in-place write land in a caller's
    tensor rather than a temporary — and every read after it would still match its own oracle.
    """
    op = TtAttnRes(mesh_device, hidden_size=HIDDEN_SIZE, eps=EPS, sp_axis=sp_axis, tp_axis=1 - sp_axis)
    num_tokens = PER_CHIP_TOKENS * op.sp_factor
    running_sum, block_residual, queries = _host_inputs(num_tokens)

    tt_prefix, tt_block = place_case(op, running_sum, block_residual)
    tt_queries = [op.to_query(q) for q in queries]
    borrowed = [tt_prefix, tt_block, *tt_queries]
    originals = [ttnn.clone(tensor) for tensor in borrowed]

    references = _read_block_on_device(op, tt_block, tt_prefix, tt_queries)

    # Counted around the reads only: the compares build programs of their own on the first fold.
    compiled = 0
    marker = None
    for repeat in range(1, REPEATS):
        warm_entries = mesh_device.num_program_cache_entries()
        reads = _read_block_on_device(op, tt_block, tt_prefix, tt_queries)
        compiled += mesh_device.num_program_cache_entries() - warm_entries
        marker = fold_mismatches(marker, references, reads)
        # The last run's reads stay for the failure report.
        if repeat < REPEATS - 1:
            for tensor in reads:
                ttnn.deallocate(tensor)
    untouched = fold_mismatches(None, originals, borrowed)

    site_names = [f"site {site} repeat" for site in range(READ_SITES)]
    assert not device_mismatch_marker_is_set(marker), mismatch_report(site_names, references, reads)
    input_names = ["running_sum", "block_residual", *(f"query {site}" for site in range(READ_SITES))]
    assert not device_mismatch_marker_is_set(untouched), mismatch_report(input_names, originals, borrowed)

    entries = mesh_device.num_program_cache_entries()
    assert compiled == 0, (
        f"the later runs compiled {compiled} more programs than the first — "
        f"the read is not hitting the program cache it already populated"
    )

    logger.info(
        f"{READ_SITES} sites x{REPEATS} at S={NUM_SEALED}, T={num_tokens} ({PER_CHIP_TOKENS}/chip): "
        f"bit-identical, inputs unchanged, {entries} cached programs"
    )

    for tensor in (*borrowed, *originals, *references, *reads, marker, untouched):
        ttnn.deallocate(tensor)


@on_traced_mesh
def test_trace_replay_matches_eager(mesh_device, device_params, sp_axis):
    """A captured read replays to the same bits it produced eagerly.

    The walk is traced in production, and capture changes what the host does without
    changing what the device computes — so any divergence here is the op reaching for
    something that only exists on the eager path. The exchange scratch and the global
    semaphore are exactly that shape of dependency: both are host-allocated once and then
    addressed by the kernels, so a capture that recorded them wrongly would replay against
    the wrong buffer.

    One site, not the block. Capture cost scales with the call sequence and the sequence
    that matters here is a single fused read.
    """
    op = TtAttnRes(mesh_device, hidden_size=HIDDEN_SIZE, eps=EPS, sp_axis=sp_axis, tp_axis=1 - sp_axis)
    num_tokens = PER_CHIP_TOKENS * op.sp_factor
    running_sum, block_residual, queries = _host_inputs(num_tokens)

    tt_prefix, tt_block = place_case(op, running_sum, block_residual)
    tt_queries = [op.to_query(q) for q in queries]

    partials, shifts, masses, _ = op.inter_block(tt_block, tt_queries)

    # Capture replays programs, it does not build them: the compile pass, the query stack and
    # the lazily-created scratch and semaphore all have to exist before the region opens.
    eager = op.merge(partials, shifts, masses, tt_prefix, tt_queries[0], 0)
    ttnn.synchronize_device(mesh_device)
    want = compose(op, eager)
    ttnn.deallocate(eager)

    # The eager call above compiled; the trace frees its captured output on exit.
    with TracedStep(
        mesh_device, lambda: op.merge(partials, shifts, masses, tt_prefix, tt_queries[0], 0), compile_runs=0
    ) as traced:
        traced.capture()
        for _ in range(2):
            traced.replay(sync=False)
        ttnn.synchronize_device(mesh_device)
        assert_bit_identical(want, compose(op, traced.output), name="trace replay")
    logger.info(f"trace replay bit-identical to eager at T={num_tokens} ({PER_CHIP_TOKENS}/chip)")

    for tensor in (partials, shifts, masses, tt_prefix, tt_block, *tt_queries):
        ttnn.deallocate(tensor)


@on_mesh
def test_the_statistics_semaphores_predate_the_first_read(mesh_device, device_params, sp_axis):
    """Construction is what allocates them, not the read that first needs them.

    Creating a global semaphore resets it through a blocking mesh write, and a write
    inside a trace capture region is fatal. A set built on first use would put that
    write wherever the first read happened to be, so a caller that captures cold would
    have to know to run a read eagerly first -- for a buffer whose size depends on
    nothing a read carries.

    Counting the calls rather than reading the attribute afterwards is deliberate: what
    a capture cares about is when the allocation happens, not that one exists.
    """
    created = []
    original = ttnn.create_global_semaphore

    def counting(*args, **kwargs):
        created.append(None)
        return original(*args, **kwargs)

    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(ttnn, "create_global_semaphore", counting)
    try:
        TtAttnRes(mesh_device, hidden_size=HIDDEN_SIZE, eps=EPS, sp_axis=sp_axis, tp_axis=1 - sp_axis)
    finally:
        monkeypatch.undo()

    assert len(created) == CONSTRUCTOR_SEMAPHORES, (
        "construction has to make the block statistics' and the read exchange's arrival "
        f"semaphores up front, and they are the only ones the constructor owns: got {len(created)}"
    )
    logger.info(f"semaphores at construction: {len(created)}")
