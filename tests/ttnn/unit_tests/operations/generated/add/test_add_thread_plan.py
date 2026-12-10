# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The thread plan and the blocking knobs of add.

1. Every thread ran: the program is built through the op's private builder at several thread plans, into
   an output pre-filled with a sentinel. Each reader, NEO and writer sizes its loop from the plan's counts,
   so a thread that did not run leaves sentinel tiles behind; a correct result everywhere shows they all ran.
2. The blocking knobs (SYNC_TILES, MAX_BLOCK_TILES, RING_DEPTH_PER_NEO) give the same result when turned.
3. One device session: add after an implicit-sync tt-metal program, and a tt-metal program
   (`ttnn.to_layout` to row-major, an untagged untilize) after add.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    L1_THREAD_PLAN,
    THREAD_PLAN,
    core_set_for,
    create_program_artifacts,
    split_readers_for,
    split_tiles,
    thread_plan_for,
    tile_pages,
)

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2), (4, 4, 2)]
# tiles: 2 (fewer than C on most clusters), 13 (one per cluster), 300 (9 or 10 per cluster)
SHAPES = [(17, 64), (1, 2, 400), (1, 3, 320, 320)]


def _put(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _inputs(device, shape, seed=0, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch.manual_seed(seed)
    ta = torch.randn(shape, dtype=torch.bfloat16)
    tb = torch.randn(shape, dtype=torch.bfloat16)
    return ta, tb, _put(ta, device, memory_config), _put(tb, device, memory_config)


def _expected(ta, tb):
    # The op adds in a 32-bit DEST and rounds once to bfloat16.
    return (ta.float() + tb.float()).to(torch.bfloat16).float()


def _run_into_sentinel(device, a, b, shape, memory_config=ttnn.DRAM_MEMORY_CONFIG, **knobs):
    out = _put(torch.full(shape, SENTINEL, dtype=torch.bfloat16), device, memory_config)
    core_set = core_set_for(device)
    # the stream's plans (pages of at most 16 valid rows take regime valid_rows by default, so it is pinned)
    knobs.setdefault("regime", "interleaved_stream")
    _dispatch(a, b, out, default_compute_kernel_config(), core_set, **knobs)
    return ttnn.to_torch(out).float()


def _check(got, ta, tb):
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    expected = _expected(ta, tb)
    # within one bfloat16 ULP
    assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_every_thread_ran(device, shape, threads):
    ta, tb, a, b = _inputs(device, shape)
    _check(_run_into_sentinel(device, a, b, shape, threads=threads), ta, tb)


@pytest.mark.parametrize(
    "knobs",
    [
        {"sync_tiles": 4},
        {"sync_tiles": 8, "threads": (2, 4, 2)},
        {"max_block_tiles": 3},
        {"max_block_tiles": 2, "threads": (4, 4, 2)},
        {"ring_depth_per_neo": 8},
        {"sync_tiles": 4, "max_block_tiles": 5, "ring_depth_per_neo": 4, "threads": (1, 2, 1)},
    ],
    ids=lambda k: "-".join(f"{key}={value}" for key, value in k.items()),
)
def test_knobs_turned(device, knobs):
    """Every block knob is live: groups of SYNC_TILES with a ragged tail, several blocks per NEO, deeper rings.
    1050 tiles: 33 or 32 per cluster."""
    shape = (1, 2, 33600)
    for memory_config in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG):
        ta, tb, a, b = _inputs(device, shape, memory_config=memory_config)
        _check(_run_into_sentinel(device, a, b, shape, memory_config, **knobs), ta, tb)


def test_one_core(device):
    """sub_core_grids of one cluster takes the whole tensor."""
    ta, tb, a, b = _inputs(device, (1, 1, 96, 96))
    cores = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(0, 0))})
    got = ttnn.to_torch(add(a, b, sub_core_grids=cores)).float()
    assert torch.allclose(got, _expected(ta, tb), rtol=2**-7, atol=1e-6)


def test_device_session_after_and_before_tt_metal_programs(device):
    """An implicit-sync tt-metal program (softmax) before add, and an untagged tt-metal program (the untilize of
    to_layout) after it, in one device session. Then add once more, after the untilize."""
    ts, _, s, _ = _inputs(device, (1, 1, 64, 128), seed=1)
    soft = ttnn.to_torch(ttnn.experimental.quasar.softmax(s, dim=-1)).float()
    assert torch.allclose(soft, torch.softmax(ts.float(), dim=-1), atol=2e-2)

    for seed, shape in enumerate([(1, 3, 320, 320), (1, 2, 400)]):
        ta, tb, a, b = _inputs(device, shape, seed=seed)
        out = add(a, b)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        assert torch.allclose(row_major, _expected(ta, tb), rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize(
    "shape,memory_config,plan",
    [
        ((1, 2, 33600), ttnn.L1_MEMORY_CONFIG, L1_THREAD_PLAN),  # 33 tiles per cluster
        ((1, 1, 2048, 256), ttnn.L1_MEMORY_CONFIG, L1_THREAD_PLAN),  # 16
        ((1, 1, 1600, 128), ttnn.L1_MEMORY_CONFIG, THREAD_PLAN),  # 7
        ((1, 2, 33600), ttnn.DRAM_MEMORY_CONFIG, THREAD_PLAN),
    ],
    ids=["l1-33600", "l1-2048x256", "l1-1600x128", "dram-33600"],
)
def test_plan_selected_and_public_path(device, shape, memory_config, plan):
    """thread_plan_for() picks the plan for the placement and load, and the public call is right
    under it, in one session after softmax and before a tt-metal untilize."""
    ta, tb, a, b = _inputs(device, shape, memory_config=memory_config)
    _, counts, _ = split_tiles(core_set_for(device), tile_pages(shape))
    assert thread_plan_for((a, b, a), max(counts.values())) == plan
    ts, _, s, _ = _inputs(device, (1, 1, 64, 128), seed=1)
    ttnn.experimental.quasar.softmax(s, dim=-1)
    out = add(a, b)
    assert out.memory_config().buffer_type == memory_config.buffer_type
    row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
    assert torch.allclose(row_major, _expected(ta, tb), rtol=2**-7, atol=1e-6)


def test_split_readers_where_the_plan_has_harts():
    """Split readers are the default wherever 2R + W <= 6 free harts; else one reader kernel."""
    assert split_readers_for(THREAD_PLAN) and split_readers_for(L1_THREAD_PLAN)
    assert split_readers_for((2, 2, 2)) and split_readers_for((1, 4, 2))
    assert not split_readers_for((4, 4, 2))  # 4 + 4 + 2 harts
    assert not split_readers_for((1, 1, 1), split_readers=False)


@pytest.mark.parametrize("split_readers", [False, True], ids=["one_reader", "split_readers"])
@pytest.mark.parametrize("threads", [(1, 1, 1), (1, 2, 1), (2, 2, 2), (2, 4, 2)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("placement", ["dram", "l1"])
def test_every_reader_thread_ran(device, placement, threads, split_readers):
    """Both reader shapes at plans that hold either: one reader kernel reading a and b, or reader_a and reader_b
    (R threads each, each producing one ring). A reader thread that did not run leaves a ring short and sentinel
    tiles behind. 300 tiles: 9 or 10 per cluster, ragged over the NEOs."""
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    shape = (1, 3, 320, 320)
    ta, tb, a, b = _inputs(device, shape, memory_config=mem)
    out = _put(torch.full(shape, SENTINEL, dtype=torch.bfloat16), device, mem)
    # the stream's readers (L1-interleaved calls run in place by default, so the regime is pinned)
    stream = "interleaved_stream"
    spec, _, _ = create_program_artifacts(
        a,
        b,
        out,
        default_compute_kernel_config(),
        core_set=core_set_for(device),
        threads=threads,
        split_readers=split_readers,
        regime=stream,
    )
    readers = [k.unique_id for k in spec.kernels if k.unique_id.startswith("reader")]
    assert readers == (["reader_a", "reader_b"] if split_readers else ["reader"])
    _check(
        _run_into_sentinel(device, a, b, shape, mem, threads=threads, split_readers=split_readers, regime=stream),
        ta,
        tb,
    )
