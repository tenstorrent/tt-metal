# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Height-, width- and block-sharded operands: regime `sharded_in_place` (add_program_artifacts.py).

1. Regime selection: the shard group (the tensors of a, b, out sharded alike) is borrowed in place; a tensor
   outside it is streamed through its accessor; shards that do not fit one ring, or specs that differ, run the
   accessor regimes.
2. Every thread ran: borrowed and streamed rings at several plans, into a sentinel-filled output. A NEO that did
   not run leaves its slots of a borrowed output shard holding the sentinel; a streamed ring short of entries
   leaves pages unwritten.
3. The public call places the result where the first operand is, or where `memory_config` says (sharded like a,
   like b where b's grid has more cores, the shard shape scaled where the operand is the smaller one).
4. One device session: a tt-metal program before, an untagged tt-metal program (to_layout) after.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL, memory_config_for, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    core_set_for,
    dram_streamed,
    create_program_artifacts,
    in_place_pays,
    select_regime,
    shard_group,
    sharded_thread_plan,
)


def _put(t, device, word):
    return put(t, device, ttnn.bfloat16, word)


def _inputs(device, a_shape, b_shape, a_word, b_word=None, seed=0):
    torch.manual_seed(seed)
    ta = torch.randn(a_shape, dtype=torch.bfloat16)
    tb = torch.randn(b_shape, dtype=torch.bfloat16)
    return ta, tb, _put(ta, device, a_word), _put(tb, device, b_word or a_word)


def _expected(ta, tb):
    return (ta.float() + tb.float()).to(torch.bfloat16).float()


def _check(got, ta, tb):
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    expected = _expected(ta, tb)
    assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def _sentinel(device, shape, word):
    return _put(torch.full(shape, SENTINEL, dtype=torch.bfloat16), device, word)


# (shape, operands' placement, result's placement, borrowed rings)
PLACEMENTS = {
    "height": ((1, 1, 2048, 256), "height", "height", ("out", "a", "b")),  # 16 tiles per shard, 32 cores
    "width": ((1, 1, 2048, 256), "width", "width", ("out", "a", "b")),  # 64 per shard, 8 cores
    "height-into-dram": ((1, 1, 2048, 256), "height", "DRAM", ("a", "b")),  # out streamed
    "width-into-l1": ((1, 1, 128, 2048), "width", "L1", ("a", "b")),  # 8 per shard
    "l1-into-width": ((1, 1, 128, 512), "L1", "width", ("out",)),  # operands streamed
    "dram-into-height": ((1, 1, 512, 128), "DRAM", "height", ("out",)),
    # block shards (16 tiles per shard on an 8 x 4 grid), all borrowed and both hybrids
    "block": ((1, 1, 2048, 256), "block", "block", ("out", "a", "b")),
    "block-into-l1": ((1, 1, 2048, 256), "block", "L1", ("a", "b")),  # out streamed
    "dram-into-block": ((1, 1, 2048, 256), "DRAM", "block", ("out",)),  # operands streamed
}


@pytest.mark.parametrize("case", list(PLACEMENTS))
def test_shard_group(device, case):
    shape, ops, res, borrowed = PLACEMENTS[case]
    _, _, a, b = _inputs(device, shape, shape, ops)
    out = _sentinel(device, shape, res)
    group = shard_group(a, b, out)
    assert group is not None and group.borrowed == borrowed
    # operands streamed from DRAM go to the stream regime (IN_PLACE_DRAM_STREAMS)
    expected = "interleaved_stream" if dram_streamed(group, (a, b, out)) else "sharded_in_place"
    assert select_regime("none", (a, b, out)) == expected
    assert select_regime("over_h", (a, b, out)) == "broadcast_resident_operand"


def test_accessor_regimes_where_no_ring_can_be_borrowed(device):
    """Specs that differ (a height-, b width-sharded, out interleaved: one tensor per group, so the out-first
    rule picks none, then a), a shard over the ring cap, nothing sharded."""
    shape = (1, 1, 64, 256)
    _, _, a, _ = _inputs(device, shape, shape, "height")
    _, _, _, b = _inputs(device, shape, shape, "width")
    out = _sentinel(device, shape, "height")
    assert shard_group(a, b, out).borrowed == ("out", "a")  # b streamed: a whole-shard grid
    big = (1, 1, 32, 32 * 600)  # 600 tiles on one core when height-sharded: over one ring
    _, _, a, b = _inputs(device, big, big, "height")
    assert shard_group(a, b, _sentinel(device, big, "height")) is None
    _, _, a, b = _inputs(device, shape, shape, "L1")
    assert select_regime("none", (a, b, _sentinel(device, shape, "DRAM"))) == "interleaved_stream"


def test_mixed_specs_run(device):
    """a height-sharded, b width-sharded, out height-sharded: a and out borrowed, b streamed by its accessor."""
    shape = (1, 1, 64, 256)
    ta, _, a, _ = _inputs(device, shape, shape, "height", seed=1)
    _, tb, _, b = _inputs(device, shape, shape, "width", seed=2)
    out = _sentinel(device, shape, "height")
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device))
    _check(ttnn.to_torch(out).float(), ta, tb)


@pytest.mark.parametrize("lead", [None, "out", "a", "b"])
def test_three_shard_layouts(device, lead):
    """Three shard layouts in one call: a height- (2 clusters x 8 tiles), b width- (8 x 2), out
    block-sharded (16 x 1), each its own config. The tie goes to the config of least tie_cost (b's: its busiest
    thread's 2 tiles count as MIN_TILES_PER_NEO, like out's 1, on half the clusters); every grid gives the sum."""
    shape = (1, 1, 64, 256)
    ta, _, a, _ = _inputs(device, shape, shape, "height", seed=1)
    _, tb, _, b = _inputs(device, shape, shape, "width", seed=2)
    out = _sentinel(device, shape, "block")
    group = shard_group(a, b, out, lead=lead)
    assert group.borrowed == ((lead or "b"),)
    knobs = {} if lead is None else {"regime": "sharded_in_place", "shard_lead": lead}
    if lead is None:
        assert select_regime("none", (a, b, out), core_set_for(device)) == "sharded_in_place"
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    _check(ttnn.to_torch(out).float(), ta, tb)


def test_sharded_thread_plan():
    assert sharded_thread_plan(16) == (2, 4, 2)
    assert sharded_thread_plan(8) == (1, 1, 1)  # below MIN_TILES_PER_NEO per NEO
    assert sharded_thread_plan(14) == (2, 2, 2)  # a borrowed ring deals evenly: C divides the shard
    assert sharded_thread_plan(263) == (1, 1, 1)
    assert sharded_thread_plan(6, threads=(1, 4, 1)) == (1, 2, 1)
    # SFPU_MIN_TILES_PER_NEO: the vector unit's add takes a NEO per tile, halved to a divisor
    assert sharded_thread_plan(8, vector_add=True) == (2, 4, 2)
    assert sharded_thread_plan(4, vector_add=True) == (2, 4, 2)
    assert sharded_thread_plan(2, vector_add=True) == (2, 2, 2)
    assert sharded_thread_plan(1, vector_add=True) == (1, 1, 1)
    assert sharded_thread_plan(13, vector_add=True) == (1, 1, 1)


@pytest.mark.parametrize(
    "shape,ops,res,pays",
    [
        ((1, 1, 2048, 256), "height", "height", True),  # 16 tiles on each of 32 clusters
        ((1, 1, 2048, 256), "width", "width", True),  # 64 on 8: a NEO's 16 against 16 per cluster spread
        ((1, 1, 64, 2048), "height", "height", True),  # 64 on 2: 16 per NEO against 4 spread (ratio 4)
        ((1, 1, 32, 4096), "height", "height", False),  # 128 on 1: 32 per NEO against 4 spread (ratio 8)
        ((1, 2, 8400), "height", "height", False),  # 263 on 1, C = 1
        ((1, 1, 32, 2048), "height", "DRAM", False),  # 64 on 1, two writer harts stream 32 each against 2
    ],
)
def test_in_place_pays(device, shape, ops, res, pays):
    """The predicate IN_PLACE_MAX_LOAD_RATIO, and never in place on a shard grid outside the call's core set (the
    cores `sub_core_grids` or `sub_device_id` allow)."""
    _, _, a, b = _inputs(device, shape, shape, ops)
    out = _sentinel(device, shape, res)
    group = shard_group(a, b, out)
    core_set = core_set_for(device)
    assert in_place_pays(group, core_set) == pays
    # IN_PLACE_ZERO_COPY: every tensor borrowed and a bare FPU add -> in place whatever the load ratio;
    # with an activation the ratio decides as before.
    borrowed = res != "DRAM"
    assert in_place_pays(group, core_set, fpu_only=True) == (pays or borrowed)
    expected = "sharded_in_place" if pays or borrowed else "interleaved_stream"
    assert select_regime("none", (a, b, out), core_set) == expected
    assert select_regime("none", (a, b, out), core_set, activations=(("gelu",), (), ())) == (
        "sharded_in_place" if pays else "interleaved_stream"
    )
    one = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(1, 1), ttnn.CoreCoord(1, 1))})
    assert not in_place_pays(group, one)
    assert not in_place_pays(group, one, fpu_only=True)


@pytest.mark.parametrize(
    "threads", [(1, 1, 1), (1, 2, 1), (1, 4, 1), (2, 4, 2), (4, 4, 2)], ids=lambda p: "R%dC%dW%d" % p
)
@pytest.mark.parametrize("case", list(PLACEMENTS))
def test_every_thread_ran(device, case, threads):
    shape, ops, res, _ = PLACEMENTS[case]
    ta, tb, a, b = _inputs(device, shape, shape, ops)
    out = _sentinel(device, shape, res)
    spec, _, _ = create_program_artifacts(
        a, b, out, default_compute_kernel_config(), core_set=core_set_for(device), threads=threads
    )
    compute = next(k for k in spec.kernels if k.unique_id == "compute")
    assert compute.num_threads == sharded_thread_plan(shard_group(a, b, out).tiles, threads)[1] == threads[1]
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), threads=threads)
    _check(ttnn.to_torch(out).float(), ta, tb)


@pytest.mark.parametrize(
    "a_shape,b_shape,sharding,expected",
    [
        ((1, 1, 64, 128), (1, 1, 64, 128), "height", "a"),
        ((1, 1, 64, 128), (1, 1, 64, 128), "width", "a"),
        ((1, 1, 17, 50), (1, 1, 17, 50), "width", "a"),
        ((1, 1, 64, 128), (1, 1, 64, 128), "block", "a"),  # all borrowed on a 4 x 2 block grid
        ((1, 1, 256, 256), (1, 1, 1, 256), "block", "a"),  # a block-sharded beside a row: like a
        ((2, 4, 128, 512), (2, 4, 1, 512), "height", "a"),  # a: 32 cores, b: 8
        ((1, 512), (128, 512), "height", "b"),  # b's grid has more cores (4 against 1)
        ((1, 512), (128, 512), "width", "a scaled"),  # equal grids: like a, shard [32, 32] -> [128, 32]
    ],
)
def test_public_call_placement(device, a_shape, b_shape, sharding, expected):
    """The result of sharded operands is allocated where the first operand is (like b where b's grid has more
    cores), in one session after softmax and before a tt-metal untilize."""
    ts = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
    ttnn.experimental.quasar.softmax(_put(ts, device, "DRAM"), dim=-1)
    ta, tb, a, b = _inputs(device, a_shape, b_shape, sharding)
    out = add(a, b)
    mc = out.memory_config()
    if expected == "a":
        assert mc == a.memory_config()
    elif expected == "b":
        assert mc == b.memory_config()
    else:
        sa = a.memory_config().shard_spec
        assert mc.memory_layout == a.memory_config().memory_layout
        assert mc.shard_spec.grid == sa.grid and list(mc.shard_spec.shape) == [128, sa.shape[1]]
    row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
    assert torch.allclose(row_major, _expected(ta, tb), rtol=2**-7, atol=1e-6)


def test_device_session_after_and_before_tt_metal_programs(device):
    """Every protocol of the regime in one session: softmax before, to_layout (an untagged untilize) after each
    of all-borrowed, operands borrowed into DRAM (implicit-sync writer), operands streamed into a borrowed
    result (implicit-sync readers), then an interleaved add after them."""
    ts = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
    ttnn.experimental.quasar.softmax(_put(ts, device, "DRAM"), dim=-1)
    shape = (1, 1, 256, 256)
    width = memory_config_for(device, shape, "width")
    for ops, memory_config in (("height", None), ("height", ttnn.DRAM_MEMORY_CONFIG), ("DRAM", width)):
        ta, tb, a, b = _inputs(device, shape, shape, ops)
        out = add(a, b, memory_config=memory_config)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        assert torch.allclose(row_major, _expected(ta, tb), rtol=2**-7, atol=1e-6)
    ta, tb, a, b = _inputs(device, shape, shape, "L1")
    assert torch.allclose(ttnn.to_torch(add(a, b)).float(), _expected(ta, tb), rtol=2**-7, atol=1e-6)


@pytest.mark.parametrize(
    "shape,ops,res,borrowed",
    [
        ((1, 1, 64, 128), "block", "L1", ("a", "b")),
        ((1, 1, 64, 128), "DRAM", "block", ("out",)),
        ((1, 1, 256, 256), "block", "height", ("a", "b")),  # the result's own spec, streamed by its accessor
        ((1, 1, 256, 256), "height", "block", ("a", "b")),
        ((1, 1, 64, 256), "L1", "height", ("out",)),
        ((1, 2, 33600), "block", "block", ("out", "a", "b")),  # 150 tiles on each of 7 clusters
    ],
)
def test_result_placed_as_memory_config(device, shape, ops, res, borrowed):
    """The result is allocated exactly as `memory_config` says (layout, shard shape, cores,
    orientation), whatever the operands' placement; the tensors sharded alike are borrowed, the rest streamed."""
    ta, tb, a, b = _inputs(device, shape, shape, ops)
    mc = memory_config_for(device, shape, res)
    group = shard_group(a, b, _sentinel(device, shape, res))
    assert group is not None and group.borrowed == borrowed
    out = add(a, b, memory_config=mc)
    assert out.memory_config() == mc
    _check(ttnn.to_torch(out).float(), ta, tb)


# IN_PLACE_ZERO_COPY: an all-borrowed group whose add is the FPU's alone runs in place past the load ratio;
# a call with an activation keeps the ratio. IN_PLACE_ZERO_COPY_SFPU: float32 (the vector unit's add) too
# runs in place past the ratio where its plan has several NEOs; a shard of a prime number of tiles (C = 1) keeps the
# ratio. The public call's value and placement.
ZERO_COPY = [
    ((1, 1, 64, 256), "height", ttnn.bfloat16, None, "sharded_in_place"),  # 8 on 2: ratio 8
    ((1, 2, 400), "height", ttnn.bfloat16, None, "sharded_in_place"),  # 13 on 1, ragged rows
    ((1, 1, 400, 128), "width", ttnn.bfloat16, None, "sharded_in_place"),  # 13 on 4, C = 1
    ((1, 1, 32, 4096), "height", ttnn.bfloat16, None, "sharded_in_place"),  # 128 on 1, C = 4
    ((1, 1, 64, 256), "height", ttnn.float32, None, "sharded_in_place"),  # the vector unit's add, 8 on 2: C = 4
    ((1, 1, 32, 4096), "height", ttnn.float32, None, "sharded_in_place"),  # 128 on 1: C = 4
    ((1, 2, 400), "height", ttnn.float32, None, "interleaved_stream"),  # 13 on 1: C = 1 keeps the ratio
    ((1, 1, 64, 256), "height", ttnn.bfloat16, "relu", "interleaved_stream"),  # an activation
]


@pytest.mark.parametrize("shape,word,dtype,act,regime", ZERO_COPY)
def test_zero_copy_in_place(device, shape, word, dtype, act, regime):
    torch.manual_seed(0)
    ta, tb = torch.randn(shape).to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32), torch.randn(shape)
    tb = tb.to(ta.dtype)
    mc = memory_config_for(device, shape, word)
    a, b = (ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc) for t in (ta, tb))
    out = ttnn.from_torch(
        torch.full(shape, SENTINEL), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=mc
    )
    acts = (("relu",) if act else (), (), ())
    assert select_regime("none", (a, b, out), core_set_for(device), activations=acts) == regime
    kwargs = {"activations": [ttnn.UnaryOpType.RELU]} if act else {}
    got = add(a, b, **kwargs)
    assert got.memory_config() == mc  # like a
    expected = ta.double() + tb.double()
    if act:
        expected = expected.clamp(min=0)
    got = ttnn.to_torch(got).double()
    if dtype == ttnn.float32:
        assert torch.equal(got, expected.float().double())
    else:
        torch.testing.assert_close(got, expected.to(torch.bfloat16).double(), rtol=2**-7, atol=2**-7)
