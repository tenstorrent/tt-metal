# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Two operands placed differently, and where the result is then allocated.

1. Every pair of the five placements (DRAM, L1 interleaved, L1 height / width / block sharded) with b placed apart
   from a, on a shape of 128 tiles: the sum, and the result in its default placement (like a; like b where b is
   sharded beside an interleaved-DRAM a, or both are sharded and b's grid has more cores). Where the call runs in
   place, a sharded operand whose spec is the shard group's is borrowed (zero copy), not read through its accessor.
2. Broadcasts with the smaller operand placed apart (over_h, over_w, over_hw, over_leading), b sharded beside an
   interleaved a among them: the result's shard shape scaled from b's.
3. One device session: a tt-metal program before, a tt-metal untilize after.
4. Where the tensors outside the shard group move few tiles per cluster, the call runs in place and streams them in
   one explicit-sync batch (IN_PLACE_BATCH_STREAM): Llama's call, b height-sharded beside a DRAM a, a caller's tensor
   sharded like b, float32, a number b, and the case past BATCH_STREAM_MAX_TILES that streams over the grid instead;
   in one device session after another program and before a tt-metal untilize.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import memory_config_for, put
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add_program_artifacts import (
    batched_streams,
    core_set_for,
    select_regime,
    shard_group,
)

WORDS = ("DRAM", "L1", "height", "width", "block")


def _put(t, device, word, dtype=ttnn.bfloat16):
    return put(t, device, dtype, word)


def _default_placement(a, b):
    """The memory config of the result of a and b of one shape, with neither `memory_config` nor `output_tensor`:
    a's; b's where b is sharded beside an interleaved-DRAM a, or both are sharded and b's grid has more cores."""
    am, bm = a.memory_config(), b.memory_config()
    if bm.is_sharded() and not am.is_sharded() and am.buffer_type == ttnn.BufferType.DRAM:
        return bm
    if bm.is_sharded() and am.is_sharded() and bm.shard_spec.num_cores() > am.shard_spec.num_cores():
        return bm
    return am


def _close(out, ta, tb, dtype):
    got = ttnn.to_torch(out).float()
    if dtype == ttnn.float32:
        assert torch.equal(got, ta.float() + tb.float()), (got - (ta + tb)).abs().max()
    else:
        expected = (ta.float() + tb.float()).to(torch.bfloat16).float()
        assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


PAIRS = [(x, y) for x in WORDS for y in WORDS if x != y]


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("a_word,b_word", PAIRS, ids=[f"a{x}-b{y}" for x, y in PAIRS])
def test_every_pair(device, a_word, b_word, dtype, record_property):
    shape = (1, 1, 256, 512)  # 8 x 16 tiles
    torch.manual_seed(13)
    ta, tb = torch.randn(shape), torch.randn(shape)
    if dtype == ttnn.bfloat16:
        ta, tb = ta.to(torch.bfloat16), tb.to(torch.bfloat16)
    a, b = _put(ta, device, a_word, dtype), _put(tb, device, b_word, dtype)
    out = add(a, b)
    assert out.memory_config() == _default_placement(a, b)
    _close(out, ta, tb, dtype)
    regime = select_regime("none", (a, b, out), core_set_for(device))
    record_property("regime", regime)
    if regime == "sharded_in_place":
        group = shard_group(a, b, out)
        # every tensor of the call whose memory config is the group's is borrowed: no NoC read of a local shard
        for name, t in (("a", a), ("b", b), ("out", out)):
            if t.memory_config() == group.memory_config:
                assert name in group.borrowed, (name, group.borrowed)
        record_property("borrowed", ",".join(group.borrowed))


BROADCASTS = {
    # (a shape, a placement, b shape, b placement)
    "over_h-b_width-a_dram": ((2, 4, 128, 512), "DRAM", (2, 4, 1, 512), "width"),  # result like b, scaled
    "over_h-b_height-a_l1": ((1, 1, 256, 256), "L1", (1, 1, 1, 256), "height"),
    "over_w-a_height-b_dram": ((1, 1, 256, 256), "height", (1, 1, 256, 1), "DRAM"),
    "over_w-a_block-b_width": ((1, 1, 256, 256), "block", (1, 1, 256, 1), "width"),
    "over_hw-b_height-a_dram": ((1, 1, 128, 256), "DRAM", (1, 1, 1, 1), "height"),
    "over_leading-a_l1-b_dram": ((4, 8, 32, 64), "L1", (32, 64), "DRAM"),
    "a_smaller-a_width-b_dram": ((1, 1, 1, 512), "width", (1, 1, 128, 512), "DRAM"),
}


@pytest.mark.parametrize("case", list(BROADCASTS))
def test_broadcast_placed_apart(device, case):
    a_shape, a_word, b_shape, b_word = BROADCASTS[case]
    torch.manual_seed(7)
    ta, tb = torch.randn(a_shape, dtype=torch.bfloat16), torch.randn(b_shape, dtype=torch.bfloat16)
    a, b = _put(ta, device, a_word), _put(tb, device, b_word)
    out = add(a, b)
    assert list(out.shape) == list(torch.broadcast_shapes(a_shape, b_shape))
    _close(out, ta, tb, ttnn.bfloat16)
    am, bm, om = a.memory_config(), b.memory_config(), out.memory_config()
    like = b if (bm.is_sharded() and not am.is_sharded() and am.buffer_type == ttnn.BufferType.DRAM) else None
    if bm.is_sharded() and am.is_sharded() and bm.shard_spec.num_cores() > am.shard_spec.num_cores():
        like = b
    like = like or a
    lm = like.memory_config()
    assert om.memory_layout == lm.memory_layout and om.buffer_type == lm.buffer_type
    if lm.is_sharded():
        assert om.shard_spec.grid == lm.shard_spec.grid


def test_device_session_after_and_before_tt_metal_programs(device):
    """softmax before; each of: a DRAM + b width-sharded (result borrowed like b), a height + b DRAM (a borrowed,
    b streamed), a L1 + b block (b's shard on its own grid), each followed by a tt-metal untilize."""
    ts = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
    ttnn.experimental.quasar.softmax(_put(ts, device, "DRAM"), dim=-1)
    shape = (1, 1, 256, 256)
    for a_word, b_word in (("DRAM", "width"), ("height", "DRAM"), ("L1", "block")):
        ta, tb = torch.randn(shape, dtype=torch.bfloat16), torch.randn(shape, dtype=torch.bfloat16)
        out = add(_put(ta, device, a_word), _put(tb, device, b_word))
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        expected = (ta.float() + tb.float()).to(torch.bfloat16).float()
        assert torch.allclose(row_major, expected, rtol=2**-7, atol=1e-6)


# (shape, a placement, b placement or None for a number, memory_config word, output_tensor word, dtype,
#  regime, borrowed, batched)
# An operand read from DRAM beside the shards: the stream regime, not the shard grid (IN_PLACE_DRAM_STREAMS). The
# group is still found: `borrowed` is what it would borrow.
BATCHED = {
    "llama": ((1, 1, 32, 2048), "DRAM", "width", "DRAM", None, ttnn.bfloat16, "interleaved_stream", ("b",), ()),
    "b_height-a_dram": (
        (1, 1, 64, 256),
        "DRAM",
        "height",
        None,
        None,
        ttnn.bfloat16,
        "interleaved_stream",
        ("out", "b"),
        (),
    ),
    "b_height-a_dram-fp32": (
        (1, 1, 64, 256),
        "DRAM",
        "height",
        None,
        None,
        ttnn.float32,
        "interleaved_stream",
        ("out", "b"),
        (),
    ),
    "into_given_like_b": (
        (1, 1, 64, 256),
        "DRAM",
        "height",
        None,
        "height",
        ttnn.bfloat16,
        "interleaved_stream",
        ("out", "b"),
        (),
    ),
    "pair_into_dram": (
        (1, 1, 64, 256),
        "height",
        "height",
        "DRAM",
        None,
        ttnn.bfloat16,
        "sharded_in_place",
        ("a", "b"),
        ("out",),
    ),
    "number_into_dram": (
        (1, 1, 64, 256),
        "height",
        None,
        "DRAM",
        None,
        ttnn.bfloat16,
        "sharded_in_place",
        ("a",),
        ("out",),
    ),
    # a and out streamed: 16 tiles per cluster, past BATCH_STREAM_MAX_TILES: over the grid
    "b_height-a_l1": ((1, 1, 64, 256), "L1", "height", None, None, ttnn.bfloat16, "interleaved_stream", None, ()),
}


def _batched_call(device, case, seed=15):
    shape, a_word, b_word, mc_word, out_word, dtype, *_ = BATCHED[case]
    torch.manual_seed(seed)
    ta = torch.randn(shape)
    tb = torch.randn(shape) if b_word else torch.tensor(0.75)
    if dtype == ttnn.bfloat16:
        ta, tb = ta.to(torch.bfloat16), tb.to(torch.bfloat16)
    a = _put(ta, device, a_word, dtype)
    b = _put(tb, device, b_word, dtype) if b_word else 0.75
    mc = memory_config_for(device, shape, mc_word) if mc_word else None
    given = _put(torch.zeros(shape), device, out_word, dtype) if out_word else None
    if given is not None and out_word == "height":
        assert given.memory_config() == b.memory_config()  # a caller's tensor sharded exactly like b
    out = add(a, b, memory_config=mc, output_tensor=given)
    if given is not None:
        assert out is given
    return a, b, out, ta, tb


@pytest.mark.parametrize("case", list(BATCHED))
def test_batched_stream(device, case):
    *_, dtype, regime, borrowed, batched = BATCHED[case]
    a, b, out, ta, tb = _batched_call(device, case)
    _close(out, ta, tb, dtype)
    assert select_regime("none" if not isinstance(b, float) else "number", (a, b, out), core_set_for(device)) == regime
    group = shard_group(a, b, out)
    if borrowed is not None:
        assert group.borrowed == borrowed, group.borrowed
    if regime == "sharded_in_place":
        assert batched_streams(group) == batched


def test_batched_stream_session_after_and_before_tt_metal_programs(device):
    """The explicit-sync batch kernels (user transaction id 0, handed back) between a tt-metal softmax and a
    tt-metal untilize of each result, in one device session."""
    ts = torch.randn((1, 1, 64, 128), dtype=torch.bfloat16)
    ttnn.experimental.quasar.softmax(_put(ts, device, "DRAM"), dim=-1)
    for case in ("llama", "b_height-a_dram", "pair_into_dram", "number_into_dram"):
        _, _, out, ta, tb = _batched_call(device, case, seed=16)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        expected = (ta.float() + tb.float()).to(torch.bfloat16).float()
        assert torch.allclose(row_major, expected, rtol=2**-7, atol=1e-6)
