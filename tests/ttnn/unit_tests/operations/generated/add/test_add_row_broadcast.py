# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""Regime `broadcast_resident_operand` of add, for a broadcast over the rows ("over_h").

1. select_regime() is pinned: one regime per broadcast value (every broadcast: test_add_broadcast.py).
2. The public call on Qwen's bias of rank 1, a row per image and the first operand as the row one, and on shapes
   that stress the walk (non-aligned, leading dims broadcast by either operand, a chunk boundary inside a cluster's
   range).
3. Every thread ran, at every plan, into a sentinel-filled output; every knob of the regime turned.
4. One device session: after softmax, before a tt-metal untilize.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL
from ttnn.operations.generated.add import add
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import (
    core_set_for,
    create_program_artifacts,
    row_broadcast_geometry,
    row_chunk_for,
    select_regime,
)

PLANS = [(1, 1, 1), (1, 2, 1), (2, 2, 2), (1, 4, 1), (2, 4, 2), (4, 4, 2)]


def _put(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _inputs(device, a_shape, b_shape, memory_config=ttnn.DRAM_MEMORY_CONFIG, seed=0):
    torch.manual_seed(seed)
    ta = torch.randn(a_shape, dtype=torch.bfloat16)
    tb = torch.randn(b_shape, dtype=torch.bfloat16)
    return ta, tb, _put(ta, device, memory_config), _put(tb, device, memory_config)


def _expected(ta, tb):
    # The op adds in a 32-bit DEST and rounds once to bfloat16.
    return (ta.float() + tb.float()).to(torch.bfloat16).float()


def _check(got, ta, tb):
    expected = _expected(ta, tb)
    assert got.shape == expected.shape, (got.shape, expected.shape)
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    # within one bfloat16 ULP
    assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def test_select_regime(expect_error):
    assert select_regime("none") == "interleaved_stream"
    for word in ("over_h", "over_w", "over_hw", "over_leading"):
        assert select_regime(word) == "broadcast_resident_operand"
    assert select_regime("number") == "number_operand"
    with expect_error(NotImplementedError, "no regime is built for broadcast"):
        select_regime("elsewhere")


def test_geometry_and_chunk():
    """The walk's geometry for a broadcast over the rows (32 clusters, C = 1)."""
    # Qwen's bias: 4 x 16 tiles, 2 per cluster -> one column of two rows per cluster
    assert row_broadcast_geometry((1, 1, 128, 512), (1, 1, 128, 512), (512,)) == (
        1,
        4,
        16,
        (1,) * 6,
        (0,) * 6,
        (0,) * 6,
    )
    assert row_chunk_for(1, 4, 16, 32, 1, 2048) == 1
    # a row per image: 8 images, 16 tiles per cluster -> 4 x 4 blocks, b read once overall
    assert row_broadcast_geometry((2, 4, 128, 512), (2, 4, 128, 512), (2, 4, 1, 512)) == (
        8,
        4,
        16,
        (1, 1, 1, 1, 1, 8),
        (0, 0, 0, 0, 0, 1),
        (0, 0, 0, 0, 0, 1),
    )
    assert row_chunk_for(8, 4, 16, 32, 1, 2048) == 4
    assert row_chunk_for(8, 4, 16, 32, 4, 2048) == 4
    # each operand broadcasts one leading dim: two groups
    assert row_broadcast_geometry((2, 3, 64, 96), (2, 1, 64, 96), (1, 3, 1, 96)) == (
        6,
        2,
        3,
        (1, 1, 1, 1, 2, 3),
        (0, 0, 0, 0, 1, 0),
        (0, 0, 0, 0, 0, 1),
    )
    # rank 5: each operand broadcasts a leading dim between two it shares: three groups
    assert row_broadcast_geometry((2, 3, 2, 32, 64), (2, 1, 2, 32, 64), (1, 3, 2, 32, 64)) == (
        12,
        1,
        2,
        (1, 1, 1, 2, 3, 2),
        (0, 0, 0, 2, 0, 1),
        (0, 0, 0, 0, 2, 1),
    )
    # no chunk of Wt = 3 deals over 4 NEOs
    assert row_chunk_for(6, 2, 3, 32, 4, 2048) is None


CASES = {
    # one of each kind
    "qwen_bias": ((1, 1, 128, 512), (512,), {"memory_config": ttnn.DRAM_MEMORY_CONFIG, "dtype": ttnn.bfloat16}),
    "row_per_image": ((2, 4, 128, 512), (2, 4, 1, 512), {}),
    "a_is_the_row": ((1, 512), (128, 512), {}),
    # the walk
    "non_aligned": ((1, 1, 17, 50), (1, 1, 1, 50), {}),
    "tall_chunks": ((1, 1, 2048, 256), (256,), {}),
    "leading_both_ways": ((2, 1, 64, 96), (1, 3, 1, 96), {}),
    "full_broadcasts_leading": ((1, 1, 64, 64), (2, 1, 1, 64), {}),
    "rank_3_row_first": ((3, 1, 70), (3, 40, 70), {}),
}


@pytest.mark.parametrize("placement", ["dram", "l1"])
@pytest.mark.parametrize("case", list(CASES))
def test_public_call(device, case, placement):
    a_shape, b_shape, kwargs = CASES[case]
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    ta, tb, a, b = _inputs(device, a_shape, b_shape, mem)
    out = add(a, b, **kwargs)
    want_mem = kwargs.get("memory_config", mem)
    assert out.memory_config().buffer_type == want_mem.buffer_type
    _check(ttnn.to_torch(out).float(), ta, tb)


def _run_into_sentinel(device, ta, tb, a, b, memory_config=ttnn.DRAM_MEMORY_CONFIG, **knobs):
    shape = torch.broadcast_shapes(ta.shape, tb.shape)
    out = _put(torch.full(shape, SENTINEL, dtype=torch.bfloat16), device, memory_config)
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    return ttnn.to_torch(out).float()


@pytest.mark.parametrize("threads", PLANS, ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize(
    "shapes",
    [((2, 4, 128, 512), (2, 4, 1, 512)), ((1, 1, 128, 512), (512,)), ((1, 512), (128, 512))],
    ids=["row_per_image", "qwen_bias", "a_is_the_row"],
)
def test_every_thread_ran(device, shapes, threads):
    ta, tb, a, b = _inputs(device, *shapes)
    _check(_run_into_sentinel(device, ta, tb, a, b, threads=threads), ta, tb)


@pytest.mark.parametrize(
    "knobs",
    [
        {"chunk_tiles": 16},  # one block of whole rows per cluster range, several images per range
        {"chunk_tiles": 2, "threads": (2, 2, 2)},  # blocks break at chunk boundaries inside a range
        {"chunk_tiles": 8, "sync_tiles": 4},
        {"chunk_tiles": 16, "sync_tiles": 8, "threads": (4, 4, 2)},  # 4 tiles per NEO row: the quantum is 4
        {"chunk_tiles": 8, "sync_tiles": 3, "threads": (2, 2, 2)},  # gcd(3, 4) = 1
        {"b_resident_slices": 1},
        {"b_resident_slices": 1, "chunk_tiles": 4, "threads": (4, 4, 2), "ring_depth_per_neo": 4},
    ],
    ids=lambda k: "-".join(f"{key}={value}" for key, value in k.items()),
)
@pytest.mark.parametrize("placement", ["dram", "l1"])
def test_knobs_turned(device, placement, knobs):
    mem = ttnn.DRAM_MEMORY_CONFIG if placement == "dram" else ttnn.L1_MEMORY_CONFIG
    ta, tb, a, b = _inputs(device, (2, 4, 128, 512), (2, 4, 1, 512), mem)
    _check(_run_into_sentinel(device, ta, tb, a, b, mem, **knobs), ta, tb)


def test_plan_falls_back_when_no_chunk_deals(device):
    """W = 96 (3 tiles; 24 tiles per cluster) cannot be dealt over 4 NEOs: the L1 plan falls back to (1, 1, 1), and the call is right."""
    ta, tb, a, b = _inputs(device, (1, 1, 8192, 96), (1, 1, 1, 96), ttnn.L1_MEMORY_CONFIG)
    out = _put(torch.zeros(1, 1, 8192, 96, dtype=torch.bfloat16), device, ttnn.L1_MEMORY_CONFIG)
    spec, _, _ = create_program_artifacts(a, b, out, default_compute_kernel_config(), core_set=core_set_for(device))
    # (1, 1, 1) with split readers: reader_a and reader_b, one thread each, then the NEO and the writer
    assert [(k.unique_id, k.num_threads) for k in spec.kernels] == [
        ("reader_a", 1),
        ("reader_b", 1),
        ("compute", 1),
        ("writer", 1),
    ]
    _check(ttnn.to_torch(add(a, b)).float(), ta, tb)


def test_device_session_after_and_before_tt_metal_programs(device):
    """An implicit-sync tt-metal program (softmax) before the row broadcast, and an untagged one (the untilize of
    to_layout) after it, in one device session; then the row broadcast once more, with the first operand as the
    row operand."""
    torch.manual_seed(1)
    ts = torch.randn(1, 1, 64, 128, dtype=torch.bfloat16)
    soft = ttnn.to_torch(ttnn.experimental.quasar.softmax(_put(ts, device), dim=-1)).float()
    assert torch.allclose(soft, torch.softmax(ts.float(), dim=-1), atol=2e-2)
    for seed, (a_shape, b_shape) in enumerate([((2, 4, 128, 512), (2, 4, 1, 512)), ((1, 512), (128, 512))]):
        ta, tb, a, b = _inputs(device, a_shape, b_shape, seed=seed)
        out = add(a, b)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        assert torch.allclose(row_major, _expected(ta, tb), rtol=2**-7, atol=1e-6)
