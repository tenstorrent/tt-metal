# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0

"""The writer's bound on the transfers in flight (WRITE_INFLIGHT).

Under implicit sync the writer's DRAM writes are acknowledged once they leave L1, so a long call keeps an
unbounded number of them waiting at the DRAM NIUs. With write_inflight Q > 0 the writer owns cb_out_tiles
explicitly and drains it in groups on the user transaction ids 0 .. Q-1, waiting for group k - Q to land before
it issues group k.

1. The rule: Q = WRITE_INFLIGHT where a writer hart serves one NEO or drains groups; implicit sync elsewhere.
2. Every thread ran, into a sentinel-filled output, at Q = 0, 1, 4, 8, on the stream (one NEO per writer hart and
   two, single entries and groups with a ragged tail, clusters with no tile) and on the broadcast walk.
3. One device session: the explicit drain after softmax and before a tt-metal untilize.
"""

import pytest
import torch

import ttnn
from tests.ttnn.unit_tests.operations.generated.add.add_test_utils import SENTINEL
from ttnn.operations.generated.add.add import _dispatch, default_compute_kernel_config
from ttnn.operations.generated.add.add_program_artifacts import WRITE_INFLIGHT, core_set_for, writer_inflight


def _put(t, device, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config)


def _inputs(device, a_shape, b_shape, seed=0, memory_config=ttnn.DRAM_MEMORY_CONFIG):
    torch.manual_seed(seed)
    ta = torch.randn(a_shape, dtype=torch.bfloat16)
    tb = torch.randn(b_shape, dtype=torch.bfloat16)
    return ta, tb, _put(ta, device, memory_config), _put(tb, device, memory_config)


def _run(device, a, b, shape, memory_config=ttnn.DRAM_MEMORY_CONFIG, **knobs):
    out = _put(torch.full(shape, SENTINEL, dtype=torch.bfloat16), device, memory_config)
    _dispatch(a, b, out, default_compute_kernel_config(), core_set_for(device), **knobs)
    return out


def _check(got, ta, tb):
    assert not (got == SENTINEL).any(), f"{int((got == SENTINEL).sum())} elements were never written"
    expected = (ta.float() + tb.float()).to(torch.bfloat16).float()
    assert got.shape == expected.shape, (got.shape, expected.shape)
    # within one bfloat16 ULP
    assert torch.allclose(got, expected, rtol=2**-7, atol=1e-6), (got - expected).abs().max()


def test_rule(expect_error):
    assert WRITE_INFLIGHT == 8
    assert writer_inflight((1, 1, 1), 1) == WRITE_INFLIGHT  # one NEO per writer hart
    assert writer_inflight((2, 2, 2), 1) == WRITE_INFLIGHT
    assert writer_inflight((2, 4, 2), 4) == WRITE_INFLIGHT  # two NEOs a hart, groups of the handshake quantum
    assert writer_inflight((2, 4, 2), 1) == 0  # two NEOs a hart, single entries: implicit sync is faster
    assert writer_inflight((4, 4, 2), 1, write_inflight=4) == 4
    with expect_error(ValueError, "add: write_inflight must be in 0 .. 8"):
        writer_inflight((1, 1, 1), 1, write_inflight=9)


# (1, 2, 33600): 1050 tiles, 33 or 32 a cluster, ragged over the NEOs and over groups of 4;
# (17, 64): 2 tiles, clusters with none
STREAM_SHAPES = [(1, 2, 33600), (17, 64)]


@pytest.mark.parametrize("write_inflight", [0, 1, 4, 8], ids=lambda q: f"Q{q}")
@pytest.mark.parametrize(
    "threads,sync_tiles",
    [((1, 1, 1), 1), ((1, 1, 1), 4), ((1, 2, 1), 3), ((2, 4, 2), 1), ((2, 4, 2), 4), ((4, 4, 2), 8)],
    ids=lambda v: "R%dC%dW%d" % v if isinstance(v, tuple) else f"sync{v}",
)
@pytest.mark.parametrize("shape", STREAM_SHAPES, ids=lambda s: "x".join(map(str, s)))
def test_stream_every_thread_ran(device, shape, threads, sync_tiles, write_inflight):
    ta, tb, a, b = _inputs(device, shape, shape)
    out = _run(
        device,
        a,
        b,
        shape,
        regime="interleaved_stream",
        threads=threads,
        sync_tiles=sync_tiles,
        write_inflight=write_inflight,
    )
    _check(ttnn.to_torch(out).float(), ta, tb)


def test_stream_into_l1(device):
    shape = (1, 2, 33600)
    ta, tb, a, b = _inputs(device, shape, shape, memory_config=ttnn.L1_MEMORY_CONFIG)
    out = _run(
        device,
        a,
        b,
        shape,
        ttnn.L1_MEMORY_CONFIG,
        regime="interleaved_stream",
        threads=(2, 4, 2),
        sync_tiles=4,
        write_inflight=8,
    )
    _check(ttnn.to_torch(out).float(), ta, tb)


ROLE_PAIRS = {
    "full_col": ((2, 4, 128, 512), (2, 4, 128, 1)),
    "col_row": ((2, 4, 128, 1), (1, 4, 1, 512)),
    "full_full": ((2, 4, 128, 512), (4, 128, 512)),
}


@pytest.mark.parametrize("write_inflight", [0, 2, 8], ids=lambda q: f"Q{q}")
@pytest.mark.parametrize("threads", [(1, 1, 1), (2, 2, 2), (2, 4, 2)], ids=lambda p: "R%dC%dW%d" % p)
@pytest.mark.parametrize("pair", list(ROLE_PAIRS))
def test_broadcast_every_thread_ran(device, pair, threads, write_inflight):
    a_shape, b_shape = ROLE_PAIRS[pair]
    shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
    ta, tb, a, b = _inputs(device, a_shape, b_shape)
    out = _run(device, a, b, shape, threads=threads, write_inflight=write_inflight)
    _check(ttnn.to_torch(out).float(), ta, tb)


def test_device_session_after_and_before_tt_metal_programs(device):
    """The explicit drain (its trid and its ring counters handed back) after an implicit-sync tt-metal program
    (softmax) and before an untagged one (the untilize of to_layout), in one device session; then once more."""
    ts, _, s, _ = _inputs(device, (1, 1, 64, 128), (1, 1, 64, 128), seed=1)
    soft = ttnn.to_torch(ttnn.experimental.quasar.softmax(s, dim=-1)).float()
    assert torch.allclose(soft, torch.softmax(ts.float(), dim=-1), atol=2e-2)

    calls = [
        ((1, 3, 320, 320), (1, 3, 320, 320), {"regime": "interleaved_stream", "threads": (1, 1, 1)}),
        ((1, 2, 33600), (1, 2, 33600), {"regime": "interleaved_stream", "threads": (2, 4, 2), "sync_tiles": 4}),
        ((2, 4, 128, 512), (2, 4, 128, 1), {"threads": (1, 1, 1)}),
        ((1, 3, 320, 320), (1, 3, 320, 320), {"regime": "interleaved_stream", "threads": (1, 1, 1)}),
    ]
    for seed, (a_shape, b_shape, knobs) in enumerate(calls):
        shape = tuple(torch.broadcast_shapes(a_shape, b_shape))
        ta, tb, a, b = _inputs(device, a_shape, b_shape, seed=seed)
        out = _run(device, a, b, shape, write_inflight=WRITE_INFLIGHT, **knobs)
        row_major = ttnn.to_torch(ttnn.from_device(ttnn.to_layout(out, ttnn.ROW_MAJOR_LAYOUT))).float()
        _check(row_major, ta, tb)
