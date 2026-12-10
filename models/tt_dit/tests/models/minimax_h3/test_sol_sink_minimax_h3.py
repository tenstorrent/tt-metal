# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the Sol-Attn exact sink given as token ranges."""

from __future__ import annotations

import pytest
import torch

from ....models.transformers.minimax_h3.sol_attn import SolAttnState
from ....models.transformers.minimax_h3.sol_prepass import SolGeometry, build_constants, sink_ranges
from ....pipelines.minimax_h3.pipeline_minimax_h3 import _row_runs

SCALE = 128**-0.5


def _constants(geo: SolGeometry, sink) -> dict:
    return build_constants(geo, band=1, sink_tokens=sink, force_first_block=True, scale=SCALE)


@pytest.mark.parametrize(
    ("sink", "expected"),
    [(0, ((0, 0),)), (70, ((0, 70),)), ([[0, 3], [7, 9]], ((0, 3), (7, 9))), (((5, 6),), ((5, 6),))],
)
def test_sink_ranges_normalise(sink, expected):
    assert sink_ranges(sink) == expected
    hash(sink_ranges(sink))


@pytest.mark.parametrize("dense_prefix_queries", [True, False])
@pytest.mark.parametrize("prefix", [1, 64, 70, 193])
def test_a_prefix_length_is_the_range_from_zero(prefix, dense_prefix_queries):
    geo = SolGeometry(shards=2, rows=256, logical_n=500)
    by_length = build_constants(
        geo, band=1, sink_tokens=prefix, force_first_block=True, scale=SCALE, dense_prefix_queries=dense_prefix_queries
    )
    by_range = build_constants(
        geo,
        band=1,
        sink_tokens=((0, prefix),),
        force_first_block=True,
        scale=SCALE,
        dense_prefix_queries=dense_prefix_queries,
    )
    assert by_length.keys() == by_range.keys()
    for name in by_length:
        torch.testing.assert_close(torch.as_tensor(by_length[name]), torch.as_tensor(by_range[name]), atol=0, rtol=0)


def test_a_gapped_sink_keeps_only_the_blocks_it_touches():
    geo = SolGeometry(shards=1, rows=320, logical_n=320)
    consts = _constants(geo, ((0, 70), (200, 210)))
    kept = consts["sink_row"].flatten().nonzero().flatten().tolist()
    assert kept == [0, 1, 3]


def test_a_range_ending_on_a_block_boundary_leaves_the_next_block_out():
    geo = SolGeometry(shards=1, rows=256, logical_n=256)
    consts = _constants(geo, ((0, 64),))
    assert consts["sink_row"].flatten().nonzero().flatten().tolist() == [0]


def test_a_sink_in_a_later_shard_marks_that_shards_blocks():
    geo = SolGeometry(shards=2, rows=256, logical_n=512)
    consts = _constants(geo, ((300, 301),))
    assert consts["sink_row"].flatten().nonzero().flatten().tolist() == [geo.nb_pad + 0]


def test_dense_prefix_queries_follow_the_ranges():
    geo = SolGeometry(shards=1, rows=256, logical_n=256)
    consts = _constants(geo, ((128, 129),))
    band = consts["band"][0, 0]
    valid = consts["valid_row"].flatten()
    assert torch.equal(band[2], valid)
    assert not torch.equal(band[0], valid)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([0, 1, 2, 3], ((0, 4),)),
        ([0, 1, 2, 9, 10, 20], ((0, 3), (9, 11), (20, 21))),
        ([5], ((5, 6),)),
        ([10, 9, 3, 4, 4], ((3, 5), (9, 11))),
    ],
)
def test_row_runs(rows, expected):
    assert _row_runs(torch.tensor(rows)) == expected


def _state(sink_mode: str) -> SolAttnState:
    return SolAttnState(tau=1.0, k_chunk=256, dense_prefix_queries=False, sink_mode=sink_mode)


RANGES = ((0, 10), (40, 50))


@pytest.mark.parametrize(
    ("sink_mode", "ranges", "expected"),
    [
        ("prefix", RANGES, 100),
        ("prefix", None, 100),
        ("text_audio", RANGES, RANGES),
        ("text_audio", None, 100),
    ],
)
def test_set_request_picks_the_sink(sink_mode, ranges, expected):
    state = _state(sink_mode)
    state.set_request(logical_n=500, sink_tokens=100, sink_ranges=ranges)
    assert state.sink_tokens == expected
    assert state.logical_n == 500
