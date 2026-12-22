# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the Sol-Attn exact sink given as token ranges."""

from __future__ import annotations

import pytest
import torch

from ....models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig, _clean_sink_ranges
from ....models.transformers.minimax_h3.sol_prepass import SolGeometry, build_constants, sink_ranges
from ....pipelines.minimax_h3.pipeline_minimax_h3 import _row_runs
from .common_av import sol_kwargs_from_env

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


def test_a_ragged_last_block_does_not_reach_into_the_next_shards_sink():
    # 9184 rows is 143.5 blocks: shard 0's last block holds 32 rows and ends where shard 1 starts.
    geo = SolGeometry(shards=2, rows=9184, logical_n=2 * 9184)
    consts = _constants(geo, ((9184, 9185),))
    assert consts["sink_row"].flatten().nonzero().flatten().tolist() == [geo.nb_pad]
    band = consts["band"][0, 0]
    assert not torch.equal(band[geo.nb - 1], consts["valid_row"].flatten())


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


@pytest.mark.parametrize(("raw", "expected"), [(None, True), ("1", True), ("0", False)])
def test_config_reads_whether_the_reference_media_stay_dense(monkeypatch, raw, expected):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.delenv("MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE", raising=False)
    if raw is not None:
        monkeypatch.setenv("MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE", raw)
    assert MiniMaxH3SolConfig.from_env().keep_video_reference_dense is expected


def test_config_rejects_a_non_boolean_reference_switch(monkeypatch, expect_error):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.setenv("MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE", "everything")
    with expect_error(ValueError, "MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE"):
        MiniMaxH3SolConfig.from_env()


@pytest.mark.parametrize(("raw", "expected"), [(None, False), ("0", False), ("1", True)])
def test_config_reads_the_length_tensor_switch(monkeypatch, raw, expected):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.delenv("MINIMAX_H3_SOL_LENGTH_TENSOR", raising=False)
    if raw is not None:
        monkeypatch.setenv("MINIMAX_H3_SOL_LENGTH_TENSOR", raw)
    assert MiniMaxH3SolConfig.from_env().length_tensor is expected


@pytest.mark.parametrize(("raw", "expected"), [(None, "diag"), ("diag", "diag"), ("exact", "exact")])
def test_config_reads_thresh_type(monkeypatch, raw, expected):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.delenv("MINIMAX_H3_SOL_THRESH_TYPE", raising=False)
    if raw is not None:
        monkeypatch.setenv("MINIMAX_H3_SOL_THRESH_TYPE", raw)
    assert MiniMaxH3SolConfig.from_env().thresh_type == expected


def test_config_rejects_invalid_thresh_type(monkeypatch, expect_error):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.setenv("MINIMAX_H3_SOL_THRESH_TYPE", "approx")
    with expect_error(ValueError, "MINIMAX_H3_SOL_THRESH_TYPE"):
        MiniMaxH3SolConfig.from_env()
    with expect_error(ValueError, "thresh_type"):
        MiniMaxH3SolConfig(thresh_type="approx")


@pytest.mark.parametrize(("raw", "expected"), [(None, False), ("0", False), ("1", True)])
def test_config_reads_low_precision(monkeypatch, raw, expected):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.delenv("MINIMAX_H3_SOL_LOW_PRECISION", raising=False)
    if raw is not None:
        monkeypatch.setenv("MINIMAX_H3_SOL_LOW_PRECISION", raw)
    assert MiniMaxH3SolConfig.from_env().low_precision is expected


def test_config_rejects_invalid_low_precision(monkeypatch, expect_error):
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    monkeypatch.setenv("MINIMAX_H3_SOL_LOW_PRECISION", "bf8")
    with expect_error(ValueError, "MINIMAX_H3_SOL_LOW_PRECISION"):
        MiniMaxH3SolConfig.from_env()


@pytest.mark.parametrize(
    ("sink_tokens", "ranges", "expected"),
    [
        (0, None, ()),
        (-5, None, ()),
        (70, None, ((0, 70),)),
        (0, ((0, 0), (5, 5), (10, 4)), ()),
        (0, [[0, 70], [100, 100], [300, 200], [512, 640]], ((0, 70), (512, 640))),
        (128, ((10, 20), (30, 30)), ((10, 20),)),
        (128, (), ()),
    ],
)
def test_clean_sink_ranges(sink_tokens, ranges, expected):
    cleaned = _clean_sink_ranges(sink_tokens=sink_tokens, sink_ranges=ranges)
    assert cleaned == expected
    hash(cleaned)


def test_sol_kwargs_from_env_preserves_denoise_mode(monkeypatch):
    for var in (
        "MINIMAX_H3_SOL_ATTN",
        "MINIMAX_H3_SOL_TAU",
        "MINIMAX_H3_SOL_K_CHUNK",
        "MINIMAX_H3_SOL_PREFIX",
        "MINIMAX_H3_SOL_KEEP_REFERENCE_DENSE",
        "MINIMAX_H3_SOL_LENGTH_TENSOR",
        "MINIMAX_H3_SOL_THRESH_TYPE",
        "MINIMAX_H3_SOL_LOW_PRECISION",
    ):
        monkeypatch.delenv(var, raising=False)

    assert sol_kwargs_from_env() == {}
    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "0")
    assert sol_kwargs_from_env() == {}

    monkeypatch.setenv("MINIMAX_H3_SOL_ATTN", "1")
    kwargs = sol_kwargs_from_env()
    assert kwargs == {"sol_config": MiniMaxH3SolConfig()}
    assert "dynamic_length" not in kwargs
    assert "trace_denoise" not in kwargs

    monkeypatch.setenv("MINIMAX_H3_SOL_THRESH_TYPE", "exact")
    monkeypatch.setenv("MINIMAX_H3_SOL_LOW_PRECISION", "1")
    kwargs = sol_kwargs_from_env()
    assert kwargs == {"sol_config": MiniMaxH3SolConfig(thresh_type="exact", low_precision=True)}
    assert "dynamic_length" not in kwargs
    assert "trace_denoise" not in kwargs
