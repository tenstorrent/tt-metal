# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.attention import times_ns


def test_resumed() -> None:
    # 160 queries: 2 waves, five Q tiles. At TP2 the 320 queries still read all picks.
    base = times_ns(5120, 131072)
    split = times_ns(5120, 131072, tp=2)
    assert base == pytest.approx({"sdpa": 354937.5, "ring_indexer_score": 587939.2})
    assert split["sdpa"] == 709875
    assert split["ring_indexer_score"] == base["ring_indexer_score"]
    assert times_ns(5120, 131072, tp=1, cut=8)["ring_indexer_score"] == pytest.approx(1005878.4)


@pytest.mark.parametrize("prefix,wd6_us", [(131072, 857), (1024000, 5239)])
def test_packed(prefix: int, wd6_us: int) -> None:
    cost = times_ns(2048, prefix, lanes=4)
    assert cost["ring_indexer_score"] == pytest.approx(wd6_us * 1000, rel=0.005)
    assert cost["sdpa"] == 567900
    assert times_ns(2048, prefix, lanes=4, staged=True)["sdpa"] == (441400 if prefix == 131072 else 544400)


def test_short_window_and_geometry() -> None:
    # 32 late queries at 1024 tokens.
    # One wave dominates even with full top-k near the end.
    assert times_ns(1024)["sdpa"] == 136400
    with pytest.raises(ValueError):
        times_ns(2048, lanes=4, tp=8, cut=14)


def test_packed_slot_tail() -> None:
    # 4096 positions remain in a 1 Mi-token slot. Limit the score to 524288 keys.
    assert times_ns(2048, 1044480, lanes=4)["ring_indexer_score"] == pytest.approx(5318508.16)
