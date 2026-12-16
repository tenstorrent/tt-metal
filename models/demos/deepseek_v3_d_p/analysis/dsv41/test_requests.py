# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario
from models.demos.deepseek_v3_d_p.analysis.dsv41.requests import Request, examples, schedule


def test_contract_hit() -> None:
    request = Request(5002, 4096)
    assert (request.stop, request.tail) == (4864, 138)
    (chunk,) = examples()["single_hit"]
    (segment,) = chunk.segments
    assert (segment.start, segment.write_start, segment.end) == (3968, 4096, 4864)
    assert (chunk.useful, chunk.replayed, chunk.padding) == (768, 128, 4224)
    assert scenario(**chunk.scenario_inputs()) == scenario(5120, 3968)
    (cold,) = examples()["single_cold"]
    assert (cold.useful, cold.replayed, cold.padding) == (4864, 0, 256)


def test_mixed_split_continues_before_full_hit() -> None:
    first, last = examples()["mixed"]
    assert [(s.slot, s.start, s.end, s.allocated) for s in first.segments] == [
        (0, 3968, 4864, 1024),
        (1, 0, 2176, 2304),
        (2, 130944, 135808, 4864),
    ]
    assert [(s.slot, s.start, s.write_start, s.end) for s in last.segments] == [
        (2, 135808, 135808, 136192),
        (3, 1920, 2048, 2048),
    ]
    assert (first.useful, first.replayed, first.padding) == (7680, 256, 256)
    assert (last.useful, last.replayed, last.padding) == (384, 128, 7680)
    assert scenario(**last.scenario_inputs()) == scenario(2048, 135808, lanes=4)


def test_segment_limit_and_replay_only() -> None:
    first, last = schedule((Request(256, 128),) * 9)
    assert [s.slot for s in first.segments] == list(range(8))
    assert last.segments[0].slot == 8
    assert first.padding == 7168
    assert scenario(**first.scenario_inputs()) == scenario(2048, lanes=4, slots=8, replay=True)


def test_single_continuation_and_tail_extremes() -> None:
    assert (Request(192).tail, Request(255).tail) == (128, 191)
    first, last = schedule((Request(10432, 5120),), packed=False)
    assert (first.useful, first.replayed, first.padding) == (4992, 128, 0)
    assert (last.useful, last.replayed, last.padding) == (192, 0, 4928)
    assert last.segments[0].start == 10112


@pytest.mark.parametrize("prompt,cached", [(191, 0), (256, 64), (256, 32), (256, -64), (256, 192), (256, False)])
def test_invalid_request(prompt: int, cached: int) -> None:
    with pytest.raises(ValueError):
        Request(prompt, cached)
