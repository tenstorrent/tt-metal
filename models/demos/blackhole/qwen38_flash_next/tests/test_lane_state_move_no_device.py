# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``fused.lane_move``'s split of an import's page runs over the workers: every page once, evenly, for any prompt length."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lane_move

WORKERS = 220


@pytest.mark.parametrize("position", (1, 8, 31, 129, 2048, 32768, 131071))
@pytest.mark.parametrize("order", (1, -1))
def test_shares_cover_every_page_once_and_evenly(monkeypatch, position, order) -> None:
    monkeypatch.setattr(lane_move, "page_bytes", lambda tensor: tensor.size)
    monkeypatch.setattr(lane_move, "_check", lambda tensor, first, count: None)
    address = iter(range(1, 1000))

    def run(size, count):
        ends = [SimpleNamespace(size=size, buffer_address=lambda at=next(address): at) for _ in range(2)]
        return lane_move.Pages(*ends, 3, 5, count)

    caches = [run(1024, position) for _ in range(13)] + [run(2048, -(-position // 128) * 4) for _ in range(13)]
    runs = (caches + [run(4096, 192) for _ in range(36)] + [run(2048, 20) for _ in range(9)])[::order]
    shares = lane_move._shares(runs, WORKERS)
    assert len(shares) == WORKERS and max(len(share) for share in shares) <= lane_move.ROOM
    copied = sorted(
        (source, target, first + i, to + i, size)
        for share in shares
        for source, target, first, to, count, size in share
        for i in range(count)
    )
    wanted = sorted(
        (r.source.buffer_address(), r.target.buffer_address(), 3 + i, 5 + i, r.source.size)
        for r in runs
        for i in range(r.count)
    )
    assert copied == wanted
    loads = [sum(run[4] * run[5] for run in share) for share in shares]
    assert max(loads) < 1.2 * sum(loads) / WORKERS + 4096
