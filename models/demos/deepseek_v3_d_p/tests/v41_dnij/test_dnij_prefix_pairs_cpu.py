# SPDX-License-Identifier: Apache-2.0
"""Verify benchmark arm isolation and accounting only; CPU stub timings have no performance meaning."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dnij_prefix_pairs import benchmark
from test_dnij_host_prefix import CHUNK, D28, L30, M29, build, stub, torch, two_turn


def test_paired_arms(monkeypatch):
    rt, kv, _, _ = build(monkeypatch)
    rt.make_chunk_input = lambda ids, s: stub.FakeTensor(torch.tensor(ids).reshape(1, 1, -1))
    _, ids = two_turn()
    words = [
        (M29, 0, CHUNK),
        (M29, CHUNK, 2 * CHUNK),
        (M29 | D28, 2 * CHUNK, 3 * CHUNK),
        (M29 | D28 | L30, 3 * CHUNK, len(ids)),
    ]
    rows, summary = benchmark(rt, kv, ids, words, trials=3)
    assert len(rows) == 9 and set(summary) == {"prefix", "burst"}
    assert [r["arm"] for r in rows[::3]] == ["off", "miss", "hit"]
    assert all(r["token_bytes"] == 2 * CHUNK * 4 for r in rows)
