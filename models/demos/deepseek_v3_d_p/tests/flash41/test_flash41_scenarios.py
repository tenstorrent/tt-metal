# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Validate the actual workload and numerator of the optional context sweeps."""

import pytest

from models.demos.deepseek_v3_d_p.tests.flash41.scenarios import CAPACITY, SCENARIOS, account, summarize


@pytest.mark.parametrize(
    "name,expected,repeated",
    [
        ("turns", 10240 + 8256, 1088 + 896),
        ("resumed", 153600, 5120),
        ("limit", 1048576, 1024),
    ],
)
def test_workload(name, expected, repeated):
    rows = list(account(CAPACITY, SCENARIOS[name]))
    assert sum(x["new_tokens"] for x in rows) == expected
    assert sum(x["recomputed_tokens"] for x in rows) == repeated
    for r in rows:
        assert sum(v for k, v in r.items() if k.endswith("_tokens")) == 5120
    times = [(i * 10**9, [(i + 1) * 10**9] * 40) for i in range(len(rows))]
    stats = summarize(rows, times)
    assert stats["ttfs_ms"] == 1000
    assert stats["tokens_per_s"] == pytest.approx(expected / len(rows))
    if name == "limit":
        # A fresh chunk and the 30-chunk sustained run are exact prefixes.
        assert SCENARIOS[name][:30] == [(0, i * 5120, (i + 1) * 5120) for i in range(30)]
        for i in (0, 9, 29):
            assert stats["chunks"][i]["committed_tokens"] == (i + 1) * 5120
            assert stats["chunks"][i]["cumulative_tokens_per_s"] == 5120
    if name == "resumed":
        assert stats["chunks"][-2]["actual_start"] == 145408
