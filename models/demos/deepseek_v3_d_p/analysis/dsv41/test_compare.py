# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.compare import comparison
from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario


@pytest.fixture(scope="module")
def rows() -> dict:
    return {(r["case"], r["tp"], r["cut"]): r for r in comparison(12)}


def test_screen(rows: dict) -> None:
    assert len(rows) == 11 * 17
    assert rows["fresh", None, None]["sp"] is None
    assert rows["fresh", 1, None]["sp"] == 32
    assert rows["packed", 8, None]["tokens_per_s"] > 0
    for cut in (8, 10, 14):
        assert "rejected" in rows["packed", 8, cut]
    assert rows["replay", 2, None]["tokens_per_s"] is None
    assert next(comparison(1))["tokens_per_s"] is None


def test_schedule(rows: dict) -> None:
    one = rows["one_slot", 1, 10]
    two = rows["resumed", 1, 10]
    assert one["interval_ms"] == two["latency_ms"] == two["early_ms"]
    assert two["interval_ms"] == pytest.approx(24.707, abs=0.001)
    assert two["tokens_per_s"] == pytest.approx(207226, abs=1)
    assert rows["deep", 1, 8]["early_ms"] < rows["deep", 1, 8]["latency_ms"]
    assert rows["packed", 1, 10]["tokens_per_s"] == pytest.approx(252783, abs=1)


def test_dependent_chunks(rows: dict) -> None:
    assert any("stripe" in warning for warning in rows["split", 1, None]["unsupported"])
    split = rows["split_resumed", 1, 10]
    last = scenario(2560, 133632, tp=1, cut=10, slots=2)
    assert split["stage_ms"][1] == [s.ns / 1e6 for s in last.stages]
    assert split["latency_ms"] == split["interval_ms"]
    assert split["tokens_per_s"] == pytest.approx(67999.6, abs=1)
