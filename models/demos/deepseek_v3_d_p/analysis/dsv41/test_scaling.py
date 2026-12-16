# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.scaling import scaling


@pytest.fixture(scope="module")
def packed() -> dict:
    return {(r["cut"], r["tp"]): r for r in scaling(2048, 131072, lanes=4)}


def test_cohort(packed: dict) -> None:
    dj = packed[None, None]
    assert sum(dj["baseline"]["cohort_ms"].values()) == pytest.approx(11.885, abs=0.001)
    # 18 sparse calls only, three sources and 20 fused programs.
    assert dj["cluster"]["cohort_ms"] == pytest.approx(
        {"sdpa": 10.2222, "ring_indexer_score": 2.561, "routed_experts_combine": 19.448}, abs=0.001
    )
    assert dj["staged"]["cohort_ms"]["sdpa"] == pytest.approx(7.9452)
    assert dj["held"] == dj["cluster"]


def test_pipeline(packed: dict) -> None:
    assert len(packed) == 17
    assert {key for key, r in packed.items() if "rejected" in r} == {(8, 8), (10, 8), (14, 8)}
    row = packed[10, 1]
    assert row["baseline"]["interval_ms"] == pytest.approx(32.41, abs=0.005)
    # Eight sparse readers before the cut, ten afterwards. Both use EP16 geometry.
    a, b = row["cluster"]["stage_ms"]
    assert row["staged"]["stage_ms"] == pytest.approx([a - 2.024, b - 2.53])
    assert row["balanced"]["interval_ms"] < row["cluster"]["interval_ms"]
    for r in packed.values():
        if "rejected" in r:
            continue
        base = r["baseline"]
        for case in ("cluster", "staged", "balanced", "held"):
            result = r[case]
            assert result["interval_ms"] == pytest.approx(max(result["stage_ms"]) + r["handoff_ms"])
            assert result["latency_ms"] - sum(result["cohort_ms"].values()) == pytest.approx(
                base["latency_ms"] - sum(base["cohort_ms"].values())
            )


def test_replication() -> None:
    rows = scaling(5120, 131072)
    dj, one, two = next(rows), next(rows), next(rows)
    assert two["baseline"]["latency_ms"] < one["baseline"]["latency_ms"]
    assert (
        two["held"]["latency_ms"]
        < one["cluster"]["latency_ms"]
        < dj["cluster"]["latency_ms"]
        < two["cluster"]["latency_ms"]
    )
    assert two["cluster"]["cohort_ms"]["sdpa"] == pytest.approx(12.77775)
    assert two["held"]["cohort_ms"] == one["cluster"]["cohort_ms"]


def test_long_packed_cut_switch() -> None:
    rows = {r["cut"]: r for r in scaling(2048, 1024000, lanes=4) if r["tp"] == 1}
    assert rows[8]["baseline"]["interval_ms"] < rows[10]["baseline"]["interval_ms"]
    assert rows[None]["cluster"]["interval_ms"] < rows[10]["cluster"]["interval_ms"] < rows[8]["cluster"]["interval_ms"]
    assert rows[8]["balanced"]["interval_ms"] < rows[10]["balanced"]["interval_ms"]
