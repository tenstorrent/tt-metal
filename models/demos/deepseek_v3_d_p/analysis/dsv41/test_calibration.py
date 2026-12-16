# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.calibration import reconcile
from models.demos.deepseek_v3_d_p.analysis.dsv41.probes import positions


@pytest.fixture
def records() -> list[dict]:
    # Frozen snapshot model values with synthetic clocks. The upper median differs from the midpoint.
    models = [41.2237, 42.1252, 43.1268, 46.232, 51.3405, 60.6144]
    rows = []
    for p, model in zip(positions(), models):
        row = dict(
            p,
            modeled_dj_partial_ms=model,
            chunk_wall_settled=1,
            chunk_wall_cache_hits_only=1,
            chunk_wall_clean=1,
            chunk_wall_ms_runs=[61, 60] * 5,
            chunk_wall_ms=61,
        )
        if p["prefix"]:
            row.update(
                steady_device_ms=59,
                steady_device_new_programs=0,
                serving_wall_ms_runs=[66, 65, 68, 64, 65],
                serving_wall_ms=65,
                steady_wall_ms=100,
                resumed_b2b_wall_ms=110,
            )
        rows.append(row)
    return rows


def test_separate_clocks(records: list[dict]) -> None:
    first, *_, tail = reconcile(records)
    assert first["device"] is first["served"] is None
    assert first["isolated"]["gap_ms"] == pytest.approx(19.7763, abs=0.0001)
    assert tail["device"]["gap_ms"] == pytest.approx(-1.6144, abs=0.0001)
    assert tail["served"]["gap_ms"] == pytest.approx(4.3856, abs=0.0001)
    assert tail["served"]["gap_range_ms"] == pytest.approx([3.3856, 7.3856], abs=0.0001)


@pytest.mark.parametrize(
    "field,value",
    [
        ("prefix", 48640),
        ("modeled_dj_partial_ms", 40),
        ("chunk_wall_clean", 0),
        ("steady_device_new_programs", 1),
        ("serving_wall_ms", 66),
        ("chunk_wall_ms_runs", [61]),
    ],
)
def test_reject_invalid_probe(records: list[dict], field: str, value: object) -> None:
    records[1][field] = value
    with pytest.raises(ValueError):
        reconcile(records)


def test_require_all_six(records: list[dict]) -> None:
    with pytest.raises(ValueError):
        reconcile(records[:-1])
