# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import Work
from models.demos.deepseek_v3_d_p.analysis.dsv41.uncertainty import _service, comparison


def test_service() -> None:
    # 10 ns fabric vs 8 ns DRAM, another 2 ns fabric, and a missing call.
    layer = dict(
        moe_head=Work(fabric_bytes=500, read_bytes=4096), feed=Work(fabric_bytes=100), ack=Work(missing=("ack",))
    )
    assert _service([layer], "balanced_head", None) == 10
    assert _service([layer], "contended", None) == 24
    assert _service([layer], "ra1", {"moe_head": 3}) == 32
    assert _service([layer], "serial", None) == 12


def test_comparison(monkeypatch) -> None:
    from models.demos.deepseek_v3_d_p.analysis.dsv41 import residuals

    monkeypatch.setattr(residuals, "factors", lambda records, history: records if history == 131072 else {})
    records = list(comparison({}, {"moe_head": 2}))
    assert len([r for r in records if "rejected" in r]) == 9
    by_key = {(r["case"], r["mode"], r["cut"], r["tp"]): r for r in records if "mode" in r}
    assert len(by_key) == (17 + 3 * 14) * 7
    split = by_key["resumed", "serial", 10, 1]
    assert split["first_ms"] == pytest.approx(47.32, abs=0.01)
    assert split["interval_ms"] == pytest.approx(24.71, abs=0.01)
    assert split["margin_interval_ms"] == pytest.approx(0.723, abs=0.001)
    assert by_key["resumed", "contended", 10, 1]["handoff_ms"] == 2 * split["handoff_ms"]
    assert by_key["packed", "serial", None, 2]["margin_first_ms"] < 0
    assert by_key["packed", "prefetch", None, 2]["margin_first_ms"] > 0
    assert by_key["packed_deep", "ra3", None, None]["first_ms"] == by_key["packed_deep", "ra1", None, None]["first_ms"]
    mixed = by_key["mixed", "serial", 10, 1]
    assert len(mixed["stage_ms"]) == 2
    assert mixed["interval_ms"] == mixed["first_ms"]
    assert by_key["packed", "ra3", None, None]["first_ms"] - by_key["packed", "ra1", None, None][
        "first_ms"
    ] == pytest.approx(6.291456)
