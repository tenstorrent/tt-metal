# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.residuals import factors, summarize
from models.demos.deepseek_v3_d_p.analysis.dsv41.wd4 import match


@pytest.fixture
def rows() -> list:
    result = []
    for i in range(21):
        ops, projections = [], []
        if i < 20:
            ops.extend(["moe_head", "sparse_dispatch_2d", "routed_experts_combine", "moe_tail", "sparse_sdpa"])
            projections.extend(["5120x1792", "163840x256", "131072x256", "8192x5120"])
        if i in (2, 8, 14):
            ops.append("ring_indexer_score")
            projections.extend(["5120x1024", "1280x4096", "5120x32", "512x128"])
        if i == 20:
            projections.extend(["5120x512", "512x128"])
        for name in ops:
            result.append([f"L{i}", "", "ds41." + name, "", 1, 1.0, 100])
        for shape in projections:
            result.append([f"L{i}", "", "linear", f"x · {shape} bf16", 1, 1.0, 100])
    return result


def test_holdout_cancellation(rows):
    scale = factors({"4x2k|steady|131072": rows})
    # Each head has a 15,728,640 byte transfer at 50 GB/s.
    assert scale["moe_head"] == pytest.approx(1 / 0.3145728)
    assert len(scale) == 14
    rows[0][5], rows[9][5] = 0.25, 1.75
    rows.append(["L0", "", "block_keys", "", 4, 50.0, 110])
    report = summarize({"4x2k|steady|1024000": rows}, 1024000, scale)
    assert report["matched"].calls == 197
    assert report["role/reader"].calls == 135
    assert report["role/window"].measured_ms == 8.25
    assert report["MoE"].measured_ms == 80
    assert report["MoE"].predicted_ms == pytest.approx(80)
    assert report["MoE"].absolute_ms == pytest.approx(1.5)
    assert report["op/moe_head"].absolute_ms == pytest.approx(1.5)
    _, totals = match(rows, 1024000)
    assert totals["window"][:2] == [0, 50]


def test_incomplete_or_duplicate_calls(rows):
    with pytest.raises(ValueError, match="missing WD.4"):
        match(rows[1:], 131072)
    with pytest.raises(ValueError, match="unexpected"):
        match(rows + rows[:1], 131072)
    rows[0][4] = 2
    with pytest.raises(ValueError, match="multiplicity"):
        match(rows, 131072)
