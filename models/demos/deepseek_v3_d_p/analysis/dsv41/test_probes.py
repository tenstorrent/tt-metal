# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.probes import comparison, positions


def test_glm53_positions() -> None:
    assert [(p["chunk_index"], p["prefix"], p["end"], p["label"]) for p in positions()] == [
        (0, 0, 5120, "@5k"),
        (9, 46080, 51200, "@50k"),
        (19, 97280, 102400, "@100k"),
        (50, 256000, 261120, "@255k"),
        (101, 517120, 522240, "@510k"),
        (203, 1039360, 1044480, "@1020k"),
        (0, 0, 2560, "@2k"),
        (19, 48640, 51200, "@50k"),
        (39, 99840, 102400, "@100k"),
        (100, 256000, 258560, "@252k"),
        (203, 519680, 522240, "@510k"),
        (407, 1041920, 1044480, "@1020k"),
    ]


def test_cluster_comparison() -> None:
    rows = list(comparison())
    assert len(rows) == 204
    index = {(r["tokens"], r["label"], r["cut"], r["tp"]): r for r in rows}
    layouts = {(cut, tp) for cut in (None, 8, 10, 14) for tp in (1, 2, 4, 8)} | {(None, None)}
    assert index.keys() == {(p["tokens"], p["label"], cut, tp) for p in positions() for cut, tp in layouts}
    for row in rows:
        invalid = row["tokens"] == 2560 and row["cut"] is None
        assert any("stripe" in gap for gap in row["unsupported"]) == invalid
    split = index[5120, "@100k", 10, 1]
    assert split["service_ms"] == pytest.approx(68.67, abs=0.005)
    assert split["cluster"]["latency_ms"] == pytest.approx(split["service_ms"] + split["handoff_ms"])
    assert split["cluster"]["interval_ms"] == pytest.approx(36.15, abs=0.005)
    assert split["analytical_tok_s"] == pytest.approx(141641, abs=0.5)
