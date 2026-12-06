# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Audit-2 F2 diagnostic (``tests/perf/mtp/v2_diag.py``): the L1 canary over the V2 round and the report rows, with a fake mesh / model (no device)."""
from types import SimpleNamespace

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.perf.mtp import v2_diag


class _Mesh:
    def compute_with_storage_grid_size(self):
        return SimpleNamespace(x=3, y=2)

    def lowest_occupied_compute_l1_address(self):
        return 1000


def _fake_ttnn(monkeypatch, copies=2):
    box = {}

    def from_torch(t, **kw):
        assert kw["memory_config"] is ttnn.L1_MEMORY_CONFIG  # an L1 canary
        box["can"] = t.clone()
        return box

    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(ttnn, "get_device_tensors", lambda can: [can["can"]] * copies)
    monkeypatch.setattr(ttnn, "to_torch", lambda t: t)
    monkeypatch.setattr(ttnn, "deallocate", lambda t: box.update(freed=True))
    return box


def _model(box, corrupt):
    m = SimpleNamespace(_cm=object(), _traces={"A": 1})

    def round_us(reps, windows):
        box["replayed"] = box.get("replayed", 0) + 1
        if corrupt:
            box["can"][..., 5] += 1  # a replay writes into the canary's range

    m.round_us = round_us
    return m


def test_canary_intact_when_the_replays_leave_it_alone(monkeypatch):
    box = _fake_ttnn(monkeypatch)
    out = v2_diag.v2_canary(_Mesh(), _model(box, False))
    assert out["intact"] is True and box["replayed"] == 1 and box["freed"]
    assert out["banks"] == 6 and out["bytes_per_bank"] == 6144 and out["lowest_before"] == 1000


def test_canary_reports_the_clobbered_bytes(monkeypatch):
    box = _fake_ttnn(monkeypatch)
    out = v2_diag.v2_canary(_Mesh(), _model(box, True))
    assert out["intact"] is False
    assert [d["bad_banks"] for d in out["devices"]] == [6, 6] and out["devices"][0]["bytes_lo"] == 10


def test_canary_is_skipped_without_captured_traces(monkeypatch):
    box = _fake_ttnn(monkeypatch)
    m = _model(box, False)
    m._cm = None
    assert "skipped" in v2_diag.v2_canary(_Mesh(), m) and "can" not in box


def test_report_emits_the_tracker_and_canary_rows_and_tracking_off_is_not_an_error(monkeypatch):
    box = _fake_ttnn(monkeypatch)
    rows = []
    v2_diag.report(lambda **kw: rows.append(kw), _Mesh(), _model(box, False), "g1_B4")
    assert [r["ev"] for r in rows] == ["v2_tracker", "v2_canary"]
    assert rows[0]["tracking"] is False and rows[1]["label"] == "g1_B4" and rows[1]["intact"] is True
