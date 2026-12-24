# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""CPU test (real ttnn host tensors, no device) of DSV41_PH_STAGE (tt/engram.py TtEngramRows._staging_tp / _staging): with the switch on, one
staging set per (slot, rows a chip) is kept, so alternating chunk sizes (the 1024 lane and the 5120 main size share the rows object) never
rebuild it; slot 0 and slot 1 stay distinct sets; with the switch off the old behaviour (one set a slot, rebuilt when the size changes).

    python -m pytest --noconftest -p no:cacheprovider -q models/demos/deepseek_v41_flash_d_p/tests/test_ph_stage_cpu.py
"""

import types

import pytest

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import ph_flags as PF
from models.demos.deepseek_v41_flash_d_p.tt import engram as E


class _Mesh:
    def __init__(self, rows=2, cols=4):
        self.shape = ttnn.MeshShape(rows, cols)
        self.n = rows * cols

    def get_num_devices(self):
        return self.n


def _rows():
    r = object.__new__(E.TtEngramRows)
    r.mesh, r.width, r._staged_tp, r._staged = _Mesh(), 256, None, None
    return r


@pytest.fixture(autouse=True)
def flags(monkeypatch):
    monkeypatch.delenv("DSV41_PH_LIVE_DIR", raising=False)
    PF._CUR.clear()
    yield
    PF._CUR.clear()


def _ptrs(st):
    host, views, outs = st
    return tuple(v.data_ptr() for v in views)


@pytest.mark.parametrize("on", ["0", "1"])
def test_staging_tp_per_size(monkeypatch, on):
    monkeypatch.setenv("DSV41_PH_STAGE", on)
    r = _rows()
    a160 = _ptrs(r._staging_tp(160, 0))
    a32 = _ptrs(r._staging_tp(32, 0))
    b160 = _ptrs(r._staging_tp(160, 0))
    s1 = _ptrs(r._staging_tp(160, 1))
    assert len(a160) == 8 and set(a160).isdisjoint(s1)  # (slot 1: its own set)
    if on == "1":
        assert a160 == b160 and set(a160).isdisjoint(a32)  # (kept per size: no rebuild after the 1024 chunk)
        assert _ptrs(r._staging_tp(32, 0)) == a32 and _ptrs(r._staging_tp(160, 1)) == s1
    else:
        assert r._staged_tp[0] == 160  # (rebuilt for 160 after 32: the off path unchanged)
    host, views, outs = r._staging_tp(160, 0)
    assert all(v.numel() == 160 * 256 * 17 // 16 for v in views)


@pytest.mark.parametrize("on", ["0", "1"])
def test_staging_rows_per_size(monkeypatch, on):
    monkeypatch.setenv("DSV41_PH_STAGE", on)
    r = _rows()
    h1, v1 = r._staging(640)
    h2, v2 = r._staging(128)
    h3, v3 = r._staging(640)
    assert [v.numel() for v in v3] == [640 * 256 * 17 // 16] * 2
    if on == "1":
        assert [v.data_ptr() for v in v1] == [v.data_ptr() for v in v3]
    assert types.SimpleNamespace is not None


def test_staging_cap_falls_back(monkeypatch):
    # more sizes than PH_STAGE_MAX: the first PH_STAGE_MAX are kept; a further size is built in place (the off path's set) and logged once
    monkeypatch.setenv("DSV41_PH_STAGE", "1")
    monkeypatch.setattr(E, "PH_STAGE_MAX", 3)
    r = _rows()
    kept = [_ptrs(r._staging_tp(q, 0)) for q in (32, 64, 96)]
    assert len(r.__dict__["_ph_stage_tp"]) == 3
    extra = _ptrs(r._staging_tp(128, 0))
    assert len(r.__dict__["_ph_stage_tp"]) == 3 and r._staged_tp[0] == 128  # (the 4th size: the in-place set)
    assert all(set(extra).isdisjoint(k) for k in kept)
    assert [_ptrs(r._staging_tp(q, 0)) for q in (32, 64, 96)] == kept  # (the kept sizes still reused)
    assert r.__dict__["_ph_stage_capped"] == {"tp slot 0"}
    h, v = r._staging(640)
    h, v = r._staging(128)
    h, v = r._staging(256)
    h, v = r._staging(512)  # (4th rows size: in place)
    assert len(r.__dict__["_ph_stage_rows"]) == 3 and r._staged[0] == 512
