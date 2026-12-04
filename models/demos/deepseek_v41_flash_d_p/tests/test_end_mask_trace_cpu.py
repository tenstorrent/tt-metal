# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace trace B (audit_trace.md §15.1 step 2), G0 without a device: a partial chunk's pad masks compare against the chunk's
valid rows as a device scalar under PONE_P_TRACE_END_MASK=1 (default off). [M mock .46 g0m_tbz4] with real ends, the only end-dependent
host values left in a 5120 zone chunk were the two masks' thresholds (attention mask_chip, compressor _gathered_tile).
Needs ttnn importable (the model modules); no device is opened.

Run: python -m pytest --noconftest models/demos/deepseek_v41_flash_d_p/tests/test_end_mask_trace_cpu.py
"""

import types

import pytest

CS = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.chunk_scalars")


class _Fake:
    def __init__(self, ctx):
        self.ctx = ctx
        self.declared = {}

    def declare_f32(self, key, fn):
        self.declared[key] = fn
        return ("f32", key)


def test_valid_rows_scalar_gating(monkeypatch):
    fake = _Fake({"start": 11776, "end": 15176, "chunk": 5120})
    monkeypatch.setattr(CS, "instance", lambda mesh: fake)
    monkeypatch.delenv("PONE_P_TRACE_END_MASK", raising=False)
    assert CS.valid_rows_f32("mesh", 1, 3400) is None  # (off)
    monkeypatch.setenv("PONE_P_TRACE_END_MASK", "1")
    assert CS.valid_rows_f32("mesh", 1, 3400) == ("f32", ("valid_rows", 1))
    assert fake.declared[("valid_rows", 1)](fake.ctx) == 3400
    # ratio 2: end // 2 - start // 2
    assert CS.valid_rows_f32("mesh", 2, 15176 // 2 - 11776 // 2) == ("f32", ("valid_rows", 2))
    # a value the function does not model (another call site's meaning): the host float
    assert CS.valid_rows_f32("mesh", 1, 3399) is None
    fake.ctx = None
    assert CS.valid_rows_f32("mesh", 1, 3400) is None  # (no chunk context)


def test_mask_chip_passes_the_device_threshold(monkeypatch):
    AT = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.attention")
    got = []
    monkeypatch.setattr(AT.ttnn, "lt", lambda a, b, **kw: got.append(b) or "keep")
    monkeypatch.setattr(AT.ttnn, "multiply", lambda a, b, **kw: "out")
    monkeypatch.setattr(AT, "dealloc", lambda t: None)
    monkeypatch.setattr(AT, "sub_cores", lambda *a, **k: None)
    tb = object.__new__(AT.WindowTables)
    tb.mesh, tb._chip_iota, tb.geo = "mesh", "iota", types.SimpleNamespace(chunk=5120)
    monkeypatch.setattr(CS, "valid_rows_f32", lambda mesh, r, v: ("f32", r, v))
    assert tb.mask_chip("t", 3400) == "out" and got[-1] == ("f32", 1, 3400)
    monkeypatch.setattr(CS, "valid_rows_f32", lambda mesh, r, v: None)
    tb.mask_chip("t", 3400)
    assert got[-1] == 3400.0  # (off / not modeled: the host float, as before)
    assert tb.mask_chip("t", 5120) == "t"  # (a full chunk: no mask)
