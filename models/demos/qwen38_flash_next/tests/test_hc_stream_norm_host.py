# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of tt/fused/hc_stream_norm.py: its circular buffers' L1 size, which supports() bounds."""

from types import SimpleNamespace

import ttnn
from models.demos.qwen38_flash_next.tt.fused import hc_stream_norm


def _operand(shape, dtype):
    tile_rows = shape[-2] // 32 if shape[-2] % 32 == 0 else None
    return SimpleNamespace(
        shape=shape,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        is_sharded=lambda: False,
        tile_rows=tile_rows,
    )


def _supports(hidden, streams=4, monkeypatch=None):
    h = _operand((1, 1, 128, streams * hidden), ttnn.bfloat16)
    scale = _operand((1, 1, 1, streams * hidden), ttnn.float32)
    monkeypatch.setattr(hc_stream_norm.fp, "tile_rows", lambda t: t.tile_rows)
    return hc_stream_norm.supports(h, scale, streams)


def test_flash_next_fits_the_cb_budget(monkeypatch):
    assert hc_stream_norm.cb_bytes(2560 // 32) <= hc_stream_norm.CB_L1_BUDGET
    assert _supports(2560, monkeypatch=monkeypatch)


def test_a_stream_too_wide_for_l1_falls_back(monkeypatch):
    """A hidden size whose whole-stream CB would not fit is refused, so the caller runs the unfused chain."""
    hidden = 16384
    assert hc_stream_norm.cb_bytes(hidden // 32) > hc_stream_norm.CB_L1_BUDGET
    assert not _supports(hidden, monkeypatch=monkeypatch)
