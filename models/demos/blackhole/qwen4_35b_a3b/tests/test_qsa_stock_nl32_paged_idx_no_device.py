# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K=7 64-row boot (B=8, W=8, rows_per_user=8 -> 4 users x 8 = 32 lane rows = one full tile): the paged-index QsaChipStock constructor must accept nl == 32
(it refused "pads 32 lane rows to 32"), keep refusing nl > 32 / row0 != 0, and the lane pad of the S1 / top-k outputs must copy (not alias the shared buffer) at nl == 32.
No device (ttnn mocked).  Run with ``--noconftest`` and TT_VISIBLE_DEVICES unset."""

from unittest.mock import MagicMock

import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx, qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PairPool, reserved_pages

CTX = 8320
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE


def _shape(users):
    pool = PairPool(reserved_pages(users) + users * (CTX // PAGE) + 40, users, CTX // PAGE, reserved_pages(users))
    for lane in range(users):
        pool.reserve(lane, 4096)
    return qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, users, CTX, 0, PagedRows(pool, CTX))


def _build(monkeypatch, users, rpu, row0=0):
    monkeypatch.setenv(qsa_flag.ENV_ROWS34, "1")
    monkeypatch.setenv(qsa_flag.ENV_ROWS8, "1")
    monkeypatch.setenv(qsa_flag.ENV_K2, "1")
    mt = MagicMock()
    monkeypatch.setattr(qs, "ttnn", mt)
    monkeypatch.setattr(qs, "Dense", MagicMock())
    s = _shape(users)
    w = MagicMock()
    w.index_qk, w.out = torch.zeros(640, 2048), torch.zeros(2048, 4096)
    w.qg, w.k, w.v = torch.zeros(4096, 2048), torch.zeros(256, 2048), torch.zeros(256, 2048)
    for n in ("index_q_norm", "index_k_norm", "q_norm", "k_norm"):
        setattr(w, n, torch.zeros(128))
    w.dims.query_heads, w.dims.kv_heads = s.q_heads, s.kv_heads
    pidx = MagicMock()
    with monkeypatch.context() as m:
        m.setattr(paged_idx, "s1_width", lambda br: 2112)
        try:
            qs.QsaChipStock(
                MagicMock(),
                w,
                s,
                row0,
                rows_per_user=rpu,
                fused=True,
                idx_tail=True,
                sel_pipe=True,
                post_tiles=2,
                seg_mask=True,
                mt_live=True,
                pidx=pidx,
                ring_pos=True,
                kv_fmt="e4m3",
            )
        except ValueError:
            raise
        except Exception:  # past the guards: later mock-device plumbing is out of scope
            pass
    return pidx


def test_nl32_passes_the_paged_index_guard(monkeypatch):
    pidx = _build(monkeypatch, 4, 8)
    pidx.score_buf.assert_called_once()
    assert pidx.score_buf.call_args.args[1] == 32


def test_nl_over_32_and_row0_still_refused(monkeypatch):
    for users, row0, msg in ((5, 0, "at most 32 lanes"), (2, 16, "row0 = 0")):
        try:
            _build(monkeypatch, users, 8, row0=row0)
        except ValueError as e:
            if msg in str(e):
                continue
            raise
        raise AssertionError((users, row0))


@pytest.mark.parametrize("nl", [16, 32])
def test_pad_lanes(nl, monkeypatch):
    mt = MagicMock()
    monkeypatch.setattr(qs, "ttnn", mt)
    c = object.__new__(qs.QsaChipStock)
    c.nl = nl
    r = object()
    c._pad_lanes(r, 0.0)
    assert mt.clone.called == (nl == 32) and mt.pad.called == (nl < 32)


def test_canonical_row_perm_for_a_full_tile_pair():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L

    assert torch.equal(L.canonical_row_perm(0, 32), torch.eye(32))
    assert L.canonical_row_perm(16, 16)[0, 16] == 1
