# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the adaptive MTP prefill skip (generator._mtp_fill_plan / _mtp_fill_note, slot remap).
Run: PYTHONPATH=<tt-metal> python -m pytest -q models/autoports/qwen_qwen4_35b_a3b/tests/serving/test_spec_mtp_pf_skip.py"""

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("ttnn")
from models.autoports.qwen_qwen4_35b_a3b.tt import gen_core as GC  # noqa: E402
from models.autoports.qwen_qwen4_35b_a3b.tt.generator import Qwen4Generator as G  # noqa: E402

VB = GC.VB


def _gen(live=()):
    g = SimpleNamespace(mtp_bad=set(), mtp_bad_blocks=set(), timing={}, fresh={}, pos=[-1] * 32)
    for s in live:
        g.pos[s] = 100
    g.pf = SimpleNamespace(after_layers=SimpleNamespace(skip=False))
    return g


def _pt(*rows):
    out = torch.zeros(len(rows), 8, dtype=torch.int32)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r)
    return out


def test_alone_fills_with_partner_skips(monkeypatch):
    monkeypatch.delenv("QWEN4_SPEC_PF_SKIP", raising=False)
    assert G._mtp_fill_plan(_gen(), [0]) is False
    assert G._mtp_fill_plan(_gen(live=[0]), [0]) is False  # its own slot (a continuation chunk) is no partner
    assert G._mtp_fill_plan(_gen(live=[3]), [0]) is True
    assert G._mtp_fill_plan(_gen(), [0, 1]) is True  # a batched prefill
    monkeypatch.setenv("QWEN4_SPEC_PF_SKIP", "0")
    assert G._mtp_fill_plan(_gen(live=[3]), [0]) is False
    g = _gen()
    g.pf.after_layers = None
    assert G._mtp_fill_plan(g, [0]) is None


def test_skipped_prefill_marks_blocks_and_slot_and_prefix_hit_inherits():
    g = _gen()
    G._mtp_fill_note(g, True, [0], [2 * VB + 5], _pt([7, 8, 9]), [2])
    assert g.mtp_bad == {2} and g.mtp_bad_blocks == {7, 8, 9}
    # a later request in slot 0 hitting the prefix cache on blocks 7, 8 (filled alone): still bad (stale MTP KV)
    G._mtp_fill_note(g, False, [2 * VB], [3 * VB], _pt([7, 8, 11]), [0])
    assert 0 in g.mtp_bad and 11 not in g.mtp_bad_blocks
    # a fresh request alone over new blocks: good; a refill from a block start makes the block good again
    G._mtp_fill_note(g, False, [0], [VB + 1], _pt([7, 12]), [5])
    assert 5 not in g.mtp_bad and 7 not in g.mtp_bad_blocks
    # a filled chunk starting mid-block leaves that block's status
    G._mtp_fill_note(g, False, [VB + 10], [2 * VB], _pt([1, 8]), [6])
    assert 8 in g.mtp_bad_blocks and 6 in g.mtp_bad
    # slot 2 reused by a good request
    G._mtp_fill_note(g, False, [0], [10], _pt([20]), [2])
    assert 2 not in g.mtp_bad
