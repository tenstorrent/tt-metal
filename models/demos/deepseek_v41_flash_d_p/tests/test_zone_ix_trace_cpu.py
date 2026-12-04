# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""pone perf-trace trace B (audit_trace.md §15.1 step 1), G0 without a device: the candidate (layer 20) and re-index (24-36) indexers take
the trace-safe metadata form under PONE_P_TRACE_ZONE_IX=1 (default off): their chunk scalars only with the flag AND INDEXER_GLUE=on, and the
candidate pool's top-k takes its valid block count from the chunk scalar when the score set the metadata (``_vl``), the host count
otherwise (the default path unchanged). Needs ttnn importable (the indexer module); no device is opened.

Run: python -m pytest --noconftest models/demos/deepseek_v41_flash_d_p/tests/test_zone_ix_trace_cpu.py
"""

import pytest

IX = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.indexer")


def test_zone_cs_needs_the_flag_and_glue(monkeypatch):
    monkeypatch.setattr(IX.chunk_scalars, "instance", lambda mesh: "CS")
    monkeypatch.delenv("PONE_P_TRACE_ZONE_IX", raising=False)
    assert not IX.zone_ix_trace_on() and IX._zone_cs("mesh", True) is None
    monkeypatch.setenv("PONE_P_TRACE_ZONE_IX", "1")
    assert IX.zone_ix_trace_on() and IX._zone_cs("mesh", True) == "CS"
    assert IX._zone_cs("mesh", False) is None  # (the non-glue path slices by kv_len: never traced)


class _CS:
    def __init__(self):
        self.asked = []

    def scalar(self, key):
        self.asked.append(key)
        return ("scalar", key)


def _cand(monkeypatch, vl):
    calls = []
    monkeypatch.setattr(IX.cores, "typecast", lambda t, dt, memory_config=None: ("rm", t))
    monkeypatch.setattr(IX, "topk_large_indices", lambda x, k, **kw: calls.append((x, k, kw)) or "out")
    monkeypatch.setattr(IX, "dealloc", lambda t: None)
    c = object.__new__(IX.TtCandidateIndexer)
    c.ratio, c.chunk, c.block, c.ctopk = 1, 5120, 8, 2048
    c._bmax = {40960: "bm"}
    c._cs = _CS()
    c._vl = vl
    c._short_fixed = lambda bm: True
    return c, calls


def test_candidate_topk_valid_count_from_the_chunk_scalar(monkeypatch):
    monkeypatch.setattr(IX.TtCandidateIndexer, "_SHORT_OK", [True])
    c, calls = _cand(monkeypatch, vl=("kvl", "nb"))
    assert c._candidates_glue(20480, 40960) == "out"
    ((x, k, kw),) = calls
    assert x == ("rm", "bm") and k == 2048 and kw == {"valid_length_tensor": ("scalar", ("ix_nblk", 1, 40960, 5120, 8))}


def test_candidate_topk_host_count_without_the_metadata(monkeypatch):
    monkeypatch.setattr(IX.TtCandidateIndexer, "_SHORT_OK", [True])
    c, calls = _cand(monkeypatch, vl=None)
    c._candidates_glue(20480, 40960)
    ((x, k, kw),) = calls
    assert kw == {"valid_length": 20480 // 8} and c._cs.asked == []


def test_short_check_never_inside_a_capture(monkeypatch):
    """the one-time CAND_SHORT_FIXED check reads the device: skipped while capturing (the eager chunks before ran it)"""
    from models.demos.deepseek_v41_flash_d_p.tt import p_trace_set as PTS

    monkeypatch.setattr(IX.TtCandidateIndexer, "_SHORT_OK", [None])
    c, calls = _cand(monkeypatch, vl=("kvl", "nb"))
    checked = []
    c._check_short = lambda bm, nbv, out: checked.append(nbv) or True
    monkeypatch.setitem(PTS.CAPTURING, 0, True)
    c._candidates_glue(1024, 40960)  # (nbv 128 < ctopk: a short history)
    assert checked == []
    monkeypatch.setitem(PTS.CAPTURING, 0, False)
    c._candidates_glue(1024, 40960)
    assert checked == [128]
