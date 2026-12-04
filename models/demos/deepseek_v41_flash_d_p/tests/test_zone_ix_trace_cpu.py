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
    PTS.CAPTURING[0] = True
    try:
        c._candidates_glue(1024, 40960)  # (nbv 128 < ctopk: a short history)
    finally:
        PTS.CAPTURING[0] = False
    assert checked == []
    c._candidates_glue(1024, 40960)
    assert checked == [128]


def test_ring_carry_capture_takes_the_fixed_read_with_the_flag(monkeypatch):
    """§15.4: PONE_P_TRACE_RING_CARRY=1: a capture's carry read is F-S10's fixed one (built by every eager read); off: the old path"""
    import types

    A = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.attention")

    class Old(Exception):
        pass

    def old(*a, **k):
        raise Old()

    monkeypatch.setattr(A, "_ring_carry_ind", old)
    wc = object.__new__(A.TtWindowCache)
    ring = types.SimpleNamespace(holds=lambda a, b: True, writer=None)
    wc.geo, wc.keep, wc.mesh, wc.WIDTH = types.SimpleNamespace(tp=8, sp=4), "ring", None, 512
    wc._carry_ring = lambda start: ring
    monkeypatch.setattr(A.TtWindowCache, "_ring_carry_fixed", lambda self, r, start, lo, warm=False: ("FIXED", start))
    monkeypatch.setattr(A, "_capturing", lambda: True)
    monkeypatch.delenv("DS41_RING_CARRY_FIXED", raising=False)
    monkeypatch.delenv("PONE_P_TRACE_RING_CARRY", raising=False)
    with pytest.raises(Old):  # allow-pytest.raises: flag off, the captured path is the old one
        wc._ring_carry(15360)
    monkeypatch.setenv("PONE_P_TRACE_RING_CARRY", "1")
    assert wc._ring_carry(15360) == ("FIXED", 15360)


def test_write_carry_ids_only_on_change(monkeypatch):
    import torch

    A = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.attention")
    wrote = []
    monkeypatch.setattr(A, "from_torch", lambda t, **k: ("host", tuple(t.reshape(-1).tolist())))
    monkeypatch.setattr(A.ttnn, "copy_host_to_device_tensor", lambda h, d: wrote.append(h))
    monkeypatch.setattr(A.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    tb = object.__new__(A.WindowTables)
    tb.mesh, tb.carry_ids, tb.carry_ids_cur = "mesh", "dev", None
    ids = torch.arange(A.WINDOW)
    assert tb.write_carry_ids(ids) and len(wrote) == 1
    assert not tb.write_carry_ids(ids.clone()) and len(wrote) == 1
    assert tb.write_carry_ids(ids + 1) and len(wrote) == 2


def test_write_carry_ids_refused_inside_a_capture(monkeypatch):
    """trace B step 3 (tail): inside a P trace capture a carry-id write that is needed raises ("not prepared") instead of baking an h2d;
    ids already in the table (the host half wrote them) pass with no write"""
    import torch

    A = pytest.importorskip("models.demos.deepseek_v41_flash_d_p.tt.attention")
    wrote = []
    monkeypatch.setattr(A, "from_torch", lambda t, **k: ("host", tuple(t.reshape(-1).tolist())))
    monkeypatch.setattr(A.ttnn, "copy_host_to_device_tensor", lambda h, d: wrote.append(h))
    monkeypatch.setattr(A.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    tb = object.__new__(A.WindowTables)
    tb.mesh, tb.carry_ids, tb.carry_ids_cur = "mesh", "dev", None
    ids = torch.arange(A.WINDOW)
    assert tb.write_carry_ids(ids) and len(wrote) == 1  # (the host half: outside the capture)
    monkeypatch.setattr(A, "_capturing", lambda: True)
    assert not tb.write_carry_ids(ids.clone()) and len(wrote) == 1  # (prepared: nothing to write inside the capture)
    with pytest.raises(RuntimeError, match="carry ids not prepared"):  # allow-pytest.raises: host error, G0
        tb.write_carry_ids(ids + 1)
    assert len(wrote) == 1 and tb.carry_ids_cur == tuple(int(v) for v in ids)
