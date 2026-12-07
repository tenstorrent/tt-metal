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

    box["cans"] = []

    def from_torch(t, **kw):
        assert kw["memory_config"] is ttnn.L1_MEMORY_CONFIG  # an L1 canary
        box["can"] = t.clone()
        b = dict(can=box["can"])  # one handle per allocation (the pre- and the post-capture canary are two tensors)
        box["cans"].append(b)
        return b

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


def test_report_emits_the_tracker_and_the_post_canary_rows_and_tracking_off_is_not_an_error(monkeypatch):
    box = _fake_ttnn(monkeypatch)
    rows = []
    v2_diag.report(lambda **kw: rows.append(kw), _Mesh(), _model(box, False), "g1_B4")
    assert [r["ev"] for r in rows] == ["v2_tracker", "v2_canary_post"]  # no pre-capture canary armed: no v2_canary row
    assert rows[0]["tracking"] is False and rows[1]["label"] == "g1_B4" and rows[1]["intact"] is True


def test_pre_capture_canary_is_the_informative_one(monkeypatch):
    """armed BEFORE the replays: a replay that writes into it is a finding; one that leaves it alone is intact. The post canary of the same report is separate."""
    for corrupt in (False, True):
        box = _fake_ttnn(monkeypatch)
        armed = v2_diag.arm(_Mesh())
        assert armed["banks"] == 6 and armed["lowest_before"] == 1000
        m = _model(box, corrupt)
        if corrupt:
            m.round_us = lambda reps, windows: box["cans"][0]["can"].__setitem__(
                (..., 5), box["cans"][0]["can"][..., 5] + 1
            )  # the replays write into the PRE-armed page
        m.round_us(2, 1)  # the cell's replays (they run in generate_mtp, before report)
        rows = []
        v2_diag.report(lambda **kw: rows.append(kw), _Mesh(), m, "g1_B2", armed)
        pre = next(r for r in rows if r["ev"] == "v2_canary")
        assert pre["kind"] == "pre-capture" and pre["intact"] is (not corrupt)
        assert [r["ev"] for r in rows] == ["v2_tracker", "v2_canary", "v2_canary_post"]


def _fake_alloc_ttnn(monkeypatch):
    import torch

    box = dict(n=0)

    class T:
        def __init__(self, uid):
            self.uid, self.shape, self.dtype, self.layout = uid, (1, 1, 32, 64), "bf16", "TILE"

        def buffer_unique_id(self):
            return self.uid

        def memory_config(self):
            return "L1 height-sharded grid 2x2"

    def alloc(*a, **k):
        box["n"] += 1
        return T(100 + box["n"])

    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", alloc)
    monkeypatch.setattr(ttnn, "begin_trace_capture", lambda *a, **k: 1)
    monkeypatch.setattr(ttnn, "end_trace_capture", lambda *a, **k: None)
    return box, torch


def test_alloc_log_records_only_allocations_after_a_capture_began(monkeypatch):
    _fake_alloc_ttnn(monkeypatch)
    log = v2_diag.AllocLog()
    ttnn.allocate_tensor_on_device()  # before any capture: not recorded
    ttnn.begin_trace_capture()
    ttnn.allocate_tensor_on_device()
    ttnn.end_trace_capture()
    ttnn.allocate_tensor_on_device()
    assert [(i, d["phase"]) for i, d in sorted(log.info.items())] == [(102, "during"), (103, "after")]
    d = log.info[103]
    assert (
        d["shape"] == [1, 1, 32, 64]
        and d["memory_config"].startswith("L1")
        and d["dtype"] == "bf16"
        and len(d["stack"]) <= 6
    )
    assert "test_alloc_log_records" in d["stack"][-1]  # the allocating Python frame is the last entry


def test_tracker_detail_hook_keeps_the_flagged_buffers_and_reraises(monkeypatch, expect_error):
    from ttnn.tools.trace_allocation_tracker import TraceAllocationTracker as TAT

    _fake_alloc_ttnn(monkeypatch)
    log = v2_diag.AllocLog()
    ttnn.begin_trace_capture()
    ttnn.allocate_tensor_on_device()
    ttnn.end_trace_capture()

    def fake(cls, mesh, tid):
        raise RuntimeError(
            "Found 2 device buffer(s) still alive before trace replay.\nBuffer 101 [op: ttnn.allocate_tensor_on_device]\nBuffer 999 [op: ttnn.from_torch]\n"
        )

    seen_diag = []

    def fake(
        cls, mesh, tid
    ):  # noqa: F811 - the referrer pass (``_diagnostics_enabled``) must be off while the real verify runs
        seen_diag.append(cls._diagnostics_enabled)
        raise RuntimeError(
            "Found 2 device buffer(s) still alive before trace replay.\nBuffer 101 [op: ttnn.allocate_tensor_on_device]\nBuffer 999 [op: ttnn.from_torch]\n"
        )

    monkeypatch.setattr(TAT, "_diagnostics_enabled", True)
    monkeypatch.setitem(
        TAT._tracebacks,
        999,
        'Traceback:\n  File "/x/qwen4_35b_a3b/ttnn/layer.py", line 12, in mixer\n    y = f(x)\n  File "/x/qwen4_35b_a3b/ttnn/mtp_v2.py", line 7, in _stage_body\n    g()\n',
    )
    monkeypatch.setattr(TAT, "verify_before_replay", classmethod(fake))
    monkeypatch.setattr(v2_diag, "_TRACKER", [type("Tr", (), {"cur": "g1_B4"})()])
    monkeypatch.setattr(v2_diag, "_DETAIL", {})
    v2_diag._detail_hook(log)
    with expect_error(RuntimeError, match="Found 2"):
        TAT.verify_before_replay(None, 0)
    got = v2_diag._DETAIL["g1_B4"]
    assert (
        got[101]["op"] == "ttnn.allocate_tensor_on_device"
        and got[101]["phase"] == "during"
        and got[101]["shape"] == [1, 1, 32, 64]
    )
    assert "note" in got[999]  # an allocation the log did not see (from_torch) is reported as such, not dropped
    assert (
        got[999]["alloc_stack"] == ["ttnn/layer.py:12 mixer", "ttnn/mtp_v2.py:7 _stage_body"]
        and "alloc_stack" not in got[101]
    )
    assert seen_diag == [False] and TAT._diagnostics_enabled is True  # off during the real verify, restored after


def test_find_live_names_the_live_tensor_of_a_buffer_the_log_did_not_see():
    class Tensor:  # the stand-in for ttnn.Tensor (the finder takes the type)
        shape, dtype, layout = (1, 4, 32, 2048), "bf16", "TILE"

        def __init__(self, bid):
            self.bid = bid

        def buffer_unique_id(self):
            return self.bid

        def memory_config(self):
            return "L1 INTERLEAVED" if self.bid == 7 else "DRAM INTERLEAVED"

    class Holder:
        pass

    h = Holder()
    h.r_out, h.other = Tensor(7), Tensor(8)
    got = v2_diag._find_live(7, Tensor)
    assert got["live"] and got["shape"] == [1, 4, 32, 2048] and got["memory_config"].startswith("L1")
    assert got["holders"] == ["Holder.r_out"]
    assert v2_diag._find_live(9, Tensor) is None  # no live Python tensor: C++-owned or released
