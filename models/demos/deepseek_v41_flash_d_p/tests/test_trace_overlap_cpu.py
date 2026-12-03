# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""G0 of tt/trace_overlap.py (audit_trace.md §12): the scratch of a capture from graph nodes, the allocated blocks of a memory view,
their overlaps (same buffer type only, half-open ranges), and the ttnn wrappers (capture -> scratch, replay -> check; strict
raises before the replay; off installs nothing)."""

import types

import pytest

from models.demos.deepseek_v41_flash_d_p.tt import trace_overlap as TO


def _alloc(addr, size, bt="0", dev=0):
    return dict(
        node_type="buffer_allocate",
        params=dict(address=str(addr), buffer_type=bt, max_size_per_bank=str(size), device_id=str(dev)),
    )


def _free(addr, bt="0", dev=0):
    return dict(node_type="buffer_deallocate", params=dict(address=str(addr), buffer_type=bt, device_id=str(dev)))


def _op(name, lvl=0):
    return dict(node_type="function_start", params=dict(name=name), stacking_level=lvl)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(
        TO,
        "_STATE",
        {"installed": False, "scratch": {}, "open": [], "reports": [], "checks": 0, "base": {}, "probe": None},
    )


def test_scratch_is_allocated_and_freed_inside():
    g = [
        _free(9000),  # (freed in the span, allocated before it: the caller's, not scratch)
        _op("ttnn::matmul"),
        dict(_alloc(1000, 256), stacking_level=1),
        _op("ttnn::add"),
        dict(_alloc(2000, 512, bt="1"), stacking_level=1),
        _alloc(3000, 128),  # (kept: an output, not scratch)
        _free(1000),
        _free(2000, bt="1"),
        _alloc(1000, 256),  # (the same range again: merged)
        _free(1000),
        _alloc(4000, 64, bt="4"),  # (TRACE buffer type: ignored)
        _free(4000, bt="4"),
    ]
    sc = TO.scratch_of(g)
    assert [(s["type"], s["lo"], s["hi"], s["op"]) for s in sc] == [
        ("DRAM", 1000, 1256, "ttnn::matmul"),
        ("L1", 2000, 2512, "ttnn::add"),
    ]
    g2 = [
        _op("ttnn::slice", 0),
        _op("tt::tt_metal::create_device_tensor", 1),
        dict(_alloc(7000, 64), stacking_level=2),
        _free(7000),
    ]
    assert TO.scratch_of(g2)[0]["op"] == "ttnn::slice > tt::tt_metal::create_device_tensor"


def test_blocks_and_overlaps():
    table = [
        dict(address="0", size="1000", allocated="yes"),
        dict(address="1000", size="200", allocated="no"),
        dict(address="1200", size="100", allocated="yes"),
    ]
    assert TO.blocks_of(table, base=64) == [(64, 1064), (1264, 1364)]
    sc = [dict(type="DRAM", lo=1064, hi=1264, op="x"), dict(type="L1", lo=0, hi=5000, op="y")]
    blocks = {"DRAM": TO.blocks_of(table, base=64), "L1": []}
    assert TO.overlaps(sc, blocks) == []  # (adjacent on both sides: no overlap; L1 empty)
    blocks["DRAM"].append((1200, 1300))
    hits = TO.overlaps(sc, blocks)
    assert [(s["type"], b) for s, b in hits] == [("DRAM", (1200, 1300))]


class _FakeTtnn:
    """the trace / graph / memory-view entry points the wrappers use"""

    class BufferType:
        DRAM, L1 = "DRAM", "L1"

    def __init__(self):
        self.calls, self.blocks, self._graph = [], {"DRAM": [], "L1": []}, None
        outer = self

        class _G:
            class RunMode:
                NORMAL = "normal"

            @staticmethod
            def begin_graph_capture(mode):
                outer._graph = []

            @staticmethod
            def end_graph_capture():
                g, outer._graph = outer._graph, None
                return g

        self.graph = _G

    def begin_trace_capture(self, device, cq_id=0):
        self.calls.append("begin")
        return 7

    def end_trace_capture(self, device, tid, cq_id=0):
        self.calls.append("end")

    def execute_trace(self, device, tid, cq_id=0, blocking=False):
        self.calls.append(("execute", tid))

    def get_memory_view(self, device, bt):
        table = [dict(address=str(lo), size=str(hi - lo), allocated="yes") for lo, hi in self.blocks[bt]]
        return types.SimpleNamespace(block_table=table)

    def get_allocator_base_address(self, device, bt):
        return 0

    DRAM_MEMORY_CONFIG, TILE_LAYOUT, bfloat16 = "dram", "tile", "bf16"

    @staticmethod
    def Shape(x):
        return x

    def allocate_tensor_on_device(self, *a, **k):
        self.blocks["DRAM"].append((50000, 60000))  # (the probe lands in an allocated block)
        return types.SimpleNamespace(buffer_address=lambda: 50000)

    def deallocate(self, t):
        self.blocks["DRAM"].remove((50000, 60000))


def test_wrappers_log_and_strict(monkeypatch):
    t, dev, logs = _FakeTtnn(), object(), []
    monkeypatch.setenv("PONE_TRACE_OVERLAP", "log")
    assert TO.install(t, log=logs.append)
    tid = t.begin_trace_capture(dev, cq_id=0)
    t._graph += [_alloc(1000, 256), _free(1000)]  # (the capture's ops: one scratch buffer)
    t.end_trace_capture(dev, tid, cq_id=0)
    t.execute_trace(dev, tid, cq_id=0, blocking=False)  # (nothing allocated over it)
    assert TO.summary()["overlaps"] == 0 and TO.summary()["checks"] == 1
    t.blocks["DRAM"] = [(1100, 1200)]  # (a buffer allocated after the capture, inside its scratch)
    t.execute_trace(dev, tid, cq_id=0, blocking=False)
    assert TO.summary()["overlaps"] == 1 and any("PONE_TRACE_OVERLAP {" in str(x) for x in logs)
    assert t.calls.count(("execute", 7)) == 2  # (log mode: the replay still runs)
    monkeypatch.setenv("PONE_TRACE_OVERLAP", "strict")
    with pytest.raises(RuntimeError, match="over its scratch"):
        t.execute_trace(dev, tid, cq_id=0, blocking=False)
    assert t.calls.count(("execute", 7)) == 2  # (strict: refused before the replay)
    t.blocks["L1"] = [(1000, 1256)]  # (another buffer type at the same addresses: no overlap)
    t.blocks["DRAM"] = []
    t.execute_trace(dev, tid, cq_id=0, blocking=False)


def test_off_installs_nothing(monkeypatch):
    t = _FakeTtnn()
    monkeypatch.delenv("PONE_TRACE_OVERLAP", raising=False)
    orig = t.execute_trace
    assert TO.install(t) is False and t.execute_trace == orig


def test_view_failure_disables_the_check_not_the_run(monkeypatch):
    t, dev, logs = _FakeTtnn(), object(), []
    monkeypatch.setenv("PONE_TRACE_OVERLAP", "strict")
    TO.install(t, log=logs.append)
    tid = t.begin_trace_capture(dev)
    t._graph += [_alloc(1000, 256), _free(1000)]
    t.end_trace_capture(dev, tid)

    def boom(device, bt):
        raise TypeError("no memory view for this device type")

    t.get_memory_view = boom
    t.execute_trace(dev, tid)
    t.execute_trace(dev, tid)
    assert t.calls.count(("execute", 7)) == 2 and TO.summary()["disabled"] and TO.summary()["checks"] == 0
    assert sum("disabled" in str(x) for x in logs) == 1


def test_kept_buffers_reported_not_counted_as_hazards(monkeypatch):
    """a buffer allocated inside the capture and alive after it (a TRACE_SAFE leak) is reported as PONE_TRACE_KEPT with its op; at
    the replays the allocator block that IS it is the trace's own memory, not a hazard; another block over the scratch still is
    """
    t, dev, logs = _FakeTtnn(), object(), []
    monkeypatch.setenv("PONE_TRACE_OVERLAP", "log")
    TO.install(t, log=logs.append)
    tid = t.begin_trace_capture(dev)
    t._graph += [
        _op("ttnn::matmul"),
        dict(_alloc(1000, 4096), stacking_level=1),
        _free(1000),
        _op("ttnn::zeros"),
        dict(_alloc(1000, 1024), stacking_level=1),
    ]
    t.end_trace_capture(dev, tid)
    assert any("PONE_TRACE_KEPT" in str(x) and "ttnn::zeros" in str(x) for x in logs)
    t.blocks["DRAM"] = [(1000, 2024)]  # (the kept buffer itself)
    t.execute_trace(dev, tid)
    assert TO.summary()["overlaps"] == 0 and TO.summary()["kept"]["7"] == [("DRAM", 1000, 1024, "ttnn::zeros")]
    t.blocks["DRAM"] = [(1000, 2024), (3000, 3100)]  # (+ a post-capture block over the scratch [1000, 5096))
    t.execute_trace(dev, tid)
    assert TO.summary()["overlaps"] == 1


def test_a_block_over_a_kept_range_that_is_not_the_kept_buffer_is_a_hazard(monkeypatch):
    """a kept buffer freed after its capture leaves an address the trace still writes: a different block there is a hazard"""
    t, dev = _FakeTtnn(), object()
    monkeypatch.setenv("PONE_TRACE_OVERLAP", "log")
    TO.install(t, log=lambda *a: None)
    tid = t.begin_trace_capture(dev)
    t._graph += [_alloc(1000, 1024)]  # (kept: never freed in the span)
    t.end_trace_capture(dev, tid)
    t.blocks["DRAM"] = [(1000, 1512)]  # (the kept buffer is gone; another, smaller block sits on its range)
    t.execute_trace(dev, tid)
    assert TO.summary()["overlaps"] == 1
