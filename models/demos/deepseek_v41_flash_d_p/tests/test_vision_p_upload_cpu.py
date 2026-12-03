# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""CPU (fake ttnn): the ordering of P_VIS's override upload (tt/vision_p.py VisionP). Required:
  * the image rows go up on CQ 1 from the worker thread, never from the main thread: index, keep index, table, then
    record_event(1) = ready;
  * the selector (read by every MoE head of the chunk) goes on CQ 0 from the main thread, in begin;
  * the override waits for ``ready`` on CQ 0 (a device wait, not a host one), reads the buffers (two embeddings), then
    record_event(0) = free;
  * the next upload waits for ``free`` on CQ 1 before its first copy; a prefetch asked for before the current image
    chunk's override was enqueued is held until it is;
  * P_VIS_UPLOAD_CQ=0: the copies on CQ 0 (cq_id None) and no events;
  * text chunks upload nothing; the selector is reset once after an image chunk.
"""

import sys
import threading
import types

import pytest
import torch


class _T:
    n = 0

    def __init__(self, name, shape=None):
        _T.n += 1
        self.name, self.shape, self.addr = name, shape, 4096 * _T.n

    def buffer_address(self):
        return self.addr

    def is_allocated(self):
        return True


class FakeTtnn(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.log = []
        self.int32, self.uint32, self.bfloat16, self.float32 = "int32", "uint32", "bf16", "fp32"
        self.TILE_LAYOUT, self.ROW_MAJOR_LAYOUT, self.DRAM_MEMORY_CONFIG = "TILE", "RM", "DRAM"
        self.bringup = types.SimpleNamespace(embedding=self._embedding)
        self._ev = 0

    def _rec(self, *e):
        self.log.append((threading.current_thread().name.startswith("pvis-upload"),) + e)

    def ReplicateTensorToMesh(self, mesh):
        return "rep"

    def ShardTensor2dMesh(self, mesh, mesh_shape=None, dims=None):
        return ("shard", dims)

    def from_torch(self, t, dtype=None, layout=None, device=None, memory_config=None, mesh_mapper=None):
        return _T(("host" if device is None else "dev", tuple(t.shape), dtype), tuple(t.shape))

    def to_device(self, h, mesh, memory_config=None):
        return _T(("dev",) + h.name[1:], h.shape)

    def copy_host_to_device_tensor(self, h, d, cq_id=None):
        self._rec("copy", d.addr, cq_id)

    def record_event(self, mesh, cq):
        if cq >= mesh.cqs:
            raise RuntimeError(f"CQ {cq} not open")
        self._ev += 1
        self._rec("record", cq, self._ev)
        return ("ev", cq, self._ev)

    def wait_for_event(self, cq, ev):
        self._rec("wait", cq, ev)

    def _embedding(self, i, t, **kw):
        self._rec("embedding", t.addr)
        return _T("emb")

    def reshape(self, t, shape):
        return t

    def Shape(self, s):
        return tuple(s)

    def allocate_tensor_on_device(self, shape, dtype, layout, mesh, memory_config=None):
        return _T(("slot", tuple(shape)), tuple(shape))

    def pad(self, t, padding, value=0.0):
        assert isinstance(padding, list), "ttnn.pad takes a list of (before, after) pairs"
        self._rec("pad", tuple(padding[2]))
        return _T("padded")

    def mesh_partition(self, t, dim=None, cluster_axis=None, memory_config=None):
        self._rec("mesh_partition", dim, cluster_axis)
        return _T("part")

    def slice(self, t, starts, ends, **kw):
        self._rec("slice", tuple(starts), tuple(ends))
        return _T("slice")

    def to_layout(self, t, layout, memory_config=None):
        return _T("rm")

    def concat(self, ts, dim=0, memory_config=None, output_tensor=None):
        assert output_tensor is None, "concat's output_tensor is unsupported on this tree (concat.cpp TT_FATAL)"
        self._rec("concat", len(ts))
        return _T("wave")

    def copy(self, a, b):
        self._rec("copy_into", b.addr)
        return b

    def multiply(self, a, b, memory_config=None):
        self._rec("multiply")
        return _T("mul")

    def add(self, a, b, memory_config=None):
        self._rec("add")
        return _T("add")

    def deallocate(self, t):
        pass

    def synchronize_device(self, mesh):
        pass


class FakeMesh:
    shape = (4, 8)

    def __init__(self, cqs=2):
        self.cqs = cqs


@pytest.fixture
def vp(monkeypatch):
    fake = FakeTtnn()
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    from models.demos.deepseek_v41_flash_d_p.tt import cores
    from models.demos.deepseek_v41_flash_d_p.tt import vision_p as VP

    monkeypatch.setattr(cores, "max_grid", lambda *a, **k: None)
    return fake, VP


def _vp(VP, cqs=2):
    model = types.SimpleNamespace(mesh=FakeMesh(cqs), cfg=types.SimpleNamespace(dim=64), chunk=1024, engram={})
    return VP.VisionP(types.SimpleNamespace(model=model), [1024], log=lambda m: None)


def _vc(VP, spans, start=0):
    m = torch.zeros(1024, dtype=torch.bool)
    for o, k in spans:
        m[o : o + k] = True
    return VP.VisChunk(start, 1024, m, torch.ones(int(m.sum()), 64, dtype=torch.bfloat16))


def _from(log, k):
    return [e for e in log[k:]]


def test_upload_on_cq1_from_the_worker_ordered_by_events(vp):
    fake, VP = vp
    V = _vp(VP)
    assert V.cq_up == 1
    sel, (d_idx, d_idx2, tables) = V.sel.addr, V.ov[256]
    k0 = len(fake.log)
    vc = _vc(VP, [(10, 40)])
    V.begin(vc, 0)
    log = _from(fake.log, k0)
    worker = [e for e in log if e[0]]
    main = [e for e in log if not e[0]]
    # the worker: three copies on CQ 1 (no free event yet: the first upload), then the ready event on CQ 1
    assert [e[1:] for e in worker][:3] == [
        ("copy", d_idx.addr, 1),
        ("copy", d_idx2.addr, 1),
        ("copy", tables[128].addr, 1),
    ]
    assert len(worker) == 4 and worker[3][1:3] == ("record", 1)
    ready = ("ev", 1, worker[3][3])
    # the main thread: only the selector, on CQ 0
    assert [e[1:] for e in main] == [("copy", sel, None)]
    k1 = len(fake.log)
    V.override(_T("e"))
    ov = [e[1:] for e in _from(fake.log, k1)]
    assert ov[0] == ("wait", 0, ready)  # (CQ0 waits for the upload's ready event)
    assert ov[1][0] == "embedding" and ov[2][0] == "embedding"
    assert ov[3][:2] == ("record", 0)  # (free: after the two reads)
    free = ("ev", 0, ov[3][2])
    V.end()
    # the next image chunk: its upload waits for ``free`` on CQ 1 before the first copy
    k2 = len(fake.log)
    V.prefetch(_vc(VP, [(300, 200)]))  # (200 rows in SP row 1: the 256 bucket)
    V.begin(V._job[0], 0)
    w2 = [e[1:] for e in _from(fake.log, k2) if e[0]]
    assert w2[0] == ("wait", 1, free) and w2[1][0] == "copy" and w2[3] == ("copy", tables[256].addr, 1)


def test_a_prefetch_before_the_override_is_held_until_it(vp):
    fake, VP = vp
    V = _vp(VP)
    a, b = _vc(VP, [(10, 40)]), _vc(VP, [(100, 10)])
    V.begin(a, 0)
    V.prefetch(b)  # (a's override has not read the buffers yet)
    assert V._deferred is b and V._job is None
    k = len(fake.log)
    V.override(_T("e"))
    V._job[1].result()
    log = [e[1:] for e in _from(fake.log, k)]
    rec0 = next(i for i, e in enumerate(log) if e[:2] == ("record", 0))
    first_worker_copy = next(i for i, e in enumerate(log) if e[0] == "wait" and e[1] == 1)
    assert rec0 < first_worker_copy  # (b's upload starts after a's free event, and waits for it on CQ 1)
    assert log[first_worker_copy] == ("wait", 1, ("ev", 0, log[rec0][2]))


def test_text_chunks_upload_nothing_and_reset_the_selector_once(vp):
    fake, VP = vp
    V = _vp(VP)
    sel = V.sel.addr
    V.begin(_vc(VP, [(10, 40)]), 0)
    V.override(_T("e"))
    V.end()
    k = len(fake.log)
    V.begin(None, 0)  # (the first text chunk after an image chunk: the selector back to all-text)
    V.begin(None, 0)
    V.begin(VP.VisChunk.from_seq(None, 0, 1024), 0)
    assert [e[1:] for e in _from(fake.log, k)] == [("copy", sel, None)]
    assert V.override("e_text") == "e_text"


def test_single_queue_uploads_on_cq0_without_events(vp, monkeypatch):
    fake, VP = vp
    monkeypatch.setenv("P_VIS_UPLOAD_CQ", "0")
    V = _vp(VP)
    assert V.cq_up is None
    V.begin(_vc(VP, [(10, 40)]), 0)
    V.override(_T("e"))
    assert not any(e[1] in ("record", "wait") for e in fake.log)
    assert all(e[3] is None for e in fake.log if e[1] == "copy")
    assert any(e[0] for e in fake.log if e[1] == "copy")  # (still off the main thread)
    V2 = _vp(VP, cqs=1)
    monkeypatch.setenv("P_VIS_UPLOAD_CQ", "1")
    assert _vp(VP, cqs=1).cq_up is None and V2.cq_up is None  # (a mesh with one CQ: CQ0)


def _slots(V, k=2, nt_max=64):
    V.delim4 = _T("delim4")
    V.alloc_slots(k, nt_max)


def test_device_path_uploads_only_index_maps_on_the_main_thread(vp, monkeypatch):
    """the tower's output is on the mesh (wave_sink -> a pool slot): begin uploads ONE fused index map on CQ 0 from the
    main thread (25 KB a chip), no worker job, no event; the override slices it and reads the slot"""
    fake, VP = vp
    from models.demos.deepseek_v41_flash_d_p.tt import ccl

    monkeypatch.setattr(ccl, "all_gather", lambda t, dim, axis, **k: (fake._rec("all_gather", dim, axis), _T("g"))[1])
    V = _vp(VP)
    _slots(V, 2, 64)
    k0 = len(fake.log)
    V.wave_sink(_T("tower_out"), [(0, "imgA", 40), (2, "imgB", 10)], 64)
    sink = [e[1:] for e in _from(fake.log, k0)]
    assert sink == [("mesh_partition", 3, 1), ("all_gather", 2, 0), ("concat", 2), ("copy_into", V._slots[0].addr)]
    assert V._rows_of == {"imgA": (0, VP.WAVE_HEAD), "imgB": (0, VP.WAVE_HEAD + 2 * 64)}
    m = torch.zeros(1024, dtype=torch.bool)
    m[100:142] = True  # (image A: start, 40 aligner rows, end)
    rel = torch.tensor([VP.DELIM_START] + list(range(40)) + [VP.DELIM_END])
    vc = VP.VisChunk(0, 1024, m, torch.ones(42, 64, dtype=torch.bfloat16), ["imgA"] * 42, rel)
    V.prefetch(vc)
    assert V._job is None  # (nothing to upload from the host)
    k1 = len(fake.log)
    V.begin(vc, 0)
    log = _from(fake.log, k1)
    assert not any(e[0] for e in log)  # (no worker)
    assert [e[1:] for e in log] == [("copy", V.sel.addr, None), ("copy", V.dov[256].addr, None)]  # (ONE index upload)
    assert V.path == "device"
    k2 = len(fake.log)
    V.override(_T("e"))
    ov = [e[1:] for e in _from(fake.log, k2)]
    assert not any(e[0] == "wait" for e in ov) and [e[0] for e in ov].count("embedding") == 2
    assert [e[1:] for e in ov if e[0] == "slice"] == [
        ((0, 0), (1, 256)),
        ((0, 256), (1, 512)),
    ]  # (keep map, wave 0's map)
    calls = []
    orig = VP.pack_wave_index
    monkeypatch.setattr(VP, "pack_wave_index", lambda *a: (calls.append(1), orig(*a))[1])
    vc2 = VP.VisChunk(0, 1024, m, torch.ones(42, 64, dtype=torch.bfloat16), ["imgA"] * 42, rel)
    V.prefetch(vc2)
    V.begin(vc2, 0)
    assert len(calls) == 1  # (prefetch and begin pack the chunk once)
    V.override(_T("e"))
    V.end()
    V.new_step(live_keys={"imgB"})  # (image A's request is over; B still lives: the slot stays, A's rows go)
    assert V._rows_of == {"imgB": (0, VP.WAVE_HEAD + 128)} and V._dev_index(vc) is None
    V.begin(vc, 0)
    assert V.path == "host" and V.stats["chunk_host_path"] == 1 and V.stats["chunk_device_path"] == 2


def test_wave_slots_live_for_their_requests_and_fall_back_when_full(vp, monkeypatch):
    fake, VP = vp
    from models.demos.deepseek_v41_flash_d_p.tt import ccl

    monkeypatch.setattr(ccl, "all_gather", lambda t, dim, axis, **k: _T("g"))
    V = _vp(VP)
    _slots(V, 2, 1024)
    k0 = len(fake.log)
    V.wave_sink(_T("o"), [(0, "a", 1)], 64)  # (a small wave: padded to the slot's 1024 rows a mesh row)
    assert [e[1:] for e in _from(fake.log, k0)][0] == ("pad", (0, 1024 - 64))
    assert V._rows_of["a"] == (0, VP.WAVE_HEAD)
    V.wave_sink(_T("o"), [(0, "b", 1), (1, "c", 1)], 1024)
    assert V._rows_of["c"] == (1, VP.WAVE_HEAD + 1024)
    V.wave_sink(_T("o"), [(0, "d", 1)], 64)  # (both slots held by live images: host path, counted)
    assert "d" not in V._rows_of and V.stats["wave_fallback"] == 1
    V.new_step(live_keys={"a", "b", "c"})  # (all still live: nothing freed)
    assert set(V._rows_of) == {"a", "b", "c"}
    V.new_step(live_keys={"b"})  # (a's request over: slot 0 free; c's over: slot 1 keeps b)
    assert set(V._rows_of) == {"b"} and V._slot_keys[0] == set() and V._slot_keys[1] == {"b"}
    V.wave_sink(_T("o"), [(0, "d", 1)], 64)
    assert V._rows_of["d"][0] == 0 and V.stats["wave_slot_used"] == 3
    V.new_step(live_keys=None)  # (no live set given: nothing freed)
    assert set(V._rows_of) == {"b", "d"}


def test_replica_check_flags_a_column_that_differs(vp, monkeypatch):
    """V1 (vision bug 1): the column copies of a mesh row's all-reduced tower output must be bit-identical"""
    fake, VP = vp
    V = _vp(VP)
    rows = torch.randn(4 * 8, 16, 64).to(torch.bfloat16)  # (chip r * 8 + c: rows of mesh row r)
    for r in range(4):
        rows[r * 8 : r * 8 + 8] = rows[r * 8]
    rows[2 * 8 + 5, 3, 7] += 1  # (mesh row 2, column 5 differs in one value)
    fake.get_device_tensors = lambda t: list(range(32))
    fake.to_torch = lambda d: rows[d]
    bad = V.replica_check(_T("out"), [(0, "a", 16), (2, "b", 16)])
    assert bad == [(2, 5)] and V.stats["replica_mismatch"] == 1
    assert V.replica_check(_T("out"), [(0, "a", 16), (2, "b", 3)]) == []  # (only the real rows are compared)
