"""CPU: ChunkTracer control flow with a fake ttnn / model (no device): eligibility, settle -> capture -> replay, fixed-tensor copies before the replay,
LRU eviction, capture failure / holes -> eager for that key (with the engram rows restored), Keep holding DRAM frees, position-independent keys."""
import types

from pf_two_node import chunk_trace as CT


class T:  # fake tensor
    def __init__(self, name, dram=True):
        self.name, self.dram, self.alive = name, dram, True

    def is_allocated(self):
        return self.alive

    def memory_config(self):
        return types.SimpleNamespace(buffer_type="DRAM" if self.dram else "L1")

    def __repr__(self):
        return self.name


class FakeTtnn:
    BufferType = types.SimpleNamespace(DRAM="DRAM")
    DRAM_MEMORY_CONFIG = "dram"

    def __init__(self, fail_capture=False, graph=None):
        self.log, self.n, self.fail, self.graph_nodes = [], 0, fail_capture, graph or []
        g = types.SimpleNamespace(begin_graph_capture=lambda mode: self.log.append(("graph_begin",)), end_graph_capture=lambda: self.graph_nodes)
        self._ttnn = types.SimpleNamespace(graph=g)
        self.graph = types.SimpleNamespace(RunMode=types.SimpleNamespace(NORMAL=0))

    def begin_trace_capture(self, mesh, cq_id=0):
        self.n += 1
        self.log.append(("begin", self.n))
        if self.fail:
            raise RuntimeError("Cannot load new binaries during trace capture")
        return self.n

    def end_trace_capture(self, mesh, tid, cq_id=0):
        self.log.append(("end", tid))

    def execute_trace(self, mesh, tid, cq_id=0, blocking=True):
        self.log.append(("exec", tid))

    def release_trace(self, mesh, tid):
        self.log.append(("release", tid))

    def clone(self, t, memory_config=None):
        return T(f"clone({t})")

    def copy(self, a, b):
        self.log.append(("copy", a.name, b.name))

    def deallocate(self, t, *a, **k):
        t.alive = False
        self.log.append(("free", t.name))


class FakeModel:
    def __init__(self):
        self._engram_dev, self.freed, self.layers_run = {}, [], 0

    def engram_on(self):
        return False

    def wait_engram(self):
        pass

    def take_engram_rows(self, layer):
        return self._engram_dev.pop(layer)

    def free(self, h):
        self.freed.append(h)


class Tracer(CT.ChunkTracer):
    """host/device halves replaced by fakes that record what the real ones would do."""

    def host_half(self, inp, slot, start, end, last, write_start, req_ids=None):
        self.rt.model._engram_dev = {1: T(f"rows1@{start}"), 14: T(f"rows14@{start}")}  # begin_chunk's uploads (new tensors per chunk)
        self.ttnn.log.append(("host_half", slot, start))
        return "st", end, None

    def device_half(self, st, inp, start, run_end, ids):
        m = self.rt.model
        r1, r14 = m.take_engram_rows(1), m.take_engram_rows(14)
        self.ttnn.log.append(("device_half", inp.name, r1.name, r14.name))
        CT.Keep  # noqa
        self.ccl._DEALLOC[0](T("tmp_dram"))  # a DRAM temp freed inside the forward
        self.ttnn.deallocate(T("tmp_l1", dram=False))
        return T("h_out")


def mk(**kw):
    tt = FakeTtnn(**{k: v for k, v in kw.items() if k in ("fail_capture", "graph")})
    ccl = types.SimpleNamespace(_DEALLOC=[tt.deallocate])
    rt = types.SimpleNamespace(model=FakeModel(), gap_feed=None)
    tr = Tracer(rt, None, "mesh", 5120, ttnn=tt, ccl=ccl, settle=kw.get("settle", 2), max_traces=kw.get("max_traces", 2), posindep=kw.get("posindep", False), log=lambda s: None)
    return tr, tt


def test_eligibility():
    tr, _ = mk()
    assert tr.eligible(5120, 10240, False) and tr.eligible(51200, 56320, False)
    assert not tr.eligible(0, 5120, False)  # start 0: its own kind
    assert not tr.eligible(5120, 10240, True) and not tr.eligible(5120, 10240, None)  # tail / not told
    assert not tr.eligible(5120, 9000, False) and not tr.eligible(5152, 10272, False)  # partial / unaligned
    assert not tr.handle(T("inp"), None, 0, 0, 5120, False, None) and tr.stats["ineligible"] == 1


def test_settle_capture_replay_order():
    tr, tt = mk(settle=2)
    args = (None, 3, 10240, 15360, False, None)
    assert not tr.handle(T("inp0"), *args) and not tr.handle(T("inp1"), *args)  # 2 eager settle runs
    assert tr.handle(T("inp2"), *args)  # capture + run
    kinds = [x[0] for x in tt.log if x[0] != "free"]
    assert kinds[:6] == ["host_half", "graph_begin", "begin", "device_half", "end", "exec"], kinds
    dh = [x for x in tt.log if x[0] == "device_half"][0]
    assert dh[1] == "clone(inp2)" and dh[2] == "clone(rows1@10240)"  # the capture reads the FIXED tensors
    assert tr.stats["captured"] == 1 and len(tr.traces) == 1
    # Keep: the DRAM temp freed inside the capture was HELD (not freed), the L1 one freed
    assert ("free", "tmp_dram") not in tt.log and ("free", "tmp_l1") in tt.log
    assert tr.ccl._DEALLOC[0] == tt.deallocate or tr.ccl._DEALLOC[0].__func__ is FakeTtnn.deallocate  # restored
    n0 = len(tt.log)
    assert tr.handle(T("inp3"), *args)  # replay
    rep = tt.log[n0:]
    assert [x[0] for x in rep] == ["host_half", "copy", "copy", "free", "copy", "free", "exec"], rep
    assert rep[1] == ("copy", "inp3", "clone(inp2)") and rep[2][2] == "rows1@10240"  # ids then rows into the fixed tensors, then the replay
    assert tr.stats["replayed"] == 1


def test_lru_eviction_and_key_by_start():
    tr, tt = mk(settle=0, max_traces=2)
    for s in (5120, 10240, 15360):
        assert tr.handle(T(f"i{s}"), None, 0, s, s + 5120, False, None)
    assert tr.stats["captured"] == 3 and tr.stats["evicted"] == 1 and ("release", 1) in tt.log
    assert list(tr.traces) == [(0, 10240, 15360), (0, 15360, 20480)]
    tr2, _ = mk(settle=0, posindep=True)
    tr2.handle(T("a"), None, 0, 5120, 10240, False, None)
    tr2.handle(T("b"), None, 0, 10240, 15360, False, None)
    assert tr2.stats["captured"] == 1 and tr2.stats["replayed"] == 1  # one trace for every start (only valid once the model's values are device-resident)


def test_capture_failure_falls_back_eager_with_rows():
    tr, tt = mk(settle=0, fail_capture=True)
    assert tr.handle(T("inp"), None, 1, 5120, 10240, False, None)  # ran here, eager after the failed capture
    dh = [x for x in tt.log if x[0] == "device_half"]
    assert len(dh) == 1 and dh[0][1] == "inp" and dh[0][2] == "rows1@5120"  # eager on the REAL input with the restored rows
    assert tr.stats["capture_failed"] == 1 and (1, 5120, 10240) in tr.bad
    assert not tr.handle(T("inp"), None, 1, 5120, 10240, False, None)  # that key stays eager (the caller runs it)


def test_holes_refuse_the_trace():
    nodes = [{"node_type": "buffer_allocate", "params": {"device_id": 0, "address": 4096, "type": "DRAM", "size": 64}},
             {"node_type": "buffer_deallocate", "params": {"device_id": 0, "address": 4096, "type": "DRAM"}}]
    assert CT.holes(nodes) == [(4096, 64)]
    tr, tt = mk(settle=0, graph=nodes)
    assert tr.handle(T("inp"), None, 2, 5120, 10240, False, None)
    assert tr.stats["capture_failed"] == 1 and not tr.traces and ("release", 1) in tt.log


if __name__ == "__main__":
    for f in (test_eligibility, test_settle_capture_replay_order, test_lru_eviction_and_key_by_start, test_capture_failure_falls_back_eager_with_rows, test_holes_refuse_the_trace):
        f()
        print(f.__name__, "ok")
