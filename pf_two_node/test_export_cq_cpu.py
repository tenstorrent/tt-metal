"""CPU: ordering of the export reads on a second command queue (fake ttnn). Required order per chunk: slices (CQ0, by start_layer) -> record_event(0) ->
wait_for_event(1, ev0) -> every from_device(queue_id=1) -> record_event(1); with read_cq=None: one event on CQ0 and no CQ1 traffic."""
import sys
import types

from pf_two_node import export as X


class FakeTtnn(types.ModuleType):
    def __init__(self):
        super().__init__("ttnn")
        self.log = []

    def record_event(self, mesh, cq):
        e = ("ev", len(self.log), cq)
        self.log.append(("record_event", cq))
        return e

    def wait_for_event(self, cq, ev):
        self.log.append(("wait_for_event", cq, ev[2]))

    def from_device(self, t, blocking=True, queue_id=None):
        self.log.append(("from_device", t, queue_id, blocking))
        return ("host", t)

    def get_device_tensors(self, t):
        return [("dev0", t)]


class FakeReader(X.TtnnReader):
    def __init__(self):  # no contract
        pass


def _handles(reader, ttnn, defer):
    # what start_layer builds, without a device: two hist entries and one snapshot
    h = {"layer": 2, "cs": 0, "ce": 5120, "hist": [], "snap": None}
    for n in range(2):
        sl = f"slice{n}"
        h["hist"].append([1, 0, sl, None if defer else ttnn.from_device(sl, blocking=False)])
    h["snap"] = ["snapsl", None if defer else ttnn.from_device("d0", blocking=False), "d0"]
    return [h]


def test_second_queue_order():
    t = FakeTtnn()
    sys.modules["ttnn"] = t
    r = FakeReader()
    hs = _handles(r, t, True)
    assert t.log == []  # deferred: nothing issued by start_layer
    ev0, ev1 = X.chunk_export_events(t, "mesh", r, hs, 1)
    kinds = [x[0] for x in t.log]
    assert kinds == ["record_event", "wait_for_event", "from_device", "from_device", "from_device", "record_event"], t.log
    assert t.log[0] == ("record_event", 0) and t.log[1] == ("wait_for_event", 1, 0)
    assert all(x[2] == 1 for x in t.log if x[0] == "from_device")
    assert t.log[-1] == ("record_event", 1) and ev0 is not ev1
    assert all(e[3] is not None for e in hs[0]["hist"]) and hs[0]["snap"][1] is not None


def test_default_single_queue():
    t = FakeTtnn()
    sys.modules["ttnn"] = t
    r = FakeReader()
    hs = _handles(r, t, False)
    n0 = len(t.log)
    ev0, ev1 = X.chunk_export_events(t, "mesh", r, hs, None)
    assert ev0 is ev1 and t.log[n0:] == [("record_event", 0)]
    assert all(x[2] is None for x in t.log if x[0] == "from_device")


if __name__ == "__main__":
    test_second_queue_order()
    test_default_single_queue()
    print("OK")
