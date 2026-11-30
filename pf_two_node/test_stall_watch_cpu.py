"""CPU test of pf_two_node/stall_watch.py: a GIL held for longer than P_STALL_S dumps every stack; an arrival lag above P_STALL_LAG_S dumps too."""
import os
import sys
import time


def test_gil_stall_dumps_stacks(tmp_path, monkeypatch):
    monkeypatch.setenv("P_STALL_S", "1")
    from pf_two_node import stall_watch as SW

    SW._f = None
    path = tmp_path / "stall.txt"
    SW.start(str(path))
    time.sleep(1.5)  # heartbeat runs: nothing dumped
    assert path.read_text() == ""
    old = sys.getswitchinterval()
    sys.setswitchinterval(5.0)  # the busy loop keeps the GIL: the heartbeat cannot re-arm
    try:
        t0 = time.perf_counter()
        x = 0
        while time.perf_counter() - t0 < 3.0:
            x += 1
    finally:
        sys.setswitchinterval(old)
    time.sleep(0.5)
    txt = path.read_text()
    assert "Thread" in txt or "thread" in txt, repr(txt[:300])


def test_arrival_lag_logs_and_dumps(tmp_path, monkeypatch):
    from pf_two_node import stall_watch as SW

    path = tmp_path / "lag.txt"
    SW._f = open(path, "a", buffering=1)
    out = []
    SW.note_arrival_lag(7, 0.2, log=out.append)
    assert out == []
    SW.note_arrival_lag(8, 27.0, log=out.append)
    assert out and "ARRIVAL_LAG rid=8" in out[0] and "ARRIVAL_LAG rid=8" in path.read_text()
