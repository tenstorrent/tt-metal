"""CPU: P request queue order (p_queue_order.py): FIFO by default, shortest-delta-first with aging, aborts first, depth logged."""
import json
import struct
import threading

from pf_two_node import p_queue_order as Q

T_REQ, T_ABORT = 1, 9


class FakeSender:
    def __init__(self):
        self.cv, self.events, self.err = threading.Condition(), [], None


def req(rid, n, d_hit=0, align=512):
    meta = json.dumps({"request_id": rid, "n": n, "cap_align": align, "d_hit": d_hit, "mode": "exact"}).encode()
    return (T_REQ, rid, struct.pack("<I", len(meta)) + meta + b"\0" * 8)


def pick_all(s, sdf, clock, age=2000.0):
    seen, cache, out, logs = {}, {}, [], []
    while s.events:
        out.append(Q.wait_best(s, {T_REQ, T_ABORT}, 1, T_ABORT, seen, cache, age, sdf, log=logs.append, clock=clock)[1])
    return out, logs


def test_est_work():
    assert Q.est_work({"n": 100000, "cap_align": 512, "d_hit": 0}) == 99840
    assert Q.est_work({"n": 100000, "cap_align": 512, "d_hit": 99328}) == 512


def test_fifo_when_off_and_sdf_orders_smallest_first():
    s = FakeSender()
    s.events += [req(1, 300000), req(2, 40000, 30000), req(3, 40000, 39000), req(4, 80000, 0)]
    out, logs = pick_all(s, False, lambda: 0.0)
    assert out == [1, 2, 3, 4] and "depth=4" in logs[0] and "sdf=0" in logs[0]
    s.events += [req(1, 300000), req(2, 40000, 30000), req(3, 40000, 39000), req(4, 80000, 0)]
    out, logs = pick_all(s, True, lambda: 0.0)
    assert out == [3, 2, 4, 1] and "depth=4" in logs[0] and "sdf=1" in logs[0]


def test_aging_lets_a_giant_overtake_and_aborts_go_first():
    s = FakeSender()
    seen, cache, logs = {}, {}, []
    clock = [0.0]

    def pick():
        return Q.wait_best(s, {T_REQ, T_ABORT}, 1, T_ABORT, seen, cache, 2000.0, True, log=logs.append, clock=lambda: clock[0])

    s.events += [req(1, 600000), req(2, 20000, 19000)]
    assert pick()[1] == 2  # small first at t=0 (the giant is first seen here)
    clock[0] = 400.0  # the giant has waited 400 s: aging 2000 tok/s x 400 s = 800k > 600k
    s.events += [req(3, 20000, 19000)]
    assert pick()[1] == 1  # the giant overtakes the new small request
    s.events += [req(4, 30000, 0), (T_ABORT, 9, b"x")]
    assert pick()[0] == T_ABORT  # aborts first


def test_resend_goes_first_in_fifo_and_sdf(monkeypatch):
    """pfrate 11-30: a D RESEND_FULL ("resend": 1, P computed it already) is served before the queue, in either order mode; off with P_RESEND_FIRST=0"""

    def rs(rid, n):
        meta = json.dumps({"request_id": rid, "n": n, "cap_align": 512, "d_hit": 0, "mode": "exact", "resend": 1}).encode()
        return (T_REQ, rid, struct.pack("<I", len(meta)) + meta + b"\0" * 8)

    for sdf in (False, True):
        s = FakeSender()
        s.events += [req(1, 40000, 39000), req(2, 20000), rs(3, 300000), rs(4, 100000)]
        out, logs = pick_all(s, sdf, lambda: 0.0)
        assert out[:2] == [3, 4] and "RESEND first" in logs[0], (sdf, out)
    monkeypatch.setenv("P_RESEND_FIRST", "0")
    s = FakeSender()
    s.events += [req(1, 40000, 39000), rs(3, 300000)]
    assert pick_all(s, False, lambda: 0.0)[0] == [1, 3]
