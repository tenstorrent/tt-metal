"""CPU: per-request export lanes (export_lanes.LaneRouter, P_EXPORT_LANES) + concurrent PSender sends.
pfrate 11-30: a full-state export (seconds of host conversion + send) held every later request's records in P's single export worker."""
import json
import socket
import threading
import time
import zlib

from pf_two_node import frames as F
from pf_two_node.export_lanes import LaneRouter
from pf_two_node.sender import PSender


class Ex:
    def __init__(self, rid):
        self.rid = rid


def test_order_per_request_and_no_head_of_line_blocking():
    seen, t_done = [], {}
    lk = threading.Lock()

    def handle(x):
        kind, ex, k = x
        if ex.rid == "big":
            time.sleep(0.05)  # a full-state export: 20 x 50 ms of host work
        with lk:
            seen.append((ex.rid, k))
        if kind == "end":
            t_done[ex.rid] = time.perf_counter()

    big, small = Ex("big"), Ex("small")
    r = LaneRouter(2, handle, lambda x: x[1].rid)
    t0 = time.perf_counter()
    for k in range(20):
        r.put(("ack", big, k))
    r.put(("end", big, 20), last=True)
    for k in range(5):
        r.put(("ack", small, k))
    r.put(("end", small, 5), last=True)
    r.close()
    assert [k for rid, k in seen if rid == "big"] == list(range(21)) and [k for rid, k in seen if rid == "small"] == list(range(6))
    assert t_done["small"] - t0 < 0.2 < t_done["big"] - t0, (t_done["small"] - t0, t_done["big"] - t0)  # (one lane: small would finish after ~1 s)
    assert not r.lane_of


def test_one_lane_keeps_the_old_serial_order():
    seen = []
    r = LaneRouter(1, lambda x: seen.append(x[2]), lambda x: x[1].rid)
    a, b = Ex("a"), Ex("b")
    for k, ex in enumerate([a, b, a, b, a]):
        r.put(("ack", ex, k))
    r.close()
    assert seen == [0, 1, 2, 3, 4]


def test_concurrent_senders_do_not_interleave_frames_on_a_socket():
    ls = socket.socket()
    ls.bind(("127.0.0.1", 0))
    ls.listen(8)
    port = ls.getsockname()[1]
    got, bad = [], []

    def reader(s):
        try:
            while True:
                t, rid, p = F.read_frame(s)  # (checks magic, length and crc)
                got.append((rid, len(p)))
        except Exception as e:  # noqa: BLE001
            if "closed" not in str(e) and "0/32" not in str(e):
                bad.append(repr(e))

    def fake_d():
        s0, _ = ls.accept()
        F.read_frame(s0)
        s0.sendall(F.pack_json(F.T_HELLO_ACK, {"accept": True, "credit_bytes": 1 << 30, "session": 1, "streams": 2}))
        for _ in range(2):
            s, _ = ls.accept()
            F.read_frame(s)
            threading.Thread(target=reader, args=(s,), daemon=True).start()
        while True:
            try:
                if not s0.recv(1 << 16):
                    return
            except OSError:
                return

    threading.Thread(target=fake_d, daemon=True).start()
    ps = PSender("127.0.0.1", port, ns=2)
    body = bytes(range(256)) * 4096  # 1 MiB records

    def lane(rid):
        for i in range(30):
            ps.send(F.pack_frame(F.T_REC, body, rid))

    ths = [threading.Thread(target=lane, args=(r,)) for r in (1, 2, 3)]
    for th in ths:
        th.start()
    for th in ths:
        th.join()
    for _ in range(200):
        if len(got) == 90:
            break
        time.sleep(0.05)
    ps.close()
    assert not bad and len(got) == 90 and sorted({r for r, _ in got}) == [1, 2, 3], (bad, len(got))
