"""CPU (real sockets, D's receiver): pfrate 12-01, pf_zc6 P silent on .45 since 00:57:26Z: both export lanes blocked in PSender.send waiting for CREDIT. D dropped the
frames of requests it had cancelled (AgentX client TERM) without returning their credit (rid_session already gone), the 1 GiB window leaked away.
- D (pfrate's ssinghal/dsv4p1-credit-fix, env D_TREE_CR): credit of a dropped frame goes back to the session it arrived on; forget() sends T_ABORT to P;
- P: a request D aborted is not exported further (sender.aborted); a credit wait > P_CREDIT_STALL_S fails the session instead of hanging;
- cancel during compute (before any frame) and during export (lanes=2, a second request keeps flowing)."""
import os
import sys
import threading
import time

import numpy as np
import pytest
import torch

from pf_two_node import frames as F
from pf_two_node import zc_emit as Z
from pf_two_node.export_lanes import LaneRouter
from pf_two_node.sender import PSender

D_TREE = os.environ.get("D_TREE_CR", "/mnt/tt-data/ssinghal/wt/pfrate_cr")
GEOM = None


def d_rx(credit):
    import importlib.util

    if D_TREE not in sys.path:
        sys.path.append(D_TREE)
    from models.demos.blackhole.deepseek_v41_flash.tt import two_node_zc as ZC

    # (the receiver under test by FILE: another test may have imported a different D tree's package first)
    spec = importlib.util.spec_from_file_location("two_node_recv_cr", os.path.join(D_TREE, "models/demos/blackhole/deepseek_v41_flash/tt/two_node_recv.py"))
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)

    rx = R.DReceiver(port=0, host="127.0.0.1", ns=2, credit=credit, log=lambda *_: None)
    rx.zc_geom = ZC.default_geometry(users_per_row=4, cols=8, ring_rows=288)
    return rx, R


def connect(rx):
    ps = PSender("127.0.0.1", rx.port, ns=2, hello={"proto": 1, "node": "P", "streams_wanted": 2, "layers": 40})
    assert rx.connected.wait(10)
    return ps


def exporter_frames(rid, n, geom, seed=0):
    g = torch.Generator().manual_seed(seed)
    c32 = -(-n // 32) * 32
    frames = []
    ex = Z.ZcExporter(rid, n, 0, frames.append, geom=geom)
    for L, r in Z.ZcExporter.RATIO.items():
        lat = torch.randn(c32 // r, 512, generator=g).to(torch.bfloat16)
        keys = torch.randint(0, 255, (c32 // r, 192), dtype=torch.uint8, generator=g)
        ex.on_layer_ack(L, 0, c32, {Z.ZcExporter.LAT_CFG[L]: lat.contiguous().view(torch.uint8).numpy().tobytes(), Z.ZcExporter.KEY_CFG[L]: keys.numpy().tobytes()})
    ex.window({L: torch.randn(128, 512, generator=g).to(torch.bfloat16) for L in range(40)})
    return frames, ex.end_payload()


def test_dropped_frames_of_a_forgotten_request_return_their_credit(monkeypatch):
    monkeypatch.setenv("P_CREDIT_STALL_S", "5")
    rx, R = d_rx(credit=1 << 20)  # (a 1 MiB window: the leak shows after 1 MiB)
    ps = connect(rx)
    rx.send_prefill_req(41, np.arange(100), cap_align=512)
    ps.wait_event({F.T_PREFILL_REQ}, timeout=10)
    rx.forget(41)  # D cancels it (RemotePrefill._drop_wire)
    t0 = time.perf_counter()
    for _ in range(12):  # 12 x 256 KiB = 3 MiB > the window: P must get the credit back
        ps.send(F.pack_frame(F.T_REC, b"x" * (256 << 10), 41))
    assert time.perf_counter() - t0 < 4 and ps.err is None
    for _ in range(50):
        if 41 in ps.aborted:
            break
        time.sleep(0.05)
    assert 41 in ps.aborted  # (forget told P: the serve loop stops exporting it)
    ps.close()
    rx.close()


def test_p_fails_the_session_on_a_credit_stall(monkeypatch):
    monkeypatch.setenv("P_CREDIT_STALL_S", "1")
    rx, R = d_rx(credit=1 << 16)
    ps = connect(rx)
    rx.reqs.clear()

    def no_credit(*a, **k):  # (a D that never returns credit: the old leak)
        return None

    rx._credit = no_credit
    t0 = time.perf_counter()
    with pytest.raises(ConnectionError, match="credit stall"):
        for _ in range(4):
            ps.send(F.pack_frame(F.T_REC, b"y" * (32 << 10), 7))
    assert 1 <= time.perf_counter() - t0 < 10
    ps.close()
    rx.close()


@pytest.mark.parametrize("when", ["compute", "export"])
def test_cancel_with_two_lanes_the_other_request_completes(monkeypatch, when):
    """two requests exported in 2 lanes (as P_EXPORT_LANES=2); D cancels request A before any frame (during compute) or half way through its export; request B is
    verified by D's receiver and P never stalls; A's remaining frames are not sent"""
    monkeypatch.setenv("P_CREDIT_STALL_S", "10")
    rx, R = d_rx(credit=8 << 20)
    ps = connect(rx)
    geom = rx.zc_geom
    fa, ea = exporter_frames(101, 6000, geom, seed=1)
    fb, eb = exporter_frames(102, 5001, geom, seed=2)
    for rid in (101, 102):
        rx.send_prefill_req(rid, np.arange(6000 if rid == 101 else 5001), cap_align=512)
        ps.wait_event({F.T_PREFILL_REQ}, timeout=10)
    sent = {101: 0, 102: 0}

    def send(fr, rid):  # (the serve loop's send wrapper)
        if rid in ps.aborted:
            ps.dropped += 1
            return
        ps.send(fr)
        sent[rid] += 1

    begins = {rid: F.pack_json(F.T_REQ_BEGIN, {"request_id": rid, "n": n, "cap": n, "zc": 1, "ship_from": 0}, rid) for rid, n in ((101, 6000), (102, 5001))}

    def handle(x):
        kind, rid, payload = x
        if kind == "ctl":
            ps.send(payload)
        elif kind == "rec":
            send(F.pack_frame(F.T_REC, payload[32:], rid) if isinstance(payload, (bytes, bytearray)) and payload[:4] == b"DSKV" else payload, rid)
        elif kind == "end":
            send(F.pack_json(F.T_REQ_END, payload, rid), rid)

    router = LaneRouter(2, handle, lambda x: x[1])
    if when == "compute":
        rx.forget(101)
        for _ in range(50):
            if 101 in ps.aborted:
                break
            time.sleep(0.02)
    router.put(("ctl", 101, begins[101]))
    router.put(("ctl", 102, begins[102]))
    half = len(fa) // 2
    for i in range(max(len(fa), len(fb))):
        if when == "export" and i == half:
            time.sleep(0.2)
            rx.forget(101)
            for _ in range(50):
                if 101 in ps.aborted:
                    break
                time.sleep(0.02)
        if i < len(fa):
            router.put(("rec", 101, bytes(fa[i])))
        if i < len(fb):
            router.put(("rec", 102, bytes(fb[i])))
    router.put(("end", 101, ea), last=True)
    router.put(("end", 102, eb), last=True)
    router.close()
    r = rx.wait(102, 20)
    assert r.state is not None and r.state.n_tokens == 5001
    assert ps.err is None and 101 in ps.aborted
    assert sent[101] < len(fa) + 1 and (sent[101] == 0 if when == "compute" else 0 < sent[101])
    ps.close()
    rx.close()
