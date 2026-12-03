"""CPU loopback (needs torch): PSender (P) <-> RefReceiver(zc=...) (fake D) over TCP: HELLO_ACK carries "zc", P's ZcExporter frames + REQ_END are accepted (REQ_DONE ok);
a missing page makes the receiver answer REQ_NACK."""
import time

import numpy as np
import torch

from pf_two_node import frames as F
from pf_two_node import zc_emit as Z
from pf_two_node.sender import PSender, RefReceiver


def _send_request(ps, rid, n, sf, drop_page=False):
    g = torch.Generator().manual_seed(rid)
    c32 = -(-n // 32) * 32
    sent = []

    def send(fr):
        if drop_page and fr[32] == Z.CFG_PAGE and not sent:
            sent.append(1)  # drop the first PAGE frame
            return
        ps.send(fr)

    ex = Z.ZcExporter(rid, n, sf, send, cols=8, ring_rows=128)
    edges = [sf] + [e for e in range(sf + 5120, n, 5120)] + [n]
    for lo, hi in zip(edges[:-1], edges[1:]):
        ce = min(-(-hi // 32) * 32, c32)
        for L, r in Z.ZcExporter.RATIO.items():
            lat = (torch.randn((ce - lo) // r, 512, generator=g)).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
            keys = np.random.default_rng(rid).integers(0, 120, ((ce - lo) // r, 192), dtype=np.uint8).tobytes()
            ex.on_layer_ack(L, lo, ce, {Z.ZcExporter.LAT_CFG[L]: lat, Z.ZcExporter.KEY_CFG[L]: keys})
    ex.window({L: torch.zeros(128, 512, dtype=torch.bfloat16) for L in range(40)})
    if drop_page:
        ex.total_frames -= 1
    ps.send(F.pack_json(F.T_REQ_END, ex.end_payload(), rid))
    return ex


def test_zc_loopback():
    rx = RefReceiver(ns=2, zc={"ring_rows": 128, "key_cols": 8, "page_tokens": 128})
    ps = PSender("127.0.0.1", rx.port, 2, timeout=10)
    assert ps.ack.get("zc", {}).get("ring_rows") == 128
    _send_request(ps, 501, 13001, 0)
    _send_request(ps, 502, 9000, 512)
    _send_request(ps, 503, 7000, 0, drop_page=True)
    for rid in (501, 502, 503):
        t, typ = ps.wait_done(rid, timeout=30)
        assert typ == (F.T_REQ_DONE if rid != 503 else F.T_REQ_NACK), (rid, typ)
    print("zc loopback: 2 requests REQ_DONE, the request with a dropped page REQ_NACK", [ (l["rid"], l["ok"]) for l in rx.log])


def test_zc_loopback_b32_geometry():
    geom = {"ring_rows": 160, "key_cols": 4, "page_tokens": 256, "users_per_row": 8}
    rx = RefReceiver(ns=2, zc=geom)
    ps = PSender("127.0.0.1", rx.port, 2, timeout=10)
    assert ps.ack["zc"] == geom
    for rid, n, sf in ((601, 13001, 0), (602, 20001, 512)):
        g = torch.Generator().manual_seed(rid)
        ex = Z.ZcExporter(rid, n, sf, ps.send, geom=ps.ack["zc"])
        c32 = -(-n // 32) * 32
        edges = [sf] + list(range(sf + 5120, n, 5120)) + [n]
        for lo, hi in zip(edges[:-1], edges[1:]):
            ce = min(-(-hi // 32) * 32, c32)
            for L, r in Z.ZcExporter.RATIO.items():
                lat = torch.randn((ce - lo) // r, 512, generator=g).to(torch.bfloat16).view(torch.uint8).numpy().tobytes()
                keys = np.zeros(((ce - lo) // r, 192), dtype=np.uint8).tobytes()
                ex.on_layer_ack(L, lo, ce, {Z.ZcExporter.LAT_CFG[L]: lat, Z.ZcExporter.KEY_CFG[L]: keys})
        ex.window({L: torch.zeros(128, 512, dtype=torch.bfloat16) for L in range(40)})
        ps.send(F.pack_json(F.T_REQ_END, ex.end_payload(), rid))
        assert ps.wait_done(rid, timeout=30)[1] == F.T_REQ_DONE, rid
    print("zc loopback with a B=32-style geometry fake D: REQ_DONE x2")


if __name__ == "__main__":
    test_zc_loopback()
    test_zc_loopback_b32_geometry()
