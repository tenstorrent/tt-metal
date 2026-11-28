"""S3 loopback self-test (CPU only): Exporter -> PSender -> TCP loopback -> RefReceiver, synthetic records (no device). Also usable against a real D with P_LOOP_HOST/PORT."""
import os
import time
import zlib

from pf_two_node import frames as F
from pf_two_node.export import Exporter
from pf_two_node.sender import PSender, RefReceiver


class FakeReader:
    def record(self, cfg, slot, layer, pos, all_chips=False):
        rb = F.CFG[cfg][3]
        seed = (cfg * 131 + layer * 17 + pos // 32).to_bytes(8, "little")
        return (seed * (rb // 8 + 1))[:rb]


def run(n_tok, ns, crc):
    chunk, cap = 5120, n_tok
    rx = RefReceiver(ns=ns)
    tx = PSender("127.0.0.1", rx.port, ns)
    lbc = {0: list(range(40)), 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}
    ex = Exporter(FakeReader(), 0, 5, cap, lbc, list(range(20)), tx.send, crc=crc)
    tx.send(F.pack_json(F.T_REQ_BEGIN, {"request_id": 5, "cap": cap}, 5))
    t0 = time.perf_counter()
    for lo in range(0, cap, chunk):
        hi = min(lo + chunk, cap)
        for layer in range(40):
            ex.on_layer_ack(layer, lo, hi)
    tx.send(F.pack_json(F.T_REQ_END, ex.end_payload(), 5))
    t, _, p = tx.wait_event({F.T_REQ_DONE, F.T_REQ_NACK})
    dt = time.perf_counter() - t0
    tx.close()
    assert t == F.T_REQ_DONE, p
    hist, snap = F.expected_bytes(cap, lbc, range(20))
    assert ex.hist_bytes == hist and ex.snap_bytes == snap
    assert rx.nbytes == hist + snap and rx.verdict == "ok"
    assert len(rx.acks) == len(ex.acks)
    print(f"LOOP n={n_tok} ns={ns} crc={crc}: {rx.nbytes} B in {rx.nframes} REC frames, {dt:.2f} s = {rx.nbytes/dt/1e9:.2f} GB/s, digests verified, {len(rx.acks)} layer acks", flush=True)


def test_loopback_small():
    run(10048, 4, True)


def test_loopback_64k():
    run(65536, 4, True)
    run(65536, 4, False)
    run(65536, 1, True)
