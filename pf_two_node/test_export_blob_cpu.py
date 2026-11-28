"""CPU-only: blob export path produces byte-identical frames to the list path; and GIL cost of both (a dispatch-like Python loop runs while a worker exports)."""
import os, sys, threading, time
import numpy as np
from pf_two_node import frames as F
from pf_two_node.export import Exporter

LBC = {0: list(range(40)), 1: [2, 8, 14], 2: [2, 8, 14], 3: [20], 4: [20]}


def make_pre(layer, cs, ce, last, rng, blob):
    pre = {}
    n = (ce - cs) // 32
    for cfg in (1, 2, 3, 4):
        if layer in LBC[cfg]:
            rb = F.CFG[cfg][3]
            raw = rng.integers(0, 256, n * rb, dtype=np.uint8).tobytes()
            pre[cfg] = raw if blob else [raw[i:i + rb] for i in range(0, len(raw), rb)]
    if last:
        raw = rng.integers(0, 256, 4 * 32768, dtype=np.uint8).tobytes()
        pre[0] = raw if blob else [raw[i:i + 32768] for i in range(0, len(raw), 32768)]
    return pre


def run(blob, cap=20480, chunk=5120, seed=1):
    rng = np.random.default_rng(seed)
    frames = []
    ex = Exporter(None, 0, 7, cap, LBC, list(range(40)), frames.append, keep=True)
    tw = 0.0
    for cs in range(0, cap, chunk):
        ce = min(cs + chunk, cap)
        for layer in range(40):
            if not any(layer in LBC[c] for c in (1, 2, 3, 4)) and ce < cap:
                continue
            pre = make_pre(layer, cs, ce, ce >= cap, rng, blob)
            t = time.perf_counter(); ex.on_layer_ack(layer, cs, ce, pre); tw += time.perf_counter() - t
    return frames, ex, tw


def test_identical():
    fa, ea, ta = run(False)
    fb, eb, tb = run(True)
    assert len(fa) == len(fb) and all(x == bytes(y) for x, y in zip(fa, fb))
    assert ea.digest == eb.digest and ea.total_bytes == eb.total_bytes and ea.total_frames == eb.total_frames
    print(f"IDENTICAL frames={len(fa)} bytes={ea.total_bytes} export CPU list={ta*1e3:.1f} ms blob={tb*1e3:.1f} ms")


def test_gil():
    cap, chunk = 10240, 5120
    rng = np.random.default_rng(3)
    pres = {b: [] for b in (False, True)}
    for cs in range(0, cap, chunk):
        ce = min(cs + chunk, cap)
        for layer in range(40):
            if not any(layer in LBC[c] for c in (1, 2, 3, 4)) and ce < cap:
                continue
            seed = rng.integers(1 << 30)
            for b in (False, True):
                pres[b].append((layer, cs, ce, make_pre(layer, cs, ce, ce >= cap, np.random.default_rng(seed), b)))
    def exp(b):
        ex = Exporter(None, 0, 7, cap, LBC, list(range(40)), lambda fr: None)
        for layer, cs, ce, pre in pres[b]:
            ex.on_layer_ack(layer, cs, ce, pre)
    def disp(n=40000):
        t = time.perf_counter(); x = 0
        for i in range(n):
            x += i * 3 % 7
        return time.perf_counter() - t
    base = min(disp() for _ in range(20))
    for b in (False, True):
        t = time.perf_counter(); exp(b); alone = time.perf_counter() - t
        stop = threading.Event(); res = {}
        def worker():
            n = 0
            while not stop.is_set():
                exp(b); n += 1
            res["n"] = n
        th = threading.Thread(target=worker); th.start(); time.sleep(0.3)
        ts = [disp() for _ in range(60)]; stop.set(); th.join()
        print(f"GIL blob={b}: one 10k-token export alone {alone*1e3:.0f} ms (CPU); dispatch loop median x{np.median(ts)/base:.2f}, mean x{np.mean(ts)/base:.2f}, max x{max(ts)/base:.2f} vs alone ({base*1e3:.2f} ms)")

if __name__ == "__main__":
    test_identical(); test_gil()
