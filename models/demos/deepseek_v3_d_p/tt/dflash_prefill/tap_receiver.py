# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Drafter-host end of the DFlash 2 tap transfer: receives tap_reader.py's frames over TCP into a /dev/shm ring.

Each connection (one per prefill stage) is served by its own thread, which takes the next free ring slot and receives
the frame's payload straight into it. A consumer thread takes the slots in order, checks the crc32 when the sender set
one, and frees them at once: it stands in for the trainer. Logs per-second throughput, the time receivers waited for a
free slot (receiver lag), CRC failures and CPU use.

    python -m models.demos.deepseek_v3_d_p.tt.dflash_prefill.tap_receiver --port 29600 --slots 8 --slot-mb 400
"""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import zlib

import numpy as np

from models.demos.deepseek_v3_d_p.tt.dflash_prefill.tap_reader import FRAME, FRAME_MAGIC


def _recv_exact(conn: socket.socket, view: memoryview) -> bool:
    got = 0
    while got < len(view):
        n = conn.recv_into(view[got:])
        if n == 0:
            return False
        got += n
    return True


_CANCELLED = object()


class Ring:
    def __init__(self, path: str, slots: int, slot_bytes: int):
        self.slots = slots
        self.slot_bytes = slot_bytes
        self.mem = np.memmap(path, dtype=np.uint8, mode="w+", shape=(slots * slot_bytes,))
        self.cv = threading.Condition()
        self.written = 0  # slots handed out
        self.consumed = 0
        self.meta = [None] * slots  # header tuple, _CANCELLED, or None while receiving
        self.lag_s = 0.0

    def acquire(self) -> int:
        t0 = time.perf_counter()
        with self.cv:
            while self.written - self.consumed >= self.slots:
                self.cv.wait()
            k = self.written
            self.written += 1
            self.meta[k % self.slots] = None
        self.lag_s += time.perf_counter() - t0
        return k

    def view(self, k: int, nbytes: int) -> memoryview:
        off = (k % self.slots) * self.slot_bytes
        return memoryview(self.mem)[off : off + nbytes]

    def publish(self, k: int, hdr) -> None:
        with self.cv:
            self.meta[k % self.slots] = hdr
            self.cv.notify_all()

    def cancel(self, k: int) -> None:
        with self.cv:
            self.meta[k % self.slots] = _CANCELLED
            self.cv.notify_all()


def serve(conn: socket.socket, ring: Ring, stats: dict, lock: threading.Lock) -> None:
    hdr_buf = bytearray(FRAME.size)
    while True:
        try:
            if not _recv_exact(conn, memoryview(hdr_buf)):
                return
        except OSError:
            return
        hdr = FRAME.unpack(hdr_buf)
        assert hdr[0] == FRAME_MAGIC, f"bad frame magic {hdr[0]!r}"
        total_bytes = hdr[8] + hdr[9] + hdr[10]
        assert total_bytes <= ring.slot_bytes, f"frame of {total_bytes} B > slot of {ring.slot_bytes} B"
        admit = getattr(ring, "admit", None)
        if admit is not None:  # the consumer may hold this sender back (blocks this connection only)
            admit(hdr)
        k = ring.acquire()
        try:
            if not _recv_exact(conn, ring.view(k, total_bytes)):
                ring.cancel(k)
                return
        except Exception:
            ring.cancel(k)
            raise
        ring.publish(k, hdr)
        now = time.perf_counter()
        with lock:
            stats["t_first"] = stats["t_first"] or now
            stats["t_last"] = now
            stats["frames"] += 1
            stats["bytes"] += FRAME.size + total_bytes


def consume(ring: Ring, stats: dict) -> None:
    while True:
        k = ring.consumed
        with ring.cv:
            while ring.consumed >= ring.written or ring.meta[k % ring.slots] is None:
                ring.cv.wait()
            hdr = ring.meta[k % ring.slots]
        if hdr is _CANCELLED:
            with ring.cv:
                ring.consumed += 1
                ring.cv.notify_all()
            continue
        pos_bytes, col_bytes, payload_bytes, crc_want = hdr[8], hdr[9], hdr[10], hdr[11]
        total_bytes = pos_bytes + col_bytes + payload_bytes
        if crc_want:
            if zlib.crc32(ring.view(k, total_bytes)) != crc_want:
                stats["crc_bad"] += 1
                print(f"[tap-rx] CRC MISMATCH stage {hdr[1]} slot {hdr[2]} [{hdr[3]}, {hdr[4]})", flush=True)
            else:
                stats["crc_ok"] += 1
        partial = pos_bytes > 0 or col_bytes > 0
        shape_ok = payload_bytes == hdr[5] * hdr[6] * hdr[7] * 2 and (
            (pos_bytes == hdr[6] * 4 and col_bytes == hdr[7] * 4) if partial else (hdr[6] == hdr[4] - hdr[3])
        )
        if not shape_ok:
            stats["shape_bad"] += 1
        with ring.cv:
            ring.consumed += 1
            ring.cv.notify_all()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=29600)
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--slot-mb", type=int, default=400)
    ap.add_argument("--ring", default="/dev/shm/dflash_taps_rx_ring")
    ap.add_argument("--duration-s", type=float, default=0, help="exit after this long (0: run until killed)")
    a = ap.parse_args()
    ring = Ring(a.ring, a.slots, a.slot_mb << 20)
    stats = {"frames": 0, "bytes": 0, "t_first": None, "t_last": None, "crc_ok": 0, "crc_bad": 0, "shape_bad": 0}
    lock = threading.Lock()
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
    srv.bind(("0.0.0.0", a.port))
    srv.listen(16)
    threading.Thread(target=consume, args=(ring, stats), daemon=True).start()

    def accept():
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 << 20)
            print(f"[tap-rx] connection from {addr}", flush=True)
            threading.Thread(target=serve, args=(conn, ring, stats, lock), daemon=True).start()

    threading.Thread(target=accept, daemon=True).start()
    print(f"[tap-rx] listening on :{a.port}, ring {a.ring}: {a.slots} x {a.slot_mb} MiB", flush=True)
    t_start = time.time()
    cpu0 = os.times()
    last = None
    while not a.duration_s or time.time() - t_start < a.duration_s:
        time.sleep(5)
        with lock:
            snap = dict(stats)
        if snap["frames"] and snap != last:
            wall = max(snap["t_last"] - snap["t_first"], 1e-9)
            c = os.times()
            cpu = (c.user - cpu0.user) + (c.system - cpu0.system)
            print(
                f"[tap-rx] {snap['frames']} frames, {snap['bytes'] / 1e9:.2f} GB, {snap['bytes'] / wall / 1e9:.3f} GB/s "
                f"(first to last frame, {wall:.1f} s); slot-wait (receiver lag) {ring.lag_s:.2f} s; in ring "
                f"{ring.written - ring.consumed}; crc ok {snap['crc_ok']} bad {snap['crc_bad']}; shape bad "
                f"{snap['shape_bad']}; CPU {cpu:.1f} s since start ({100 * cpu / (time.time() - t_start):.0f}% of a core)",
                flush=True,
            )
            last = snap


if __name__ == "__main__":
    main()
