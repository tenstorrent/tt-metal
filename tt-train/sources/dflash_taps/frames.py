"""The prefill-to-drafter tap frame (DFT3): its format, the prefill side's TCP sender and the drafter side's receiver.

One frame per (prefill stage, chunk): a header, then (partial-host frames only) the uint32 positions and uint32 hidden
columns it covers, then its real rows ``[n_taps, rows, hidden_cols]`` as bf16 bits. ``seq_id`` names the training
sequence the chunk belongs to (``NO_SEQ`` for none: a warm-up chunk, or a bench run).

The receiver (``Ring`` + one ``serve`` thread per connection) lands each frame's payload straight in a slot of a
/dev/shm ring; ``prefill_sink`` consumes the ring. Pure numpy.
"""

from __future__ import annotations

import socket
import struct
import threading
import time
import zlib

import numpy as np

# magic, stage, slot, pos_start, pos_end, n_taps, rows, hidden_cols, pos_bytes, col_bytes, nbytes, crc32, seq_id, seq_len
FRAME = struct.Struct("<4sIIIIIIIIIQIQI")
FRAME_MAGIC = b"DFT3"
NO_SEQ = (1 << 64) - 1


class TapSender:
    """One prefill stage's TCP connection to the drafter host's sink."""

    def __init__(self, dest: str, stage: int, checksum: bool, connect_timeout_s: float = 1800):
        host, port = dest.rsplit(":", 1)
        self.stage, self.checksum = stage, checksum
        t0 = time.time()
        while True:
            try:
                self.sock = socket.create_connection((host, int(port)), timeout=600)
                break
            except OSError:
                if time.time() - t0 > connect_timeout_s:
                    raise
                time.sleep(1)
        # Back-pressure: a sink that stops reading blocks sendall indefinitely, which holds the prefill behind it.
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 << 20)
        self.send_s = self.crc_s = 0.0
        self.bytes = 0

    def send(self, slot, start, end, rows, positions=None, hidden_cols=None, seq_id=NO_SEQ, seq_len=0) -> None:
        rows = np.ascontiguousarray(rows)
        buf = memoryview(rows).cast("B") if rows.size else memoryview(b"")
        pos_buf = (
            memoryview(np.ascontiguousarray(positions, np.uint32)).cast("B")
            if positions is not None and positions.size
            else memoryview(b"")
        )
        col_buf = (
            memoryview(np.ascontiguousarray(hidden_cols, np.uint32)).cast("B")
            if hidden_cols is not None and hidden_cols.size
            else memoryview(b"")
        )
        t0 = time.perf_counter()
        crc = zlib.crc32(buf, zlib.crc32(col_buf, zlib.crc32(pos_buf))) if self.checksum else 0
        t1 = time.perf_counter()
        hdr = FRAME.pack(
            FRAME_MAGIC, self.stage, slot, start, end, *rows.shape, len(pos_buf), len(col_buf), buf.nbytes, crc,
            seq_id, seq_len,
        )  # fmt: skip
        for part in (hdr, pos_buf, col_buf, buf):
            if len(part):
                self.sock.sendall(part)
        self.crc_s += t1 - t0
        self.send_s += time.perf_counter() - t1
        self.bytes += FRAME.size + len(pos_buf) + len(col_buf) + buf.nbytes

    def close(self) -> None:
        self.sock.close()


def _recv_exact(conn: socket.socket, view: memoryview) -> bool:
    got = 0
    while got < len(view):
        n = conn.recv_into(view[got:])
        if n == 0:
            return False
        got += n
    return True


CANCELLED = object()  # a ring slot whose frame never fully arrived


class Ring:
    """Frame slots in /dev/shm, handed out in arrival order and consumed in the same order."""

    def __init__(self, path: str, slots: int, slot_bytes: int):
        self.slots, self.slot_bytes = slots, slot_bytes
        self.mem = np.memmap(path, dtype=np.uint8, mode="w+", shape=(slots * slot_bytes,))
        self.cv = threading.Condition()
        self.written = self.consumed = 0
        self.meta = [None] * slots  # header tuple, CANCELLED, or None while receiving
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
            self.meta[k % self.slots] = CANCELLED
            self.cv.notify_all()


def serve(conn: socket.socket, ring: Ring, stats: dict, lock: threading.Lock) -> None:
    """Receive one connection's frames into ``ring`` until it closes. ``ring.admit(hdr)``, if the ring has one, may
    hold the frame back first (blocking this connection only)."""
    hdr_buf = bytearray(FRAME.size)
    while True:
        try:
            if not _recv_exact(conn, memoryview(hdr_buf)):
                return
        except OSError:
            return
        hdr = FRAME.unpack(hdr_buf)
        assert hdr[0] == FRAME_MAGIC, f"bad frame magic {hdr[0]!r}"
        total = hdr[8] + hdr[9] + hdr[10]
        assert total <= ring.slot_bytes, f"frame of {total} B > slot of {ring.slot_bytes} B"
        admit = getattr(ring, "admit", None)
        if admit is not None:
            admit(hdr)
        k = ring.acquire()
        try:
            if not _recv_exact(conn, ring.view(k, total)):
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
            stats["bytes"] += FRAME.size + total
