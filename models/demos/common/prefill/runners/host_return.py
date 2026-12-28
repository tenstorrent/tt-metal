# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Carry a loop chunk back to an earlier stage's host over TCP, one connection per sending host.

Each sending host owns some rows of the stage mesh and sends the bytes of those rows only. The receiving host reads
every connection on its own thread straight into the chunk's lane and hands the chunk over once all rows agree.

Lanes need no credit messages. The receiver reserves a chunk's lane before it forwards the chunk to the stages that
will return it, so the forwarded record is the grant to every sender at once. A visit plan runs an owner's last visit
of chunk c before its first visit of chunk c + depth, which is when that lane is reserved again.

A frame without payload marks the end of a stream or a failed chunk. It needs no buffer, but keeps its place in the
order. Any disagreement or lost peer is sticky: every later call raises, and the caller drains its other links.

ttnn-free, so the protocol is tested on a host without a device.
"""

from __future__ import annotations

import fcntl
import hmac
import queue
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import astuple, dataclass
from typing import Callable, Sequence

TOKEN_BYTES = 16
DIGEST_BYTES = 32
_FRAME = struct.Struct("<8q")  # Record. The payload follows if its status is 0.
_HELLO = struct.Struct("<16s32s2q")  # token, contract digest, first row, end row
_ADDRESS = struct.Struct("<4sH16s")
ADDRESS_BYTES = _ADDRESS.size
_ACCEPTED = b"\x01"
SOCKET_BUFFER_BYTES = 16 << 20


class HostReturnError(RuntimeError):
    pass


@dataclass(frozen=True)
class Record:
    """Identity of one returning chunk. ``chunk`` counts within ``epoch`` in the order every stage shares."""

    epoch: int
    chunk: int
    visit: int
    slot: int
    start: int
    end: int
    levels: int
    status: int = 0  # nonzero: no payload


def interface_address(name: str) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        packed = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", name.encode()[:15]))  # SIOCGIFADDR
    return socket.inet_ntoa(packed[20:24])


def pack_address(address: tuple[str, int], token: bytes) -> bytes:
    return _ADDRESS.pack(socket.inet_aton(address[0]), address[1], token)


def unpack_address(raw: bytes) -> tuple[tuple[str, int], bytes]:
    ip, port, token = _ADDRESS.unpack(raw)
    return (socket.inet_ntoa(ip), port), token


def _read_exact(sock: socket.socket, view: memoryview) -> int:
    """Fill ``view``. Returns the bytes read, fewer only if the peer closed."""
    got = 0
    while got < len(view):
        n = sock.recv_into(view[got:])
        if not n:
            break
        got += n
    return got


def _tune(sock: socket.socket, timeout: float | None) -> socket.socket:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(timeout)
    return sock


def listen(host: str) -> socket.socket:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_BUFFER_BYTES)
    server.bind((host, 0))
    server.listen(8)
    return server


def connect(address: tuple[str, int], token: bytes, digest: bytes, rows: tuple[int, int], timeout: float):
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SOCKET_BUFFER_BYTES)
        _tune(sock, timeout).connect(address)
        sock.sendall(_HELLO.pack(token, digest, *rows))
        reply = bytearray(1)
        if _read_exact(sock, memoryview(reply)) != 1 or bytes(reply) != _ACCEPTED:
            raise HostReturnError(f"{address} refused the return of rows {rows}: a different launch, plan or layout")
        return sock
    except BaseException:
        sock.close()
        raise


def accept_all(server: socket.socket, token: bytes, digest: bytes, rows: Sequence[tuple[int, int]], timeout: float):
    """One authenticated connection per row block. Strangers are dropped until ``timeout``."""
    deadline = time.monotonic() + timeout
    links = {}
    try:
        while len(links) < len(rows):
            left = deadline - time.monotonic()
            if left <= 0:
                raise HostReturnError(f"no sender for rows {[r for r in rows if r not in links]} within {timeout}s")
            server.settimeout(left)
            try:
                sock, _ = server.accept()
            except TimeoutError:
                continue
            raw = bytearray(_HELLO.size)
            try:
                complete = _read_exact(_tune(sock, min(left, 10.0)), memoryview(raw)) == len(raw)
            except OSError:
                complete = False
            theirs, their_digest, lo, hi = _HELLO.unpack(raw)
            if not (complete and hmac.compare_digest(theirs, token)):
                sock.close()
                continue
            if their_digest != digest or (lo, hi) not in rows or (lo, hi) in links:
                sock.close()
                raise HostReturnError(f"sender of rows {(lo, hi)} disagrees on the plan or layout")
            sock.sendall(_ACCEPTED)
            links[lo, hi] = _tune(sock, None)
        return links
    except BaseException:
        for sock in links.values():
            sock.close()
        raise


class ReturnSender:
    """One host's half of every returning chunk. ``lanes[i]`` holds the segments of lane i in wire order."""

    def __init__(self, sock, rows: tuple[int, int], lanes: list[list]):
        self._sock, self._rows = sock, rows
        self._lanes = [[memoryview(b).cast("B") for b in lane] for lane in lanes]
        self._busy = [None] * len(lanes)
        self._pending = 0
        self._changed = threading.Condition()
        self._error = None
        self._jobs = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name=f"return-send-{rows[0]}", daemon=True)
        self._thread.start()

    def _wait(self, done: Callable[[], bool], what: str, timeout: float) -> None:
        with self._changed:
            if not self._changed.wait_for(lambda: self._error or done(), timeout):
                self._error = f"{what} not done within {timeout}s, lanes hold {self._busy}"
            if self._error:
                raise HostReturnError(f"return of rows {self._rows}: {self._error}")

    def acquire(self, record: Record, timeout: float) -> int:
        """The chunk's lane, once the frame before it has left the lane's buffers."""
        lane = record.chunk % len(self._lanes)
        self._wait(lambda: self._busy[lane] is None, f"lane {lane} for {record}", timeout)
        self._busy[lane] = record
        return lane

    def post(self, record: Record, ready: Callable[[], None] | None = None) -> None:
        """Send after every earlier frame. ``ready`` blocks the sending thread until the acquired lane is filled."""
        if (record.status == 0) != (ready is not None):
            raise ValueError(f"a payload goes with status 0 only: {record}")
        with self._changed:
            self._pending += 1
        self._jobs.put((record, ready))

    def drain(self, timeout: float) -> None:
        self._wait(lambda: not self._pending, "drain", timeout)

    def _run(self) -> None:
        while (job := self._jobs.get()) is not None:
            record, ready = job
            try:
                if ready is not None:
                    ready()
                self._sock.sendall(_FRAME.pack(*astuple(record)))
                for part in self._lanes[record.chunk % len(self._lanes)] if ready is not None else ():
                    self._sock.sendall(part)
            except Exception as exc:
                with self._changed:
                    self._error = self._error or f"{record}: {type(exc).__name__}: {exc}"
                    self._changed.notify_all()
                self._sock.close()
                return
            with self._changed:
                self._busy[record.chunk % len(self._lanes)] = None
                self._pending -= 1
                self._changed.notify_all()

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join(5)
        self._sock.close()


class _Arrival:
    def __init__(self, record: Record, rows):
        self.record, self.status = record, record.status
        self.missing = set(rows)


class ReturnReceiver:
    """``lanes[i][rows]`` lists the buffers the sender of ``rows`` fills, in wire order."""

    def __init__(self, links: dict, lanes: list[dict]):
        self._links = links
        self._lanes = [{r: [memoryview(b).cast("B") for b in bufs] for r, bufs in lane.items()} for lane in lanes]
        self._held = [None] * len(lanes)
        self._due = {rows: deque() for rows in links}
        self._changed = threading.Condition()
        self._error = None
        self._closing = False
        self._threads = [
            threading.Thread(target=self._run, args=(rows,), name=f"return-recv-{rows[0]}", daemon=True)
            for rows in links
        ]
        for t in self._threads:
            t.start()

    def reserve(self, record: Record) -> None:
        """Hold the chunk's lane. Call before the stages that return the chunk can see it. Never raises: a caller that
        is already draining a failure reserves too, and has to keep its other links moving. wait() and drain() report.
        """
        lane = record.chunk % len(self._lanes)
        with self._changed:
            if self._held[lane] is not None:
                self._error = self._error or f"lane {lane} for {record} still holds {self._held[lane].record}"
            if self._error:
                return
            arrival = self._held[lane] = _Arrival(record, self._links)
            for due in self._due.values():
                due.append(arrival)

    def wait(self, chunk: int, timeout: float) -> int:
        """Block until every row of ``chunk`` has arrived and return its status. A later chunk never stands in for it."""
        lane = chunk % len(self._lanes)
        with self._changed:
            arrival = self._held[lane]
            if arrival is None or arrival.record.chunk != chunk:
                self._check()
                raise HostReturnError(f"chunk {chunk} has no reservation in lane {lane}")
            if not self._changed.wait_for(lambda: self._error or not arrival.missing, timeout):
                self._error = f"rows {sorted(arrival.missing)} of {arrival.record} not here after {timeout}s"
            self._check()
        return arrival.status

    def release(self, chunk: int) -> None:
        """The chunk's bytes have been consumed."""
        lane = chunk % len(self._lanes)
        with self._changed:
            arrival = self._held[lane]
            if arrival is None or arrival.record.chunk != chunk or arrival.missing:
                raise HostReturnError(f"chunk {chunk} is not complete in lane {lane}")
            self._held[lane] = None

    def drain(self) -> None:
        """Every reservation must have been consumed by now."""
        with self._changed:
            self._check()
            if any(self._held):
                raise HostReturnError(f"unconsumed returns {[a.record for a in self._held if a]}")

    def _check(self) -> None:
        if self._error:
            raise HostReturnError(self._error)

    def _run(self, rows) -> None:
        sock, due = self._links[rows], self._due[rows]
        raw = bytearray(_FRAME.size)
        try:
            while True:
                got = _read_exact(sock, memoryview(raw))
                if not got and not due:
                    return  # The peer closed between streams.
                if got != len(raw):
                    raise HostReturnError(f"sender closed after {got} header bytes with {len(due)} returns due")
                record = Record(*_FRAME.unpack(raw))
                if not due:
                    raise HostReturnError(f"frame {record} was not asked for")
                arrival = due[0]
                want = arrival.record
                if astuple(record)[:-1] != astuple(want)[:-1] or record.status & want.status != want.status:
                    raise HostReturnError(f"frame {record} where {want} is due")
                for part in () if record.status else self._lanes[record.chunk % len(self._lanes)][rows]:
                    if _read_exact(sock, part) != len(part):
                        raise HostReturnError(f"sender closed inside {record}")
                due.popleft()
                with self._changed:
                    arrival.status |= record.status
                    arrival.missing.discard(rows)
                    self._changed.notify_all()
        except Exception as exc:
            with self._changed:
                if not self._closing:
                    self._error = self._error or f"rows {rows}: {type(exc).__name__}: {exc}"
                self._changed.notify_all()

    def close(self) -> None:
        self._closing = True
        for sock in self._links.values():
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        for t in self._threads:
            t.join(5)
        for sock in self._links.values():
            sock.close()
