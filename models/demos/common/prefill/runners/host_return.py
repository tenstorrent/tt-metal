# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Carry a loop chunk back to an earlier stage's host over TCP, one connection per sending host.

Each sending host sends the bytes of its own mesh rows. The receiving host reads every connection on its own thread
straight into the chunk's lane, and hands the chunk over once all rows agree.

Lanes need no credit messages. The receiver reserves a chunk's lane before it forwards the chunk to the stages that
will return it, so the forwarded record is the grant to every sender at once.

A frame without payload marks the end of a stream or a failed chunk, and keeps its place in the order. Any
disagreement or lost peer is sticky: every later call raises, and the caller drains its other links.
"""

from __future__ import annotations

import contextlib
import fcntl
import queue
import socket
import struct
import threading
from collections import deque
from dataclasses import astuple, dataclass, field
from typing import Callable, Sequence

TOKEN_BYTES = 16
_FRAME = struct.Struct("<7q")  # Record. The payload follows if its status is 0.
_HELLO = struct.Struct("<16s2q")  # token, first row, end row
_ADDRESS = struct.Struct("<4sH16s")
ADDRESS_BYTES = _ADDRESS.size
SOCKET_BUFFER_BYTES = 16 << 20


class HostReturnError(RuntimeError):
    pass


@dataclass(frozen=True)
class Record:
    """Identity of one returning chunk. ``chunk`` counts within ``epoch`` in the order every stage shares."""

    epoch: int
    chunk: int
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


def listen(host: str) -> socket.socket:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, SOCKET_BUFFER_BYTES)
    server.bind((host, 0))
    server.listen(8)
    return server


def connect(address: tuple[str, int], token: bytes, rows: tuple[int, int], timeout: float) -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SOCKET_BUFFER_BYTES)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(timeout)
    sock.connect(address)
    sock.sendall(_HELLO.pack(token, *rows))
    return sock


def accept_all(server: socket.socket, token: bytes, rows: Sequence[tuple[int, int]], timeout: float) -> dict:
    """One connection per row block. A stranger, without this launch's token in time, is dropped."""
    links = {}
    server.settimeout(timeout)
    while len(links) < len(rows):
        sock, _ = server.accept()
        sock.settimeout(min(timeout, 5))
        raw = bytearray(_HELLO.size)
        with contextlib.suppress(OSError):
            _read_exact(sock, memoryview(raw))
        theirs, *block = _HELLO.unpack(raw)
        if theirs != token:
            sock.close()
            continue
        sock.settimeout(None)
        links[tuple(block)] = sock
    return links


class _End:
    """What both ends share: a sticky error, and waits that raise it."""

    def __init__(self, name: str):
        self._name, self._error = name, None
        self._changed = threading.Condition()

    def _fail(self, error: str) -> None:
        with self._changed:
            self._error = self._error or error
            self._changed.notify_all()

    def _wait(self, done: Callable[[], bool], what: Callable[[], str], timeout: float) -> None:
        with self._changed:
            if not self._changed.wait_for(lambda: self._error or done(), timeout):
                self._error = f"{what()} after {timeout}s"
            if self._error:
                raise HostReturnError(f"{self._name}: {self._error}")


class ReturnSender(_End):
    """One host's half of every returning chunk. ``lanes[i]`` holds the segments of lane i in wire order."""

    def __init__(self, sock, rows: tuple[int, int], lanes: list[list]):
        super().__init__(f"return of rows {rows}")
        self._sock = sock
        self._lanes = [[memoryview(b).cast("B") for b in lane] for lane in lanes]
        self._busy = [None] * len(lanes)
        self._pending = 0
        self._jobs = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name=f"return-send-{rows[0]}", daemon=True)
        self._thread.start()

    def acquire(self, record: Record, timeout: float) -> int:
        """The chunk's lane, once the frame before it has left the lane's buffers."""
        lane = record.chunk % len(self._lanes)
        self._wait(lambda: self._busy[lane] is None, lambda: f"lane {lane} still holds {self._busy[lane]}", timeout)
        self._busy[lane] = record
        return lane

    def post(self, record: Record, ready: Callable[[], None] | None = None) -> None:
        """Send after every earlier frame. ``ready`` blocks the sending thread until the acquired lane is filled. A
        record with a status has none, and no payload."""
        with self._changed:
            self._pending += 1
        self._jobs.put((record, ready))

    def drain(self, timeout: float) -> None:
        self._wait(lambda: not self._pending, lambda: f"{self._pending} frames not sent", timeout)

    def _run(self) -> None:
        while (job := self._jobs.get()) is not None:
            record, ready = job
            lane = record.chunk % len(self._lanes)
            try:
                if ready is not None:
                    ready()
                self._sock.sendall(_FRAME.pack(*astuple(record)))
                for part in self._lanes[lane] if ready is not None else ():
                    self._sock.sendall(part)
            except Exception as exc:
                self._fail(f"{record}: {type(exc).__name__}: {exc}")
                self._sock.close()
                return
            with self._changed:
                self._busy[lane] = None
                self._pending -= 1
                self._changed.notify_all()

    def close(self) -> None:
        self._jobs.put(None)
        self._thread.join(5)
        self._sock.close()


@dataclass
class _Arrival:
    record: Record
    status: int
    missing: set = field(default_factory=set)


class ReturnReceiver(_End):
    """``lanes[i][rows]`` lists the buffers the sender of ``rows`` fills, in wire order."""

    def __init__(self, links: dict, lanes: list[dict]):
        super().__init__("host return")
        self._links = links
        self._lanes = [{r: [memoryview(b).cast("B") for b in bufs] for r, bufs in lane.items()} for lane in lanes]
        self._held = [None] * len(lanes)
        self._due = {rows: deque() for rows in links}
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
        if self._held[lane] is not None:
            self._fail(f"lane {lane} for {record} still holds {self._held[lane].record}")
        with self._changed:
            if not self._error:
                arrival = self._held[lane] = _Arrival(record, record.status, set(self._links))
                for due in self._due.values():
                    due.append(arrival)

    def wait(self, chunk: int, timeout: float) -> int:
        """Block until every row of the reserved ``chunk`` has arrived and return its status."""
        arrival = self._held[chunk % len(self._lanes)]
        self._wait(
            lambda: arrival.record.chunk == chunk and not arrival.missing,
            lambda: f"rows {sorted(arrival.missing)} of {arrival.record} not here",
            timeout,
        )
        return arrival.status

    def release(self, chunk: int) -> None:
        """The chunk's bytes have been consumed."""
        self._held[chunk % len(self._lanes)] = None

    def drain(self) -> None:
        """Every reservation must have been consumed by now."""
        self._wait(lambda: not any(self._held), lambda: f"unconsumed returns {self._held}", 0)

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
            self._fail(f"rows {rows}: {type(exc).__name__}: {exc}")

    def close(self) -> None:
        for sock in self._links.values():
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)
        for t in self._threads:
            t.join(5)
        for sock in self._links.values():
            sock.close()
