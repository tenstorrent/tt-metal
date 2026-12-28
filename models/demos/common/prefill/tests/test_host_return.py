# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The frames, lanes and failures of a loop return through host memory, over loopback."""

import threading
from concurrent import futures
from concurrent.futures import ThreadPoolExecutor
from dataclasses import astuple, replace

import numpy as np
import pytest

from models.demos.common.prefill.runners import host_return as hr

BLOCKS = [(0, 2), (2, 4)]
SIZES = (4096, 64, 32)
TOKEN = b"t" * hr.TOKEN_BYTES
DIGEST = b"d" * hr.DIGEST_BYTES


def record(chunk, epoch=0, status=0, **changes):
    # Chunks 0 and 2 share slot 0 at different offsets. Chunk 1 is another slot at chunk 0's offset.
    slot, start = [(0, 0), (1, 0), (0, 64)][chunk % 3]
    return replace(hr.Record(epoch, chunk, 6, slot, start, start + 64, 1, status), **changes)


def lanes(depth):
    return [[np.zeros(n, np.uint8) for n in SIZES] for _ in range(depth)]


def fill(buffers, chunk, rows):
    for i, b in enumerate(buffers):
        b[:] = (np.arange(len(b)) * 7 + chunk * 31 + rows[0] * 13 + i * 3) % 251


class Pair:
    """Two sending hosts and the receiving host."""

    def __init__(self, depth=3):
        server = hr.listen("127.0.0.1")
        with ThreadPoolExecutor(3) as pool:
            accepted = pool.submit(hr.accept_all, server, TOKEN, DIGEST, BLOCKS, 5)
            socks = {b: pool.submit(hr.connect, server.getsockname(), TOKEN, DIGEST, b, 5) for b in BLOCKS}
            self.socks = {b: s.result() for b, s in socks.items()}
            links = accepted.result()
        server.close()
        self.out = {b: lanes(depth) for b in BLOCKS}
        self.inbox = [{b: lanes(1)[0] for b in BLOCKS} for _ in range(depth)]
        self.tx = {b: hr.ReturnSender(self.socks[b], TOKEN, b, self.out[b]) for b in BLOCKS}
        self.rx = hr.ReturnReceiver(links, TOKEN, self.inbox)

    def send(self, block, r, before=lambda: None):
        if r.status:
            return self.tx[block].post(r)
        lane = self.tx[block].acquire(r, 5)

        def ready():
            before()
            fill(self.out[block][lane], r.chunk, block)

        self.tx[block].post(r, ready)

    def check(self, chunk):
        want = lanes(1)[0]
        for b in BLOCKS:
            fill(want, chunk, b)
            for x, y in zip(self.inbox[chunk % len(self.inbox)][b], want):
                assert (x == y).all(), (chunk, b)

    def close(self):
        for tx in self.tx.values():
            tx.close()
        self.rx.close()


@pytest.fixture
def pair():
    p = Pair()
    yield p
    p.close()


def test_lanes_wrap_across_epochs(pair):
    for epoch, chunks in enumerate((1, 10, 0, 4)):
        for c in range(chunks + 1):
            r = record(c, epoch, status=int(c == chunks))
            if c >= 2:
                assert pair.rx.wait(c - 2, 5).status == 0
                pair.check(c - 2)
                pair.rx.release(c - 2)
            pair.rx.reserve(r)
            for b in BLOCKS:
                pair.send(b, r)
        for c in range(max(0, chunks - 1), chunks + 1):
            assert pair.rx.wait(c, 5).status == int(c == chunks)
            pair.rx.release(c)
        for tx in pair.tx.values():
            tx.drain(5)
        pair.rx.drain()


@pytest.mark.parametrize("late", BLOCKS)
def test_a_late_half_holds_back_later_chunks(pair, late):
    gate = threading.Event()
    for c in range(3):
        pair.rx.reserve(record(c))
        for b in BLOCKS:
            pair.send(b, record(c), before=gate.wait if (b, c) == (late, 0) else lambda: None)
    other = next(b for b in BLOCKS if b != late)
    pair.tx[other].drain(5)
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(pair.rx.wait, 0, 5)
        assert not futures.wait([waiting], 0.2).done
        gate.set()
        assert waiting.result(5).status == 0
    for c in range(3):
        pair.rx.wait(c, 5)
        pair.check(c)
        pair.rx.release(c)


def test_a_failed_half_marks_the_chunk(pair):
    pair.rx.reserve(record(0))
    pair.send(BLOCKS[0], record(0))
    pair.send(BLOCKS[1], record(0, status=4))
    assert pair.rx.wait(0, 5).status == 4
    pair.rx.release(0)
    pair.rx.drain()


def test_a_full_pool_rejects_another_chunk(pair, expect_error):
    for c in range(3):
        pair.rx.reserve(record(c))
    pair.rx.reserve(record(3))
    for report in (lambda: pair.rx.wait(3, 5), pair.rx.drain):
        with expect_error(hr.HostReturnError, "still holds"):
            report()


def test_a_sender_waits_for_its_own_lane(pair, expect_error):
    gate = threading.Event()
    pair.rx.reserve(record(0))
    pair.send(BLOCKS[0], record(0), before=gate.wait)
    with expect_error(hr.HostReturnError, "lane 0"):
        pair.tx[BLOCKS[0]].acquire(record(3), 0.1)
    gate.set()


def raw_frame(r, rows=BLOCKS[0], token=TOKEN, size=sum(SIZES)):
    return hr._FRAME.pack(token, *astuple(r), *rows, size) + b"\0" * size


@pytest.mark.parametrize(
    "frames,message",
    [
        ([raw_frame(record(0, epoch=3))], "is due"),
        ([raw_frame(record(1))], "is due"),
        ([raw_frame(record(0, slot=5))], "is due"),
        ([raw_frame(record(0, levels=0))], "is due"),
        ([raw_frame(record(0, visit=5))], "is due"),
        ([raw_frame(record(0), rows=(2, 4))], "foreign"),
        ([raw_frame(record(0), token=b"x" * 16)], "foreign"),
        ([raw_frame(record(0), size=64)], "carries 64 bytes"),
        ([raw_frame(record(0, status=4), size=64)], "carries 64 bytes"),
        ([raw_frame(record(0)), raw_frame(record(0))], "not asked for"),
        ([raw_frame(record(0))[:-1]], "closed inside"),
        ([raw_frame(record(0))[:20]], "header bytes"),
        ([], "header bytes with 1 returns due"),
    ],
    ids="epoch order slot mtp visit rows launch short fault-payload duplicate torn-payload torn-header peer-gone".split(),
)
def test_bad_frames_stop_the_receiver(pair, frames, message, expect_error):
    pair.rx.reserve(record(0))
    pair.send(BLOCKS[1], record(0))
    sock = pair.socks[BLOCKS[0]]
    for f in frames:
        sock.sendall(f)
    if len(frames) == 1 and len(frames[0]) < sum(SIZES) or not frames or message == "closed inside":
        sock.shutdown(hr.socket.SHUT_WR)
    pair.rx._threads[0].join(5)
    with expect_error(hr.HostReturnError, message):
        pair.rx.wait(0, 5)
    # The error sticks, and reserving stays safe while the caller drains its fabric links.
    pair.rx.reserve(record(1))
    with expect_error(hr.HostReturnError, message):
        pair.rx.wait(1, 5)


def test_a_missing_half_times_out(pair, expect_error):
    pair.rx.reserve(record(0))
    pair.send(BLOCKS[0], record(0))
    with expect_error(hr.HostReturnError, r"rows \[\(2, 4\)\].*not here after"):
        pair.rx.wait(0, 0.2)


def test_a_lost_receiver_fails_the_sender(expect_error):
    p = Pair()
    p.rx.close()
    p.send(BLOCKS[0], record(0))
    with expect_error(hr.HostReturnError, "return of rows"):
        for c in range(3, 30, 3):
            p.send(BLOCKS[0], record(c))
            p.tx[BLOCKS[0]].drain(5)
    p.close()


@pytest.mark.parametrize("token,digest,fails", [(b"x" * 16, DIGEST, "within"), (TOKEN, b"x" * 32, "disagrees")])
def test_only_the_same_launch_and_plan_connect(token, digest, fails, expect_error):
    server = hr.listen("127.0.0.1")
    with ThreadPoolExecutor(1) as pool:
        accepted = pool.submit(hr.accept_all, server, TOKEN, DIGEST, BLOCKS[:1], 1)
        with expect_error((hr.HostReturnError, OSError), ""):
            hr.connect(server.getsockname(), token, digest, BLOCKS[0], 5)
        with expect_error(hr.HostReturnError, fails):
            accepted.result(5)
    server.close()
