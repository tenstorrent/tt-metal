# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The reply log while its file cannot be written: it lives, holds a bounded amount, counts what it drops, delays nobody."""

import asyncio
import errno
import json
import os
import threading
import time

import pytest
import reply_log


@pytest.fixture
def log(monkeypatch):
    def make(path, megabytes=1.0):
        monkeypatch.setenv("MUSE_REPLY_LOG", str(path))
        monkeypatch.setenv("MUSE_REPLY_LOG_MB", str(megabytes))
        before = set(threading.enumerate())
        log = reply_log.ReplyLog(app)
        log.waits = 0.05, 0.2
        (log.thread,) = set(threading.enumerate()) - before
        return log

    return make


async def app(scope, receive, send):
    await receive()
    await send({"type": "http.response.start", "status": 200})
    await send({"type": "http.response.body", "body": b'{"id": "x", ', "more_body": True})
    await send({"type": "http.response.body", "body": b'"choices": []}', "more_body": False})


def call(log, n, size=10):
    """n requests; -> what the clients got, the longest one took"""
    got, slowest = [], 0.0

    async def run():
        nonlocal slowest

        async def receive():
            return {"type": "http.request", "body": b'{"prompt": "%s"}' % (b"a" * size)}

        async def send(message):
            got.append(message.get("body", b""))

        for _ in range(n):
            t = time.perf_counter()
            await log({"type": "http", "method": "POST", "path": "/v1/completions"}, receive, send)
            slowest = max(slowest, time.perf_counter() - t)

    asyncio.run(run())
    return b"".join(got), slowest


def until(true, seconds=5):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end, "it did not happen"
        time.sleep(0.01)


def lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


REPLY = b'{"id": "x", "choices": []}'


def test_every_reply_is_a_line(log, tmp_path):
    made = log(tmp_path / "log")
    assert call(made, 5)[0] == REPLY * 5
    until(lambda: len(lines(tmp_path / "log")) == 5)
    for r in lines(tmp_path / "log"):
        assert r["complete"] and r["response"] == {"id": "x", "choices": []} and r["request"]["prompt_chars"] == 12
    until(lambda: made.held == 0)


def test_a_full_disk(log):
    made = log("/dev/full")
    for _ in range(3):
        got, slowest = call(made, 20, size=100_000)
        assert got == REPLY * 20 and slowest < 0.1
        assert made.thread.is_alive() and made.held <= 1e6 and made.queue.qsize() <= 10
        time.sleep(0.1)
    assert made.dropped == 60 - 9  # nine of 100 KB fit in 1 MB


def test_it_writes_again_and_tells_what_it_dropped(log, tmp_path):
    path = tmp_path / "later" / "log"
    made = log(path)
    call(made, 20, size=100_000)
    time.sleep(0.3)
    assert made.thread.is_alive() and made.dropped == 11
    path.parent.mkdir()
    until(lambda: len(lines(path)) == 9)
    assert [r.get("dropped") for r in lines(path)] == [11] + [None] * 8
    until(lambda: made.held == 0)
    call(made, 2)
    until(lambda: len(lines(path)) == 11)
    assert made.dropped == 0


def test_a_line_is_whole_or_absent(log, tmp_path, monkeypatch):
    """The disk fills up in the middle of a line."""
    path, room = tmp_path / "log", [150]

    class Disk:
        def __init__(self, *args, **kwargs):
            self.f = open_(*args, **kwargs)
            self.fileno, self.close = self.f.fileno, self.f.close

        def write(self, data):
            n = min(len(data), room[0])
            if not n:
                raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
            room[0] -= n
            return self.f.write(data[:n])

    open_ = open
    monkeypatch.setattr(reply_log, "open", Disk, raising=False)
    made = log(path)
    call(made, 3)
    until(lambda: room[0] == 0)
    time.sleep(0.1)
    assert lines(path) == []
    room[0] = 10**6
    until(lambda: len(lines(path)) == 3)


def test_a_reply_that_is_no_json_is_kept(log, tmp_path):
    made = log(tmp_path / "log")
    made.app = lambda scope, receive, send: send({"type": "http.response.body", "body": b"\xff no"})
    call(made, 1)
    until(lambda: len(lines(tmp_path / "log")) == 1)
    assert lines(tmp_path / "log")[0]["raw"].endswith(" no")
