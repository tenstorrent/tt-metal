# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``PleTable.warm`` (D-179 follow-up): a WILLNEED that the kernel declines or drops under memory pressure is re-issued on every poll, and after ``stall_s`` without progress the missing runs are
read with blocking sequential ``preadv``.  A fake page cache stands in for ``_page_scan`` / ``_read_runs`` (no table, no device).

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_ple_warm_no_device.py
"""

import os

from models.demos.blackhole.qwen4_35b_a3b.ttnn import ple_host
from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable

PAGE, PAGES = 4096, 1000


class FakeCache:
    """``resident`` = page numbers in the cache; ``willneed(n)`` = pages one WILLNEED request makes resident (0 = the kernel declines it); ``read_works`` = the blocking read fills the pages."""

    def __init__(self, resident=900, willneed=0, read_works=True):
        self.resident, self.willneed, self.read_works = set(range(resident)), willneed, read_works
        self.advised, self.read_calls, self.scans = 0, 0, 0

    def missing(self):
        return sorted(set(range(PAGES)) - self.resident)

    def scan(self, advise=False, runs=None):
        self.scans += 1
        if advise:
            self.advised += 1
            self.resident |= set(self.missing()[: self.willneed])
        if runs is not None:
            m = self.missing()
            start = 0
            for i in range(1, len(m) + 1):
                if i == len(m) or m[i] != m[i - 1] + 1:
                    runs.append((7, m[start] * PAGE, (m[i - 1] - m[start] + 1) * PAGE))
                    start = i
        return PAGES, len(self.resident)

    def read_runs(self, runs, deadline):
        self.read_calls += 1
        total = 0
        for _, off, n in runs:
            if self.read_works:
                self.resident |= set(range(off // PAGE, (off + n) // PAGE))
            total += n
        return total if self.read_works else 0


def table(cache):
    t = PleTable.__new__(PleTable)
    t._page_scan, t._read_runs = cache.scan, cache.read_runs
    return t


def test_stalled_willneed_is_reissued_every_poll_and_recovered_by_the_blocking_read():
    c = FakeCache(resident=900, willneed=0)  # the kernel never serves the readahead
    info = table(c).warm(timeout_s=10, poll_s=0.005, stall_s=0.05)
    assert info["before"] == 0.9 and info["after"] == 1.0
    assert info["pread_passes"] == 1 and info["pread_bytes"] == 100 * PAGE
    assert c.advised >= 4  # WILLNEED was asked again on every poll, not once


def test_a_served_willneed_never_needs_the_blocking_read():
    c = FakeCache(resident=900, willneed=10)
    info = table(c).warm(timeout_s=10, poll_s=0.01, stall_s=0.5)
    assert info["after"] == 1.0 and info["pread_passes"] == 0 and c.read_calls == 0


def test_slow_but_steady_progress_is_not_a_stall():
    c = FakeCache(resident=900, willneed=1)  # one page per poll: slow, but progress every poll
    info = table(c).warm(timeout_s=10, poll_s=0.01, stall_s=0.3)
    assert info["after"] == 1.0 and info["pread_passes"] == 0


def test_a_timeout_reports_the_measured_residency_not_a_rounded_up_one():
    c = FakeCache(resident=980, willneed=0, read_works=False)  # nothing helps
    info = table(c).warm(timeout_s=0.3, poll_s=0.01, stall_s=0.05)
    assert info["after"] == 0.98 and info["pread_passes"] >= 1 and info["pread_bytes"] == 0


def test_already_resident_returns_at_once():
    c = FakeCache(resident=PAGES)
    info = table(c).warm(timeout_s=10, poll_s=0.01, stall_s=0.05)
    assert info["before"] == info["after"] == 1.0 and info["pread_passes"] == 0 and c.advised == 1


def test_read_runs_chunks_and_stops_at_eof_and_deadline(tmp_path, monkeypatch):
    import time

    f = tmp_path / "t.bin"
    f.write_bytes(os.urandom(1 << 20))
    t = PleTable.__new__(PleTable)
    t.READ_CHUNK = 1 << 18
    calls = []
    real = os.preadv
    monkeypatch.setattr(
        ple_host.os, "preadv", lambda fd, bufs, off: calls.append((off, len(bufs[0]))) or real(fd, bufs, off)
    )
    fd = os.open(f, os.O_RDONLY)
    try:
        far = time.perf_counter() + 60
        assert t._read_runs([(fd, 100, 700_000)], far) == 700_000
        assert [n for _, n in calls] == [1 << 18, 1 << 18, 700_000 - 2 * (1 << 18)]  # chunked
        assert [o for o, _ in calls] == [100, 100 + (1 << 18), 100 + 2 * (1 << 18)]  # sequential
        calls.clear()
        assert t._read_runs([(fd, (1 << 20) - 1000, 5000)], far) == 1000  # a run past the end of the file stops at EOF
        calls.clear()
        assert t._read_runs([(fd, 0, 1 << 20)], time.perf_counter() - 1) == 0 and not calls  # deadline over: no read
    finally:
        os.close(fd)
