# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host tests of the disk tier (``kv_store/disk.py``): no ttnn, no device. Host frames are ``MemHost`` arrays of 4
chips; the files live in pytest's temporary directory."""

from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
import pytest

from models.experimental.hy4_preview.fused.kv_store import disk as kd
from models.experimental.hy4_preview.fused.kv_store import frames as fr

CHIPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
PART = 64 * 1024 + 512  # (a multiple of 512, not of 4096: the serving form's parts are such)
MODEL = {"checkpoint": "test", "layers": 6, "draft_steps": None, "rope_pairing": "interleaved", "latent_scale": 1.0}


def host_of(part=PART, frames=8, chips=CHIPS, seed=0):
    host = kd.MemHost(part, regions=1, coords=chips, region_bytes=part * frames)
    rng = np.random.default_rng(seed)
    for c in host.coords:
        host.regions[c][0][:] = rng.integers(0, 256, part * frames, dtype=np.uint8)
    return host


def open_disk(host, path, frames=8, **kw):
    stamp = kd.kv_stamp(MODEL, [fr.LATENT, fr.INDEX], host.coords, host.frame_bytes)
    return kd.DiskFrames(host, path, frames, stamp, **kw)


class Waiter:
    """Collects (ticket, error) as the disk reports them."""

    def __init__(self, disk):
        self.disk, self.ended, self.cv = disk, {}, threading.Condition()
        disk.notify(self._wake)

    def _wake(self):
        with self.cv:
            self.cv.notify_all()

    def wait(self, *tickets, timeout=30.0):
        deadline = time.monotonic() + timeout
        while True:
            for t, err in self.disk.poll():
                self.ended[t] = err
            if all(t in self.ended for t in tickets):
                return [self.ended[t] for t in tickets]
            left = deadline - time.monotonic()
            assert left > 0, f"tickets {tickets} did not end"
            with self.cv:
                self.cv.wait(min(left, 0.05))


def snapshot(host, frame):
    return [host.view(c, frame).copy() for c in host.coords]


def test_bytes_round_trip(tmp_path):
    host = host_of()
    disk = open_disk(host, tmp_path / "kv")
    w = Waiter(disk)
    before = {f: snapshot(host, f) for f in range(8)}
    (err,) = w.wait(disk.start("spill", [(0, 3), (1, 5)]))
    assert err is None
    for f in (0, 1):
        for c in host.coords:
            host.view(c, f)[:] = 0
    (err,) = w.wait(disk.start("load", [(3, 4), (5, 6)]))
    assert err is None
    for got, want in ((4, 0), (6, 1)):
        assert all(np.array_equal(a, b) for a, b in zip(snapshot(host, got), before[want]))
    for f in (2, 3, 5, 7):  # neighbours untouched
        assert all(np.array_equal(a, b) for a, b in zip(snapshot(host, f), before[f]))
    disk.close()


def test_the_layout(tmp_path):
    host = host_of()
    disk = open_disk(host, tmp_path / "kv", frames=6)
    assert disk.part_slot == -(-PART // 4096) * 4096 and disk.frame_slot == 4 * disk.part_slot
    assert os.path.getsize(disk.path) == 6 * disk.frame_slot
    w = Waiter(disk)
    w.wait(disk.start("spill", [(2, 4), (7, 1)]))
    with open(disk.path, "rb") as f:
        for h, d in ((2, 4), (7, 1)):
            for ci, c in enumerate(host.coords):
                f.seek(d * disk.frame_slot + ci * disk.part_slot)
                assert f.read(PART) == host.view(c, h).tobytes(), (h, d, ci)
    disk.close()


@pytest.mark.parametrize("part, slot", [(14_788_608, 14_790_656), (14_968_832, 14_970_880)])
def test_the_serving_parts(tmp_path, part, slot):
    chips = CHIPS[:2]
    host = host_of(part, frames=2, chips=chips)
    disk = open_disk(host, tmp_path / "kv", frames=3)
    assert (disk.part_slot, disk.frame_slot) == (slot, 2 * slot)
    assert os.path.getsize(disk.path) == 3 * 2 * slot
    w = Waiter(disk)
    assert w.wait(disk.start("spill", [(0, 0), (1, 2)])) == [None]
    assert os.stat(disk.path).st_blocks * 512 < 3 * 2 * slot  # sparse: frame 1 never written
    for c in chips:
        host.view(c, 0)[:] = 0
    assert w.wait(disk.start("load", [(2, 0)])) == [None]
    assert all(np.array_equal(host.view(c, 0), host.view(c, 1)) for c in chips)
    disk.close()
    every = [(r, c) for r in range(8) for c in range(4)]
    layout = kd.kv_stamp(MODEL, [fr.LATENT, fr.INDEX], every, part)["layout"]
    assert (layout["part_slot"], layout["frame_slot"]) == (slot, 32 * slot)
    if part == 14_968_832:
        assert layout["frame_slot"] == 479_068_160


def test_stamp_lock_crash_and_close(tmp_path):
    host = host_of()
    path = tmp_path / "kv"
    disk = open_disk(host, path)
    stamp = json.loads((path / "stamp.json").read_text())
    assert stamp["format"] == "hy4-kv-disk" and stamp["version"] == 1 and stamp["pid"] == os.getpid()
    assert stamp["layout"]["part_bytes"] == PART and stamp["model"] == MODEL and len(stamp["digest"]) == 64
    with pytest.raises(RuntimeError, match="in use"):  # allow-pytest.raises: a host assertion, no device
        open_disk(host, path)
    w = Waiter(disk)
    w.wait(disk.start("spill", [(0, 0)]))
    disk._drop_lock()  # (a killed server: its lock is gone, its files stay)
    disk._closed = True
    (path / "frames.bin").write_bytes(b"\x5a" * 4096)
    (path / "stamp.json").write_text(json.dumps(dict(stamp, digest="0" * 64)))
    again = open_disk(host, path)
    assert again.found["same"] is False and again.found["digest"] == "0" * 64 and again.found["blocks_bytes"] > 0
    with pytest.raises(ValueError, match="no finished spill"):  # allow-pytest.raises: a host assertion, no device
        again.start("load", [(0, 1)])
    again.close()
    assert sorted(os.listdir(path)) == ["LOCK"]
    third = open_disk(host, path)
    assert third.found == {}
    third.close()


def test_changed_bytes_end_in_a_crc_error(tmp_path):
    host = host_of()
    disk = open_disk(host, tmp_path / "kv")
    w = Waiter(disk)
    w.wait(disk.start("spill", [(0, 2)]))
    with open(disk.path, "r+b") as f:
        f.seek(2 * disk.frame_slot + 3 * disk.part_slot + 100)
        f.write(b"\xff\x00\xff")
    (err,) = w.wait(disk.start("load", [(2, 5)]))
    assert err == "crc mismatch: disk frame 2, chip 3"
    disk.close()


def test_buffered_gives_the_same_bytes(tmp_path, monkeypatch):
    host = host_of()
    direct = open_disk(host, tmp_path / "a")
    buffered = open_disk(host, tmp_path / "b", direct=False)
    assert buffered.mode == "buffered"
    w1, w2 = Waiter(direct), Waiter(buffered)
    w1.wait(direct.start("spill", [(1, 1)]))
    w2.wait(buffered.start("spill", [(1, 1)]))
    with open(direct.path, "rb") as a, open(buffered.path, "rb") as b:
        a.seek(direct.frame_slot)
        b.seek(buffered.frame_slot)
        assert a.read(direct.frame_slot) == b.read(buffered.frame_slot)
    w2.wait(buffered.start("load", [(1, 6)]))
    assert all(np.array_equal(host.view(c, 6), host.view(c, 1)) for c in host.coords)
    direct.close()
    buffered.close()

    def no_direct(path):
        raise OSError(22, "Invalid argument")

    monkeypatch.setattr(kd, "_open_direct", no_direct)
    fallback = open_disk(host, tmp_path / "c")
    assert fallback.mode == "buffered"
    fallback.close()


@pytest.mark.parametrize("how", ["fail", "short"])
def test_a_failed_write_is_an_error_ticket(tmp_path, monkeypatch, how):
    host = host_of()
    disk = open_disk(host, tmp_path / "kv")
    w = Waiter(disk)
    real = os.pwrite

    def bad(fd, data, offset):
        if how == "fail":
            raise OSError(28, "No space left on device")
        return 0

    monkeypatch.setattr(os, "pwrite", bad)
    (err,) = w.wait(disk.start("spill", [(0, 0), (1, 1)]))
    assert err is not None and ("No space" in err if how == "fail" else "short write" in err)
    monkeypatch.setattr(os, "pwrite", real)
    with pytest.raises(ValueError):  # allow-pytest.raises: a host assertion, no device
        disk.start("load", [(0, 3)])  # (no valid bit)
    assert w.wait(disk.start("spill", [(2, 2)])) == [None]
    assert w.wait(disk.start("load", [(2, 3)])) == [None]
    assert disk.stats()["errors"] == 1
    disk.close()


def _blocking(real, fails: bool, parts: int = 4):
    """A patch of os.pwrite / os.preadv: every call waits for the event, except, with ``fails``, the one that makes
    ``parts`` calls, which raises at once (so that one part fails while the others are running)."""
    gate, calls, lock = threading.Event(), [], threading.Lock()

    def fake(*a):
        with lock:
            calls.append(a[2] if len(a) > 2 else None)
            last = len(calls) == parts
        if last and fails:
            raise OSError(5, "Input/output error")
        assert gate.wait(30)
        return real(*a)

    return fake, gate, calls


def test_a_ticket_waits_for_the_running_parts(tmp_path, monkeypatch):
    host = host_of()
    disk = open_disk(host, tmp_path / "kv")
    w = Waiter(disk)
    w.wait(disk.start("spill", [(0, 0)]))
    # a load: one part fails at once, three block: the ticket ends only when they returned
    fake, gate, calls = _blocking(os.preadv, True)
    monkeypatch.setattr(os, "preadv", fake)
    ticket = disk.start("load", [(0, 4)])
    deadline = time.monotonic() + 10
    while len(calls) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert len(calls) == 4
    time.sleep(0.2)
    assert disk.poll() == [] and not disk.idle() and disk.stats()["running"] == 3
    gate.set()
    (err,) = w.wait(ticket)
    assert "Input/output error" in err and disk.idle()
    monkeypatch.undo()
    # an abort of a running spill
    fake, gate, calls = _blocking(os.pwrite, False)
    monkeypatch.setattr(os, "pwrite", fake)
    ticket = disk.start("spill", [(1, 1)])
    while len(calls) < 4 and time.monotonic() < deadline + 10:
        time.sleep(0.01)
    disk.abort(ticket)
    time.sleep(0.2)
    assert disk.poll() == []
    gate.set()
    assert w.wait(ticket) == ["aborted"]
    monkeypatch.undo()
    with pytest.raises(ValueError):  # allow-pytest.raises: a host assertion, no device
        disk.start("load", [(1, 5)])  # (an aborted spill leaves no valid bit)
    # a failing spill
    fake, gate, calls = _blocking(os.pwrite, True)
    monkeypatch.setattr(os, "pwrite", fake)
    ticket = disk.start("spill", [(2, 2)])
    while len(calls) < 4 and time.monotonic() < deadline + 20:
        time.sleep(0.01)
    time.sleep(0.2)
    assert disk.poll() == []
    gate.set()
    (err,) = w.wait(ticket)
    assert "Input/output error" in err
    monkeypatch.undo()
    disk.close()


def test_many_jobs_and_a_load_behind_spills(tmp_path, monkeypatch):
    host = host_of(frames=32, seed=3)
    disk = open_disk(host, tmp_path / "kv", frames=32, workers=8)
    w = Waiter(disk)
    before = {f: snapshot(host, f) for f in range(16)}
    tickets = [disk.start("spill", [(f, 31 - f)]) for f in range(16)]
    assert w.wait(*tickets) == [None] * 16
    tickets = [disk.start("load", [(31 - f, 16 + f)]) for f in range(16)]
    assert w.wait(*tickets) == [None] * 16
    for f in range(16):
        assert all(np.array_equal(a, b) for a, b in zip(snapshot(host, 16 + f), before[f])), f
    # 8 spills queued on the spill threads (slowed down), then a load: it does not wait behind them
    real = os.pwrite

    def slow(*a):
        time.sleep(0.01)
        return real(*a)

    monkeypatch.setattr(os, "pwrite", slow)
    spills = [disk.start("spill", [(f, f)]) for f in range(8)]
    load = disk.start("load", [(31, 20)])
    order = []
    while len(order) < 9:
        for t, err in disk.poll():
            assert err is None
            order.append(t)
        time.sleep(0.002)
    assert order.index(load) < order.index(spills[-1]), order
    monkeypatch.undo()
    disk.close()


@pytest.mark.parametrize("raises", [False, True])
def test_close_during_work(tmp_path, monkeypatch, raises):
    host = host_of(frames=16)
    path = tmp_path / "kv"
    disk = open_disk(host, path, frames=16, workers=8)  # (4 spill threads)
    gate, calls, lock = threading.Event(), [], threading.Lock()

    def held(*a):
        with lock:
            calls.append(a[2])
        assert gate.wait(30)
        if raises:
            raise OSError(5, "Input/output error")
        return len(a[1])  # (nothing written: the file is removed anyway)

    monkeypatch.setattr(os, "pwrite", held)
    disk.start("spill", [(f, f) for f in range(8)])  # 32 parts on 4 threads
    deadline = time.monotonic() + 10
    while len(calls) < 4 and time.monotonic() < deadline:
        time.sleep(0.01)
    closer = threading.Thread(target=disk.close)
    closer.start()
    time.sleep(0.2)
    assert closer.is_alive()  # (running parts are joined)
    gate.set()
    closer.join(30)
    assert not closer.is_alive()
    assert len(calls) == 4  # queued parts did not run
    assert sorted(os.listdir(path)) == ["LOCK"]
    with pytest.raises(RuntimeError, match="closed"):  # allow-pytest.raises: a host assertion, no device
        disk.start("spill", [(0, 0)])


# ---- disk.precheck: the launch's check of the directory before the build ------------------------------------------
SLOT = 4 * -(-PART // 4096) * 4096  # (a frame of the 4 chips' parts)


def test_precheck_makes_a_missing_directory(tmp_path):
    where = tmp_path / "a" / "b" / "kv"
    got = kd.precheck(where, 8, SLOT)
    assert where.is_dir() and got["directory"] == str(where) and got["left"] is None
    assert got["bytes_needed"] == 8 * SLOT and got["bytes_free"] >= got["bytes_needed"]
    assert sorted(os.listdir(where)) == ["LOCK"]  # (the probe file is gone; the lock file stays, unlocked)
    disk = open_disk(host_of(), where)  # (the lock is free after the check)
    disk.close()


def test_precheck_refuses_a_held_lock(tmp_path):
    disk = open_disk(host_of(), tmp_path / "kv")
    with pytest.raises(  # allow-pytest.raises: a host assertion, no device
        RuntimeError, match=f"in use \\(LOCK held by pid {os.getpid()}"
    ):  # allow-pytest.raises: a host assertion, no device
        kd.precheck(tmp_path / "kv", 8, SLOT)
    disk.close()
    kd.precheck(tmp_path / "kv", 8, SLOT)


@pytest.mark.skipif(os.geteuid() == 0, reason="root writes into a read-only directory")
def test_precheck_refuses_a_read_only_directory(tmp_path):
    where = tmp_path / "kv"
    where.mkdir()
    where.chmod(0o500)
    try:
        with pytest.raises(RuntimeError, match="not writable"):  # allow-pytest.raises: a host assertion, no device
            kd.precheck(where, 8, SLOT)
        with pytest.raises(RuntimeError, match="cannot be made"):  # allow-pytest.raises: a host assertion, no device
            kd.precheck(where / "below", 8, SLOT)
    finally:
        where.chmod(0o700)


def test_precheck_refuses_too_little_space(tmp_path, monkeypatch):
    real = os.statvfs

    class Small:
        def __init__(self, st):
            self.f_frsize, self.f_bavail = st.f_frsize, (3 * SLOT) // st.f_frsize

    monkeypatch.setattr(kd.os, "statvfs", lambda p: Small(real(p)))
    monkeypatch.delenv("HY4_DISK_OVERCOMMIT", raising=False)
    with pytest.raises(RuntimeError, match="no space"):  # allow-pytest.raises: a host assertion, no device
        kd.precheck(tmp_path / "kv", 8, SLOT)
    assert kd.precheck(tmp_path / "kv", 3, SLOT)["left"] is None
    monkeypatch.setenv("HY4_DISK_OVERCOMMIT", "1")
    assert kd.precheck(tmp_path / "kv", 8, SLOT)["bytes_needed"] == 8 * SLOT


def test_precheck_reports_a_left_over_file(tmp_path):
    host = host_of()
    path = tmp_path / "kv"
    disk = open_disk(host, path)
    Waiter(disk).wait(disk.start("spill", [(0, 0), (1, 1)]))
    digest = disk.stamp["digest"]
    disk._drop_lock()  # (a killed server: its lock is gone, its files stay)
    disk._closed = True
    got = kd.precheck(path, 8, SLOT)
    left = got["left"]
    assert left["path"] == str(path / "frames.bin") and left["bytes"] == 8 * SLOT and left["digest"] == digest
    assert 2 * SLOT <= left["blocks_bytes"] < 8 * SLOT  # (sparse: the two frames written, and not all of the file)
    assert (path / "frames.bin").exists()  # (reported, not removed: DiskFrames removes it when the tier opens)
    again = open_disk(host, path)
    assert again.found["blocks_bytes"] == left["blocks_bytes"]
    again.close()


def test_mock_disk_with_a_delay_ends_aborted_jobs_as_disk_frames_does():
    """The mock's disk tier (``_NoDisk``, what PrefillDecodeModel uses under HY4_MOCK=1): delay 0 ends a job in
    ``start`` (an abort then changes nothing); delay N ends it on the N-th poll; an abort of a running job ends it
    on the next poll with error "aborted", as DiskFrames.abort does, so that the engine test's stage "tiers" meets
    an aborted spill on the mock as it will on the board."""
    now = kd._NoDisk(8)
    t = now.start("spill", [(0, 0)])
    now.abort(t)
    assert now.poll() == [(t, None)] and now.idle()
    disk = kd._NoDisk(8, delay=3)
    a, b = disk.start("spill", [(0, 0)]), disk.start("load", [(1, 1)])
    assert disk.poll() == [] and not disk.idle() and disk.stats()["running"] == 2
    disk.abort(a)
    assert disk.poll() == [(a, "aborted")]
    assert disk.poll() == [(b, None)] and disk.idle()
    disk.abort(b)  # (ended: it keeps its result)
    assert disk.poll() == [] and disk.stats() == dict(jobs=2, running=0, aborted=1, mode="mock")
