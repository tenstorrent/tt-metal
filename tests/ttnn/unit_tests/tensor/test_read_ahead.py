# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import os
import threading
import time

import pytest
import torch

import ttnn


def _write_files(directory, count, size=4096):
    paths = []
    for i in range(count):
        path = directory / f"file_{i}.bin"
        path.write_bytes(bytes([i % 256]) * size)
        paths.append(path)
    return paths


def _read_ahead_threads():
    return [t for t in threading.enumerate() if t.name.startswith("ttnn_read_ahead")]


@pytest.mark.parametrize("depth", [1, 3, 8, 32])
def test_read_ahead_yields_every_file_in_order(tmp_path, depth):
    paths = _write_files(tmp_path, 10)
    with ttnn.operations.core._read_ahead(paths, depth=depth) as files:
        assert list(files) == paths
    assert not _read_ahead_threads()


def test_read_ahead_passes_through_unreadable_files(tmp_path):
    paths = _write_files(tmp_path, 3)
    paths.insert(1, tmp_path / "missing.bin")
    with ttnn.operations.core._read_ahead(paths) as files:
        assert list(files) == paths


def test_read_ahead_stops_cleanly_on_early_exit(tmp_path):
    paths = _write_files(tmp_path, 20, size=1 << 20)
    with ttnn.operations.core._read_ahead(paths, depth=4) as files:
        for i, _ in enumerate(files):
            if i == 1:
                break
    assert not _read_ahead_threads()


def test_read_ahead_stops_reads_in_flight_on_early_exit(tmp_path, monkeypatch):
    # With depth 1, file 1 starts reading once file 0 is done. The caller stops after file 0, so file 1's
    # read is cut short at a chunk boundary instead of running to the end of the file.
    chunk = 4096
    monkeypatch.setattr(ttnn.operations.core, "_READ_AHEAD_CHUNK_BYTES", chunk)
    size = 1 << 20
    paths = _write_files(tmp_path, 2, size=size)

    lock = threading.Lock()
    bytes_read = 0
    real_preadv = os.preadv

    def slow_preadv(fd, buffers, offset, *args):
        nonlocal bytes_read
        time.sleep(0.001)
        n = real_preadv(fd, buffers, offset, *args)
        with lock:
            bytes_read += n
        return n

    monkeypatch.setattr(os, "preadv", slow_preadv)
    with ttnn.operations.core._read_ahead(paths, depth=1) as files:
        next(files)

    assert not _read_ahead_threads()
    assert bytes_read < size + size // 2


def test_read_ahead_early_exit_waits_only_for_the_read_in_flight(tmp_path, monkeypatch):
    # File 1's first chunk is held in storage while the caller leaves after file 0. The exit blocks until
    # that one chunk returns, then finishes without reading any more of file 1 and leaves no threads.
    chunk = 4096
    monkeypatch.setattr(ttnn.operations.core, "_READ_AHEAD_CHUNK_BYTES", chunk)
    paths = _write_files(tmp_path, 3, size=4 * chunk)
    held = os.path.realpath(paths[1])

    entered = threading.Event()
    gate = threading.Event()
    lock = threading.Lock()
    held_offsets = []
    real_preadv = os.preadv

    def gated_preadv(fd, buffers, offset, *args):
        if os.readlink(f"/proc/self/fd/{fd}") == held:
            with lock:
                held_offsets.append(offset)
            if offset == 0:
                entered.set()
                assert gate.wait(timeout=30), "the held read was never released"
        return real_preadv(fd, buffers, offset, *args)

    monkeypatch.setattr(os, "preadv", gated_preadv)
    exited = threading.Event()

    def caller():
        with ttnn.operations.core._read_ahead(paths, depth=2) as files:
            next(files)
            entered.wait(timeout=30)
        exited.set()

    thread = threading.Thread(target=caller)
    thread.start()
    try:
        assert entered.wait(timeout=30)
        assert not exited.wait(timeout=0.2), "the exit did not wait for the read in flight"
    finally:
        gate.set()
    assert exited.wait(timeout=5), "the exit kept waiting after the read in flight returned"
    thread.join()

    assert held_offsets == [0]
    assert not _read_ahead_threads()


def test_read_ahead_rejects_zero_depth(tmp_path, expect_error):
    with expect_error(ValueError, "depth must be at least 1"):
        with ttnn.operations.core._read_ahead(_write_files(tmp_path, 1), depth=0):
            pass


def test_read_ahead_load_tensor_round_trip(tmp_path):
    expected = [torch.randn(1, 1, 64, 64, dtype=torch.bfloat16) for _ in range(5)]
    paths = []
    for i, tensor in enumerate(expected):
        path = tmp_path / f"tensor_{i}.tensorbin"
        ttnn.dump_tensor(path, ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT))
        paths.append(path)

    with ttnn.operations.core._read_ahead(paths, depth=2) as files:
        loaded = [ttnn.to_torch(ttnn.load_tensor(path)) for path in files]

    for got, want in zip(loaded, expected):
        assert torch.equal(got, want)


class _RecordingReader:
    """Stands in for the read-ahead helper and records what it was asked to read, and when.

    A file listed in `gates` blocks until its event is set, so a test can hold reads in flight.
    """

    def __init__(self, gates=None, delay=0.0):
        self.lock = threading.Lock()
        self.cond = threading.Condition(self.lock)
        self.started = []
        self.finished = set()
        self.active = 0
        self.max_active = 0
        self.gates = gates or {}
        self.delay = delay

    def __call__(self, file_name, stop):
        with self.cond:
            self.started.append(file_name)
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.cond.notify_all()
        gate = self.gates.get(file_name)
        if gate is not None:
            assert gate.wait(timeout=30), f"{file_name} was never released"
        if self.delay:
            time.sleep(self.delay)
        with self.cond:
            self.active -= 1
            self.finished.add(file_name)
            self.cond.notify_all()

    def wait_started(self, count, timeout=30):
        with self.cond:
            return self.cond.wait_for(lambda: len(self.started) >= count, timeout=timeout)


def test_read_ahead_starts_reading_on_entry(tmp_path, monkeypatch):
    # Reads begin as soon as the context is entered, before the caller takes the first file, and no more
    # than `depth` of them start while none has finished.
    depth = 3
    paths = [str(tmp_path / f"file_{i}.bin") for i in range(8)]
    gates = {path: threading.Event() for path in paths}
    reader = _RecordingReader(gates=gates)
    monkeypatch.setattr(ttnn.operations.core, "_read_into_page_cache", reader)

    with ttnn.operations.core._read_ahead(paths, depth=depth) as files:
        assert reader.wait_started(depth)
        time.sleep(0.2)
        with reader.lock:
            assert sorted(reader.started) == paths[:depth]
        for gate in gates.values():
            gate.set()
        assert list(map(str, files)) == paths


@pytest.mark.parametrize("depth", [1, 3, 8])
def test_read_ahead_bounds_lookahead_and_finishes_each_read_first(tmp_path, monkeypatch, depth):
    # When file i is handed to the caller, its read has finished, no read past file i + depth has started,
    # and at no point do more than `depth` reads run at once.
    paths = [str(tmp_path / f"file_{i}.bin") for i in range(12)]
    reader = _RecordingReader(delay=0.01)
    monkeypatch.setattr(ttnn.operations.core, "_read_into_page_cache", reader)

    with ttnn.operations.core._read_ahead(paths, depth=depth) as files:
        for i, path in enumerate(files):
            with reader.lock:
                assert str(path) in reader.finished
                assert max(paths.index(p) for p in reader.started) <= i + depth
            time.sleep(0.01)  # the caller's own load, during which later reads keep running

    assert reader.max_active <= depth
    assert sorted(reader.started) == sorted(paths)


def test_read_ahead_waits_for_a_slow_read(tmp_path, monkeypatch):
    # A file is not handed to the caller until its read finishes, however long that takes.
    paths = [str(tmp_path / f"file_{i}.bin") for i in range(3)]
    gate = threading.Event()
    reader = _RecordingReader(gates={paths[0]: gate})
    monkeypatch.setattr(ttnn.operations.core, "_read_into_page_cache", reader)
    released = threading.Event()

    def release_later():
        time.sleep(0.3)
        released.set()
        gate.set()

    releaser = threading.Thread(target=release_later)
    releaser.start()
    with ttnn.operations.core._read_ahead(paths, depth=2) as files:
        first = next(files)
        assert released.is_set()
        assert str(first) == paths[0]
        list(files)
    releaser.join()


def test_read_into_page_cache_reads_every_chunk(tmp_path, monkeypatch):
    # The helper reads a file that spans several chunks from start to end, one chunk at a time.
    chunk = 4096
    monkeypatch.setattr(ttnn.operations.core, "_READ_AHEAD_CHUNK_BYTES", chunk)
    path = tmp_path / "file.bin"
    path.write_bytes(bytes(range(256)) * ((2 * chunk + 100) // 256 + 1))
    size = path.stat().st_size

    reads = []
    real_preadv = os.preadv

    def recording_preadv(fd, buffers, offset, *args):
        n = real_preadv(fd, buffers, offset, *args)
        reads.append((offset, n))
        return n

    monkeypatch.setattr(os, "preadv", recording_preadv)
    ttnn.operations.core._read_into_page_cache(str(path), threading.Event())

    data_reads = [(offset, n) for offset, n in reads if n > 0]
    assert [offset for offset, _ in data_reads] == list(range(0, size, chunk))
    assert sum(n for _, n in data_reads) == size
