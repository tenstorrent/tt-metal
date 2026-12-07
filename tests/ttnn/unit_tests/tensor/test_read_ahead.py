# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import threading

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
    with ttnn.read_ahead(paths, depth=depth) as files:
        assert list(files) == paths
    assert not _read_ahead_threads()


def test_read_ahead_passes_through_unreadable_files(tmp_path):
    paths = _write_files(tmp_path, 3)
    paths.insert(1, tmp_path / "missing.bin")
    with ttnn.read_ahead(paths) as files:
        assert list(files) == paths


def test_read_ahead_stops_cleanly_on_early_exit(tmp_path):
    paths = _write_files(tmp_path, 20, size=1 << 20)
    with ttnn.read_ahead(paths, depth=4) as files:
        for i, _ in enumerate(files):
            if i == 1:
                break
    assert not _read_ahead_threads()


def test_read_ahead_rejects_zero_depth(tmp_path, expect_error):
    with expect_error(ValueError, "depth must be at least 1"):
        with ttnn.read_ahead(_write_files(tmp_path, 1), depth=0):
            pass


def test_read_ahead_load_tensor_round_trip(tmp_path):
    expected = [torch.randn(1, 1, 64, 64, dtype=torch.bfloat16) for _ in range(5)]
    paths = []
    for i, tensor in enumerate(expected):
        path = tmp_path / f"tensor_{i}.tensorbin"
        ttnn.dump_tensor(path, ttnn.from_torch(tensor, layout=ttnn.TILE_LAYOUT))
        paths.append(path)

    with ttnn.read_ahead(paths, depth=2) as files:
        loaded = [ttnn.to_torch(ttnn.load_tensor(path)) for path in files]

    for got, want in zip(loaded, expected):
        assert torch.equal(got, want)
