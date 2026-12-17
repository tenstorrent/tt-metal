# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``PleTable.pin`` (QWEN4_PLE_HOST_PIN): the resident anonymous copy gathers the same bytes as the pread / mmap paths; a refusal leaves the table unchanged.
A tiny fake table file (2 parts in one file, no checkpoint, no device).

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_ple_pin_no_device.py
"""

import os

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.ple_host import PleTable

ROWS, W, HDR = 50, 8, 64


@pytest.fixture()
def table(tmp_path):
    data = np.random.default_rng(0).integers(-3000, 3000, size=(2, ROWS, W), dtype=np.int16)
    path = tmp_path / "t.bin"
    path.write_bytes(b"\0" * HDR + data.tobytes())
    fd = os.open(path, os.O_RDONLY)
    t = object.__new__(PleTable)
    t.mode, t.advise, t.rows_per_shard, t.width, t._anon = "pread", False, ROWS, W, None
    t._byte_base = np.array([HDR, HDR + ROWS * W * 2], dtype=np.int64)
    t._fd_of = np.array([fd, fd], dtype=np.int64)
    t._files = {"t": (fd, path.stat().st_size, HDR)}
    t._windows, t._maps = [], []
    return t, data


def test_pin_gathers_same_rows_as_pread(table):
    t, data = table
    ids = np.array([0, 49, 50, 99, 7, 73, 50], dtype=np.int64)
    want = np.empty((ids.size, W), dtype=np.int16)
    t.gather(ids, want)
    assert (want == data.reshape(-1, W)[ids]).all()
    info = t.pin(min_free_gb=0, chunk=100)  # chunk not a row multiple: odd boundaries
    assert info["pinned"] and info["gb"] == round(2 * ROWS * W * 2 / 1e9, 2)
    got = np.empty_like(want)
    t.gather(ids, got)
    assert (got == want).all() and t._anon is not None
    assert t.pin()["pinned"]  # idempotent


def test_pin_refused_when_ram_short(table):
    t, _ = table
    assert t.pin(min_free_gb=1e9)["pinned"] is False and t._anon is None
