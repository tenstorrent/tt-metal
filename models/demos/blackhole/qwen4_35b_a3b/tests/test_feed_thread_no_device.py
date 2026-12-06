# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""``QWEN4_V2_FEED_THREAD`` (D-184) host checks (no device): c1 = the GDN commit's address check moves into the verdict wait.

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_feed_thread_no_device.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import MtpV2Model


def test_flag_parse(monkeypatch):
    monkeypatch.delenv("QWEN4_V2_FEED_THREAD", raising=False)
    assert mtp_v2.feed_levels() == frozenset()
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c1")
    assert mtp_v2.feed_levels() == {"c1"}
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "2")
    with pytest.raises(ValueError, match="FEED_THREAD"):  # allow-pytest.raises: run with --noconftest
        mtp_v2.feed_levels()


class _Committer:
    def __init__(self, order):
        self.order, self.moved = order, False

    def check_addresses(self):
        self.order.append("check")
        if self.moved:
            raise RuntimeError("gdn_commit: layer 0 buffers moved")

    def set_accept(self, acc, check=True):
        self.order.append(("accept", check))

    def run(self):
        self.order.append("run")


def _model(order, B=2):
    """An ``MtpV2Model`` whose device is cut out: ``round`` records the order of launch / check / verdict read, ``commit`` the committer calls."""
    m = MtpV2Model.__new__(MtpV2Model)
    m.B, m.h, m.uses_ple, m._override = B, 1, False, None
    m.stats, m.opts = {"steps": 5}, SimpleNamespace(users=32, context=1000, use_trace=False)
    m.parts, m.ids4, m.stages = SimpleNamespace(upload_ids=lambda ids, buf: None), None, ["A"]
    m._feed_positions = lambda pos: None
    m._run_stage = lambda st, ctx: order.append("launch") or (None, True)
    m._read_verdict_rows = lambda: order.append("read") or (torch.zeros(2 * B, dtype=torch.int64),) * 2
    m.committer, m.ple_lane, m.driver, m.v2 = _Committer(order), None, None, SimpleNamespace(mutate_ring=False)
    m.layers = []
    return m


def _round_commit(m):
    m.round(torch.zeros(m.B, dtype=torch.int64), torch.zeros(m.B, dtype=torch.int64), np.zeros(m.B, dtype=np.int64))
    m.commit(np.zeros(m.B, dtype=np.int64), np.zeros(m.B, dtype=bool))


def test_c1_off_checks_in_set_accept(monkeypatch):
    monkeypatch.delenv("QWEN4_V2_FEED_THREAD", raising=False)
    order = []
    _round_commit(_model(order))
    assert order == [
        "launch",
        "read",
        ("accept", True),
        "run",
    ]  # the shipped order: the check sits between verdict and commit


def test_c1_checks_after_the_launches_before_the_verdict_read(monkeypatch):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c1")
    order = []
    m = _model(order)
    _round_commit(m)
    assert order == ["launch", "check", "read", ("accept", False), "run"]  # once per round, never twice
    assert not m._addr_checked
    order.clear()
    _round_commit(m)
    assert order == ["launch", "check", "read", ("accept", False), "run"]  # every round


def test_c1_a_moved_buffer_still_fails_the_round_loudly(monkeypatch):
    monkeypatch.setenv("QWEN4_V2_FEED_THREAD", "c1")
    order = []
    m = _model(order)
    m.committer.moved = True
    with pytest.raises(RuntimeError, match="moved"):  # allow-pytest.raises: run with --noconftest
        _round_commit(m)
    assert "read" not in order and ("accept", False) not in order  # nothing is committed on a moved buffer
