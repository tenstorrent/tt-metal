# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-A G-A1 (4): the prefill hand-off into the REAL chunked round, CPU only.  The stacked ring ``ring_stack`` [1, 1, 32 (W + 3), 2048] holds the conv history in its roles A, B, C (tile rows 0 .. 95); the hand-off of a lane writes
the three raw rows of ``carry.history`` into row ``32 j + lane`` of role j and nothing else (the W roles, the other lanes' rows and every other element stay bit for bit), the state goes in as before, and the lane's replay count in
the commit table is zeroed (the lane's previous occupant's pending records must not be replayed on the fresh state).  The device ops are the torch stand-in of ``test_wp0b_handoff_no_device``."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b import gdn_dims as GD
from models.demos.blackhole.qwen4_35b_a3b.tests.test_wp0b_handoff_no_device import fake_ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import commit as C
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.gdn_commit import wide as cw
from models.demos.blackhole.qwen4_35b_a3b.ttnn.prefill import sp4_dev


@pytest.mark.parametrize("W", [2, 5, 8])
@pytest.mark.parametrize("lane", [0, 2, 3])
def test_stack_hand_off_writes_the_three_history_roles_of_one_lane(monkeypatch, W, lane):
    monkeypatch.setattr(sp4_dev, "ttnn", fake_ttnn())
    written, cleared = [], []
    gp = NS(write_lane=lambda *a: written.append(a))
    stack = torch.randn(1, 1, 32 * (W + 3), GD.QKV_WIDTH).bfloat16().float()
    before = stack.clone()
    carry = NS(state="cs", history=torch.randn(1, 3, GD.QKV_WIDTH).bfloat16().float())
    ring = [torch.randn(1, 1, 4, GD.QKV_WIDTH) for _ in range(4)]  # the census stub's old slots: not touched
    ring_before = [r.clone() for r in ring]
    shard = NS(
        rows=4, state="st", ring=ring, ring_stack=stack, committer=NS(clear_lane=lambda l: cleared.append(l)), v2=None
    )
    sp4_dev.gdn_hand_off(gp, carry, shard, lane, 10, mesh=None)
    assert written and written[0][3] == lane and cleared == [lane]
    want = before.clone()
    for j in range(3):
        want[0, 0, 32 * j + lane] = carry.history[0, j]
    assert torch.equal(stack, want)  # nothing but the three rows moved
    assert all(torch.equal(a, b) for a, b in zip(ring, ring_before))


def test_stack_hand_off_without_a_committer_still_writes(monkeypatch):
    monkeypatch.setattr(sp4_dev, "ttnn", fake_ttnn())
    stack = torch.zeros(1, 1, 32 * 5, GD.QKV_WIDTH)
    carry = NS(state="cs", history=torch.ones(1, 3, GD.QKV_WIDTH))
    shard = NS(rows=4, state="st", ring=[], ring_stack=stack, committer=None)
    sp4_dev.gdn_hand_off(NS(write_lane=lambda *a: None), carry, shard, 1, 7, mesh=None)
    assert stack[0, 0, [1, 33, 65]].eq(1).all() and stack.sum() == 3 * GD.QKV_WIDTH


# ---- the committer's clear_lane -----------------------------------------------------------------------------------------------------------------------------
def committer(mode, rows=4):
    c = cw.GdnCommitWide.__new__(cw.GdnCommitWide)
    c.mode, c.rows, c.uploads = mode, rows, 0
    c._host = np.zeros(C.table_words(30), dtype=np.int32)
    c._host[:rows] = [3, 8, 0, 1]
    c._upload = lambda: setattr(c, "uploads", c.uploads + 1)
    return c


def test_clear_lane_zeroes_one_word_and_uploads_once(expect_error):
    c = committer(C.PENDING)
    assert c.clear_lane(1) is True and c._host[:4].tolist() == [3, 0, 0, 1] and c.uploads == 1
    assert c.clear_lane(1) is False and c.clear_lane(2) is False and c.uploads == 1  # idempotent: 30 layers call it
    assert (
        c.clear_lane(0) is True and c.clear_lane(3) is True and c._host[:4].tolist() == [0, 0, 0, 0] and c.uploads == 3
    )
    with expect_error(ValueError, match="not one of the 4 lanes"):
        c.clear_lane(4)


def test_clear_lane_is_a_noop_in_snapshot_mode():
    c = committer(C.SNAPSHOT)
    assert c.clear_lane(0) is False and c._host[:4].tolist() == [3, 8, 0, 1] and c.uploads == 0
