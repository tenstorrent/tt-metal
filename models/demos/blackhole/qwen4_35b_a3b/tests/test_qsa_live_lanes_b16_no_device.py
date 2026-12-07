# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""QWEN4_QSA_LIVE_LANES at B = 16 changes nothing (D-245 ruling b: replaces the B = 16 silicon ABBA).

The flag's only consumer is ``QsaShard.__init__`` through ``chain_users`` (``qsa_flag.live_lanes_on()`` has no other caller), and the chain a ``QsaShard`` builds is a function of its lane count and
``qsa_flag.chain_options()``.  At B = 16 the V2 round has 8 users x 2 rows = 16 lanes per pair, every lane live, so ``chain_users`` returns the full pool: the lane count and the chain options, hence the
program set, are the same with the flag on and off.  Below 16 the flag does shrink the pool (the control that this test can fail).
"""
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_flag
from models.demos.blackhole.qwen4_35b_a3b.ttnn.layer import QsaShard

RPU, USERS_PER_PAIR = 2, 8  # MTP k = 1 lanes: 8 users x 2 rows = the 16 lanes of a pair


def lanes(pair, b_total, both=False):
    """The lane count of pair ``pair`` for B live users in the way the 1x4 mesh builds it (``live_users`` = B / 2 per pair) and, with ``both``, also packed pair 0 first (``live_total`` = B: only equal across the pairs at B = 16)."""
    out = set()
    for live_users, live_total in ((b_total // 2, None),) + (((None, b_total),) if both else ()):
        out.add(QsaShard.chain_users(pair, USERS_PER_PAIR, live_total, live_users, qsa_flag.live_lanes_on()) * RPU)
    return out


@pytest.mark.parametrize("b_total", [16])
def test_b16_program_set_is_unchanged_with_live_lanes_on(monkeypatch, b_total):
    monkeypatch.delenv(qsa_flag.ENV_LIVE, raising=False)
    monkeypatch.delenv(qsa_flag.ENV_KSPLIT, raising=False)
    off = {p: lanes(p, b_total, both=True) for p in (0, 1)}
    opts_off = qsa_flag.chain_options()
    monkeypatch.setenv(qsa_flag.ENV_LIVE, "1")
    assert qsa_flag.live_lanes_on() and not qsa_flag.ksplit_on()
    assert (
        {p: lanes(p, b_total, both=True) for p in (0, 1)} == off == {0: {16}, 1: {16}}
    )  # every lane of both pairs live, the pool is the full 16 lanes
    assert (
        qsa_flag.chain_options() == opts_off
    )  # no chain option depends on the flag (only ksplit / tailfuse / FAST ones do)


@pytest.mark.parametrize("b_total", [2, 4, 8, 12, 14])
def test_below_b16_the_flag_shrinks_the_pool(monkeypatch, b_total):
    """The control: for 2 <= B < 16 the flag does change the lane count (this is the saving at B = 4 / 8), so the B = 16 equality above is not vacuous."""
    monkeypatch.delenv(qsa_flag.ENV_LIVE, raising=False)
    monkeypatch.delenv(qsa_flag.ENV_KSPLIT, raising=False)
    off = {p: lanes(p, b_total) for p in (0, 1)}
    monkeypatch.setenv(qsa_flag.ENV_LIVE, "1")
    on = {p: lanes(p, b_total) for p in (0, 1)}
    assert off == {0: {16}, 1: {16}} and on[0] == on[1] == {b_total}  # B / 2 users x 2 rows = B lanes per pair
