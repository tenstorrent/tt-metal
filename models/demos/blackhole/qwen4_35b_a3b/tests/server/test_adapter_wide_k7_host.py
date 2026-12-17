# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (D-796): the plugin adapter at K = 7 with B = 8 (64 rows) and B = 16 (128 rows) against the toy per-lane model, behind QWEN4_WIDE_ROWS64 / QWEN4_WIDE_ROWS128.  Same state machine, same references as
test_adapter_wide_host.py (lossless greedy verify for a good / mixed / perfect / wrong drafter; ``_decode_wide`` checks the verify block [B, 1 + K]); flag off, B = 8 K = 7 is the SpecReject it always was."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_wide as fw  # noqa: E402
from test_adapter_wide_host import drive, make, spec  # noqa: E402,F401

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server import wide  # noqa: E402
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.adapter import Qwen4MTPForCausalLM  # noqa: E402

FLAG = {8: iface.ENV_ROWS64, 16: iface.ENV_ROWS128}


def test_flag_off_b8_k7_is_the_old_reject(monkeypatch, spec):
    monkeypatch.delenv(iface.ENV_ROWS64, raising=False)
    monkeypatch.setenv(wide.ENV, "7")
    r = Qwen4MTPForCausalLM.spec_plan(None, 8, 7)
    assert isinstance(r, spec.SpecReject) and r.supported_k == (1, 2, 3) and "32-row tile limit" in r.reason


@pytest.mark.parametrize("B,K", [(8, 7), (8, 3), (4, 7)])
def test_the_plan_at_64_rows(monkeypatch, spec, B, K):
    monkeypatch.setenv(FLAG[8], "1")
    monkeypatch.setenv(wide.ENV, str(K))
    p = Qwen4MTPForCausalLM.spec_plan(None, B, 7)
    assert isinstance(p, spec.SpecPlan) and (p.effective_k, p.lanes_per_request, p.block_width) == (K, K + 1, K + 1)


def test_b8_k7_needs_the_requested_k(monkeypatch, spec):
    monkeypatch.setenv(FLAG[8], "1")
    monkeypatch.setenv(wide.ENV, "7")
    assert isinstance(Qwen4MTPForCausalLM.spec_plan(None, 8, 3), spec.SpecReject)


@pytest.mark.parametrize("B", [8, 16])
@pytest.mark.parametrize("kind", ["toy", "scripted", "oracle", "wrong"])
def test_every_stream_equals_the_reference_at_k7(monkeypatch, spec, B, kind):
    K = 7
    monkeypatch.setenv(FLAG[B], "1")
    drafter = {
        "toy": fw.ToyDrafter(),
        "scripted": fw.ToyDrafter(script=lambda lane, call: (call + lane) % (K + 1)),
        "oracle": fw.ToyDrafter(script=lambda lane, call: K),
        "wrong": fw.ToyDrafter(script=lambda lane, call: 0),
    }[kind]
    a, model, drv = make(monkeypatch, B, K, drafter=drafter)
    sim = fw.PluginSimK(a, spec, layout="front")
    done = drive(sim, a, seed=B * 10 + K)
    assert len(done) == 3 * B and not model.pending and not drv.bound
    hist = a._wide.adv_hist
    if kind == "oracle":
        assert hist[K + 1] > 0
    if kind == "wrong":
        assert hist[1] == hist.sum()


def test_decode_wide_refuses_a_block_of_the_wrong_width(monkeypatch, spec, expect_error):
    import torch

    monkeypatch.setenv(FLAG[8], "1")
    a, model, drv = make(monkeypatch, 8, 7)
    bad = torch.zeros(8, 4, dtype=torch.long)
    with expect_error(ValueError, r"verify block must be \[8, 8\]"):
        a._decode_wide(bad, bad, None, None, None, {})
