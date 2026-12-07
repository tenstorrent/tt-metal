# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Hardware-free test of the adaptive verification-length scheduler (AdaptiveSpec.choose / expected_tokens / conf_report)."""
import torch

from models.demos.blackhole.deepseek_v41_flash.tt.spec_model import AdaptiveSpec


def _mk(times, policy="adapt", hyst=0.0):
    a = AdaptiveSpec.__new__(AdaptiveSpec)
    a.ks, a.times, a.policy, a.cal_a, a.cal_b, a.hyst = sorted(times), dict(times), policy, 1.0, 0.0, hyst
    a.cal_records = []
    a.plain_ok = 0 in times  # as __init__: k=0 (no-spec rounds) is a candidate only when listed
    return a


def test_choice_follows_confidence():
    t = {1: 70.0, 3: 83.0, 5: 100.0}
    a = _mk(t)
    act = torch.ones(16, dtype=torch.bool)
    hi = torch.full((16, 5), 0.97)  # near-certain drafts: longest block wins
    lo = torch.full((16, 5), 0.30)  # hopeless drafts: shortest block wins
    mid = torch.tensor([0.9, 0.8, 0.7, 0.5, 0.4]).repeat(16, 1)
    assert a.choose(hi, act) == 5
    assert a.choose(lo, act) == 1
    assert a.choose(mid, act) == 3
    E = a.expected_tokens(mid, act)
    assert abs(E[1] - 1.9) < 1e-6 and abs(E[3] - (1 + 0.9 + 0.72 + 0.504)) < 1e-6


def test_fixed_and_masking():
    a = _mk({1: 70.0, 3: 83.0}, policy="k3")
    conf = torch.full((4, 5), 0.1)
    assert a.choose(conf, torch.ones(4, dtype=torch.bool)) == 3
    a.policy = "adapt"
    act = torch.tensor([True, False, False, False])
    conf = torch.tensor([[0.95] * 5] + [[0.0] * 5] * 3)  # inactive users must not influence the choice
    assert a.choose(conf, act) == 3


def test_reseed_after_probing_run_logs_round_times():
    """rel7 (fix of d1947e32375): after a run that probed, ``times`` holds int k keys and "probe"; a re-seed sorted int vs str -> TypeError"""
    a = _mk({3: 57.0, 5: 60.0})
    a.times["probe"] = 61.0
    a.runners, a.runner0, a.probe0 = {}, None, None
    a.seedr = type("S", (), {"seed": staticmethod(lambda tokens, lens, first: ("X0", "base"))})()
    logs = []
    a.log = logs.append
    assert a.seed(None, None, None) == ("X0", "base")
    assert "round-time table" in logs[-1] and "probe" in logs[-1]
