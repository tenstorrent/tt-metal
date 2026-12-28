# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host tests for the policy loss: the per-token weight, and what an update's gradient comes to. No device."""

import math

import numpy as np
import torch

from grpo_lora.loss import EPS, MAX_RATIO, SCALE, importance_weight
from grpo_lora.trajectory import GROUP


class NumpyOps:
    """``importance_weight``'s operations on the host; on device they are ttnn's."""

    le = staticmethod(np.less_equal)
    abs = staticmethod(np.abs)
    exp = staticmethod(np.exp)
    subtract = staticmethod(np.subtract)
    minimum = staticmethod(np.minimum)
    multiply = staticmethod(np.multiply)


def weight(log_prob, behavior):
    return importance_weight(np.asarray(log_prob, np.float64), np.asarray(behavior, np.float64), NumpyOps)


def test_an_unmoved_token_keeps_its_weight():
    behavior = np.log([0.5, 0.25, 0.125])
    assert np.allclose(weight(behavior, behavior), 1.0)


def test_a_token_whose_probability_moved_beyond_eps_is_dropped():
    behavior = math.log(0.5)
    for moved in (0.5 + EPS + 1e-6, 0.5 - EPS - 1e-6):
        assert weight(math.log(moved), behavior) == 0.0
    for kept in (0.5 + EPS - 1e-6, 0.5 - EPS + 1e-6):
        assert np.isclose(weight(math.log(kept), behavior), kept / 0.5, rtol=1e-12)


def test_the_ratio_is_capped():
    # A probability that grew far beyond its behaviour value is both far outside EPS and capped, so the cap only
    # shows where the two probabilities are small enough to stay within EPS of each other.
    assert np.isclose(weight(math.log(1e-4), math.log(1e-9)), MAX_RATIO, rtol=1e-12)
    assert np.isclose(weight(math.log(1e-9), math.log(1e-9 / MAX_RATIO)), MAX_RATIO, rtol=1e-12)


def test_the_weight_is_the_ratio_in_between():
    rng = np.random.default_rng(0)
    behavior = -rng.exponential(0.7, 512)
    log_prob = np.minimum(behavior + rng.normal(0, 0.05, 512), 0.0)
    kept = np.abs(np.exp(log_prob) - np.exp(behavior)) <= EPS
    assert kept.all()
    assert np.allclose(weight(log_prob, behavior), np.exp(log_prob - behavior))


def objective(log_prob, behavior, weights, denominator):
    """The arithmetic ``objective.head`` builds on device, in torch, for one chunk of one group."""
    nll = -log_prob
    factor = torch.as_tensor(weight(-nll.detach().numpy(), behavior.numpy()))
    gain = factor * weights * (1 + (nll.detach() - nll))
    return gain.mean() * (-len(log_prob) / denominator)


def test_an_update_is_the_token_mean_ipo_gradient():
    """After commit()'s rescaling, each token pushes its log probability by its weight times its advantage."""
    rng = np.random.default_rng(1)
    behavior = torch.as_tensor(-rng.exponential(0.7, 128))
    log_prob = torch.minimum(behavior + torch.as_tensor(rng.normal(0, 0.5, 128)), torch.zeros(1)).requires_grad_()
    mask = torch.as_tensor((np.arange(128) >= 5) & (np.arange(128) < 100)).double()
    advantage = 0.75
    targets = int(GROUP * mask.sum().item())  # four trajectories like this one in the update

    objective(log_prob, behavior, mask * advantage, SCALE).backward()
    # commit() rescales the summed gradient by GROUP * SCALE / targets, after sync averages the GROUP rows.
    gradient = log_prob.grad * (GROUP * SCALE / targets) / GROUP

    expected = -weight(log_prob.detach().numpy(), behavior.numpy()) * mask.numpy() * advantage / targets
    assert np.allclose(gradient.numpy(), expected, rtol=1e-12, atol=0)
    # A padded position never pushes anything, whatever its log probability came to.
    assert not gradient.numpy()[mask.numpy() == 0].any()


def test_a_dropped_token_gets_no_gradient():
    behavior = torch.as_tensor(np.log([0.5, 0.5, 0.5, 0.5]))
    log_prob = torch.as_tensor(np.log([0.5, 0.9, 0.1, 0.55])).requires_grad_()
    objective(log_prob, behavior, torch.ones(4).double(), SCALE).backward()
    moved = np.abs(np.exp(log_prob.detach().numpy()) - 0.5) > EPS
    assert list(moved) == [False, True, True, False]
    assert not log_prob.grad.numpy()[moved].any()
    assert (log_prob.grad.numpy()[~moved] != 0).all()
