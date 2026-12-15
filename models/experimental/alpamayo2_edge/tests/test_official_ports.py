# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The host code ported from the official package against the official model's capture: the action in-proj's
Fourier features, the Euler integrator, the expert's positions and mask, the TT expert's cache mask and positions,
and the action decoder."""

import pytest
import torch

from models.experimental.alpamayo2_edge.common.action import (
    action_features,
    action_to_traj,
    euler_sample,
    expert_mask,
    expert_position_ids,
)
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tt.expert.inputs import expert_cache_mask, expert_positions
from models.experimental.alpamayo2_edge.tt.text.model_config import MAX_CACHE_LEN
from models.experimental.alpamayo2_edge.validation import cases


# Not the `weights` fixture's name: overriding it would also reparametrize the fixtures that depend on it.
@pytest.mark.parametrize("weight_set", cases.WEIGHTS)
def test_euler_sample_matches_official(cfg, weight_set):
    """Fed the official velocities, the integrator retraces the official flow: the same x and t at every step, in the
    official number of steps, and the same actions."""
    official = load(cases.FORCED, weight_set)
    assert len(official["flow_t"]) == cfg.action.steps
    steps = []

    def official_velocity(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        step = len(steps)
        steps.append((x, t))
        return official["flow_v"][step]

    actions = euler_sample(official_velocity, official["flow_x"][0], cfg.action.steps)
    for step, (x, t) in enumerate(steps):
        assert torch.equal(x, official["flow_x"][step]), step
        assert torch.equal(t, official["flow_t"][step]), step
    assert torch.equal(actions, official["actions"])


def test_expert_position_ids_match_official(cfg, sample_inputs, official):
    captured = official["expert_position_ids"]
    batch = captured.shape[1]
    rope_deltas = sample_inputs.rope_deltas.repeat_interleave(batch, dim=0)
    positions = expert_position_ids(official["offsets"], rope_deltas, cfg.action.n_waypoints)
    assert torch.equal(captured, positions.expand(3, -1, -1))


def test_tt_expert_inputs_match_official(cfg, sample_inputs, official):
    """The TT expert's mask over the whole cache shows the action tokens what the official mask over the prefix and
    the action tokens does, and nothing between; its positions are the official ones."""
    prefix, n = int(official["offsets"][0]), cfg.action.n_waypoints
    captured = official["expert_attention_mask"][0, 0] == 0
    visible = expert_cache_mask(prefix, MAX_CACHE_LEN, n) == 0
    assert torch.equal(visible[:, :prefix], captured[:, :prefix])
    assert torch.equal(visible[:, -n:], captured[:, prefix:])
    assert not visible[:, prefix:-n].any()
    rope_delta = int(sample_inputs.rope_deltas.reshape(-1)[0])
    assert torch.equal(expert_positions(prefix, rope_delta, n), official["expert_position_ids"][:, 0])


def test_expert_frame_keeps_each_rows_offset():
    """The capture forces one CoT on every row; rows whose anchors differ each get their own mask and positions."""
    offsets, rope_deltas, prefix, n = torch.tensor([3297, 3384]), torch.tensor([[-80], [-80]]), 3392, 64
    mask = expert_mask(offsets, prefix, n)
    blocked = torch.finfo(mask.dtype).min
    for row, offset in enumerate(offsets.tolist()):
        assert (mask[row, :, :, :offset] == 0).all()
        assert (mask[row, :, :, offset:prefix] == blocked).all()
        assert (mask[row, :, :, prefix:] == 0).all()
    positions = expert_position_ids(offsets, rope_deltas, n)
    assert torch.equal(positions, offsets[:, None] + rope_deltas + torch.arange(n))


def test_action_to_traj_matches_official(cfg, sample_inputs, official):
    """The course-heading unicycle decoder on the official actions gives the official trajectory."""
    batch = official["actions"].shape[0]
    xyz, rot = action_to_traj(
        official["actions"],
        sample_inputs.ego_history_xyz.repeat_interleave(batch, dim=0),
        sample_inputs.ego_history_rot.repeat_interleave(batch, dim=0),
        cfg.action,
    )
    torch.testing.assert_close(xyz, official["xyz"], rtol=0, atol=1e-5)
    torch.testing.assert_close(rot, official["rot"], rtol=0, atol=1e-6)


def test_action_features_match_official(cfg):
    """The features the official in-proj feeds its trunk, at one flow step's actions and time."""
    captured = load(cases.BLOCKS, "checkpoint")["in_proj"]
    features = action_features(captured["x"], captured["t"], cfg.action)
    torch.testing.assert_close(features, captured["features"], rtol=0, atol=1e-5)


def test_action_features_rejects_bad_shapes(cfg, expect_error):
    n = cfg.action.n_waypoints
    with expect_error(ValueError, "expected 2 action dims"):
        action_features(torch.zeros(1, n, 3), torch.zeros(1, 1, 1), cfg.action)
    with expect_error(ValueError, "expected flow time"):
        action_features(torch.zeros(1, n, 2), torch.zeros(1, 1), cfg.action)
