# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The action decoder ported from the official package against the official model's capture."""

import torch

from models.experimental.alpamayo2_edge.common.action import action_to_traj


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
