# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The host code ported from the official package against the official model's capture: CoT sampling and the action
decoder."""

import torch

from models.experimental.alpamayo2_edge.common.action import action_to_traj
from models.experimental.alpamayo2_edge.common.sampling import process_logits
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tt.generate import sample
from models.experimental.alpamayo2_edge.validation import cases


def test_sampling_matches_official(cfg):
    """The processor chain `generate` runs for the official CoT sampling, and the TT loop's seeded draw from it."""
    captured = load(cases.PROCESSORS)
    logits = captured["logits"].clone()
    assert torch.equal(process_logits(logits, cfg.tokens), captured["scores"])
    draw = sample(logits, tokens=cfg.tokens, generator=torch.Generator().manual_seed(5))
    assert torch.equal(logits, captured["logits"]), "the raw logits must not be modified"
    assert torch.equal(draw, captured["draw"])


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
