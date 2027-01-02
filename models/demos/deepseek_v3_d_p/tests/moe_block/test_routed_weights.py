# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate routed checkpoint conversion against TTNN's BFP4_B packer."""

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import MODELS, SampleExperts, _bfp4_round_trip
from models.demos.deepseek_v3_d_p.tt.moe_block import routed_weights
from models.demos.deepseek_v3_d_p.tt.moe_block.routed_weights import (
    CheckpointExperts,
    _closest_grid,
    dominant_input,
    project_bfp4,
    round_projection,
)


def test_streamed_grid_matches_dense_rounding():
    g = torch.Generator().manual_seed(221)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    scale = torch.exp2(torch.randint(-12, 1, (64, 4, 1), generator=g).float())
    weights = levels[torch.randint(0, len(levels), (64, 4, 32), generator=g)] * scale
    w = weights.view(64, 128) * torch.sign(torch.randn(64, 128, generator=g))
    w[:16, 0] = 0
    group = w.reshape(4, 16, 128)
    step = torch.exp2(torch.floor(torch.log2(group.abs().amax(1, keepdim=True))) - 2)
    step.clamp_min_(torch.finfo(w.dtype).tiny)

    def project(s):
        return (group / s).round().clamp(-7, 7) * s

    normal, fine = project(step), project(step / 2)
    use_fine = (fine - group).square().sum(1, keepdim=True) < (normal - group).square().sum(1, keepdim=True)
    q, s = _closest_grid(w)
    assert torch.equal(q, torch.where(use_fine, fine, normal))
    assert torch.equal(s, torch.where(use_fine, step / 2, step))


def test_scale_selection_uses_16_outputs_and_preserves_zero_groups():
    # The first 16 outputs benefit from clipping just the outlier. The
    # adjacent 16 at this input need the original exponent.
    w = torch.zeros(32, 64, dtype=torch.bfloat16)
    w[:16, 0] = 0.5
    w[0, 0] = 4
    w[16:, 0] = 6
    q = round_projection(w)
    expected = w.clone()
    expected[0, 0] = 3.5
    assert torch.equal(q, expected)
    assert torch.equal(q, _bfp4_round_trip(q))
    assert w[0, 0] == 4


def test_rounding_ties_preserve_error_and_reduce_directional_error():
    # Eight identical ties in a row. Exactly half must round up to
    # preserve the sum. Neither the sign nor the length of u matters.
    w = torch.full((32, 32), 6.0)
    w[0, :8] = 0.5
    w[16, :8] = -0.5
    u = torch.ones(32)
    ordinary = round_projection(w)
    proposed = project_bfp4(w, u)
    assert torch.equal((ordinary - w).abs(), (proposed - w).abs())
    assert (ordinary - w).mv(u).norm() > 0
    assert (proposed - w).mv(u).norm() == 0
    assert torch.equal(proposed, project_bfp4(w, -2 * u))
    assert torch.equal(proposed, _bfp4_round_trip(proposed))


def test_mxfp4_values_are_packable_and_no_group_has_higher_squared_error():
    g = torch.Generator().manual_seed(402)
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.bfloat16)
    w = grid[torch.randint(8, (96, 64), generator=g)]
    w *= torch.randint(2, w.shape, generator=g) * 2 - 1
    w *= torch.exp2(torch.randint(-8, 4, (96, 2), generator=g).float()).repeat_interleave(32, dim=1)
    w = w.T
    u = torch.randn(96, generator=g)
    base = _bfp4_round_trip(w)
    q = project_bfp4(w, u)

    def errors(m):
        return (m.float() - w.float()).square().reshape(4, 16, 96).sum(dim=1)

    assert q.dtype == w.dtype and q.shape == w.shape
    assert torch.equal(q, _bfp4_round_trip(q))
    assert torch.all(errors(q) <= errors(base))
    assert ((w - q).float() @ u).norm() <= ((w - round_projection(w)).float() @ u).norm()


def test_only_w1_uses_the_layer_direction():
    latent = torch.diag(torch.arange(1.0, 33.0))
    u = dominant_input(latent)
    assert u.shape == (32,) and u[-1].abs() == 1
    w = torch.full((32, 32), 6.0)
    w[0, :8] = 0.5

    class Source:
        n = 8

        def weight(self, expert, projection):
            assert expert == 7 and projection in ("w1", "w2")
            return w

    wrapper = CheckpointExperts(Source(), torch.ones(32, 64))
    assert torch.equal(wrapper.weight(7, "w1"), project_bfp4(w, torch.ones(32)))
    assert torch.equal(wrapper.weight(7, "w2"), round_projection(w))
    assert not torch.equal(wrapper.weight(7, "w1"), wrapper.weight(7, "w2"))


def test_balance_skips_an_oversized_tie_and_keeps_the_next_one():
    w = torch.full((32, 32), 4.0)
    w[0, :3] = torch.tensor([0.5, -0.5, 0.5])
    axis = torch.zeros(32)
    axis[:3] = torch.tensor([8.0, 7.0, 1.0])
    nearest = round_projection(w)
    q = project_bfp4(w, axis)
    assert torch.equal((q - w).abs(), (nearest - w).abs())
    assert torch.equal((q - w) @ axis, torch.zeros(32))
    assert torch.equal(q, project_bfp4(w, -axis))
    assert q[0, 2] == 1 and nearest[0, 2] == 0


def test_checkpoint_only_conversion_is_pack_exact_and_uses_the_same_rule_for_every_expert():
    g = torch.Generator().manual_seed(81)
    levels = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    scale = torch.exp2(torch.randint(-10, 1, (64, 2, 1), generator=g).float())
    w = levels[torch.randint(8, (64, 2, 32), generator=g)] * scale
    w = (w * torch.randn(w.shape, generator=g).sign()).reshape(64, 64).bfloat16()

    class Source:
        n = 2

        def weight(self, expert, projection):
            return w if projection == "w1" else w.T

    down = torch.randn(64, 128, generator=g).bfloat16()
    source = CheckpointExperts(Source(), down)
    for projection in ("w1", "w2"):
        q = source.weight(0, projection)
        assert q.dtype == torch.bfloat16
        assert torch.equal(q, source.weight(1, projection))
        assert torch.equal(q, _bfp4_round_trip(q))
    q = source.weight(1, "w1").float()
    nearest = round_projection(w).float()
    assert torch.equal((w - q).abs(), (w - nearest).abs())
    assert torch.all(((w - q) @ source.direction).abs() <= ((w - nearest) @ source.direction).abs() + 1e-6)
    assert torch.equal(source.weight(1, "w2"), round_projection(w.T))


@pytest.mark.parametrize("model", ["mistral_5_flash", "kimi_k3_1"])
def test_checkpoint_projection_is_order_independent(model, monkeypatch):
    """Exercise the converter at each latent MoE shape. A cold W2 must not require W1."""
    weights = SampleExperts(MODELS[model].cfg)
    down = torch.ones(weights.width["w1"], 1)
    monkeypatch.setattr(routed_weights, "dominant_input", lambda w: w[:, 0])
    keys = [(i, name) for i in (0, weights.n - 1) for name in ("w1", "w2")]

    def load(order):
        weights.read.clear()
        source = CheckpointExperts(weights, down)
        result = {}
        for key in order:
            result[key] = source.weight(*key)
            assert ("direction" in vars(source)) == any(name == "w1" for _, name in result)
        assert weights.read == order
        return result

    first, last = load(keys), load(keys[::-1])
    for key, value in first.items():
        assert torch.equal(value, last[key]) and torch.equal(value, _bfp4_round_trip(value))


def test_invalid_projection_and_direction_are_rejected(expect_error):
    with expect_error(ValueError, "16-output"):
        round_projection(torch.ones(17, 32))
    with expect_error(ValueError, "Nonfinite"):
        round_projection(torch.full((16, 32), float("nan")))
    for direction in (torch.ones(33), torch.full((32,), float("inf"))):
        with expect_error(ValueError, "direction"):
            project_bfp4(torch.ones(16, 32), direction)
