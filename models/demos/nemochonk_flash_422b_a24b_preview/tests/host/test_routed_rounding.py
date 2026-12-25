# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Validate the offline Flash weight proposal against TTNN's existing packer."""

import torch

from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import (
    CheckpointExperts,
    HalfInputCorrection,
    HalfInputExperts,
    project_bfp4,
)
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_rounding import (
    RoundedExperts,
    _closest_grid,
    _resolve_ties,
    dominant_input,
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

    u = torch.randn(128, generator=g)
    target = (w - q.view_as(w)) @ u
    delta = 2 * (group - q)
    eligible = (delta.abs() == s) & ((q + delta).abs() <= 7 * s)
    progress = (delta.reshape_as(w) * u * target.sign()[:, None]).relu()
    progress.masked_fill_(~eligible.reshape_as(w), 0)
    flip = (progress > 0) & (progress.cumsum(1) - 0.5 * progress < target.abs()[:, None])
    expected = torch.where(flip, (q + delta).reshape_as(w), q.reshape_as(w))
    assert torch.equal(_resolve_ties(w, q, s, u), expected)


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
    proposed = round_projection(w, u)
    assert torch.equal((ordinary - w).abs(), (proposed - w).abs())
    assert (ordinary - w).mv(u).norm() > 0
    assert (proposed - w).mv(u).norm() == 0
    assert torch.equal(proposed, round_projection(w, -2 * u))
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
    q = round_projection(w, u)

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
        def weight(self, expert, projection):
            assert expert == 7 and projection in ("w1", "w2")
            return w

    wrapper = RoundedExperts({"experts": Source(), "routed_expert_down_proj.weight": torch.ones(32, 64)})
    assert torch.equal(wrapper.weight(7, "w1"), round_projection(w, torch.ones(32)))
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
    source = CheckpointExperts({"experts": Source(), "routed_expert_down_proj.weight": down})
    for projection in ("w1", "w2"):
        q = source.weight(0, projection)
        assert q.dtype == torch.bfloat16
        assert q is source.weight(0, projection)
        assert torch.equal(q, source.weight(1, projection))
        assert torch.equal(q, _bfp4_round_trip(q))
    q = source.weight(1, "w1").float()
    nearest = round_projection(w).float()
    assert torch.equal((w - q).abs(), (w - nearest).abs())
    assert torch.all(((w - q) @ source.direction).abs() <= ((w - nearest) @ source.direction).abs() + 1e-6)
    assert torch.equal(source.weight(1, "w2"), round_projection(w.T))
    assert len(source.pairs) == 2 and all(set(x) == {"w1", "w2"} for x in source.pairs.values())


def test_invalid_projection_and_direction_are_rejected(expect_error):
    with expect_error(ValueError, "16-output"):
        round_projection(torch.ones(17, 32))
    with expect_error(ValueError, "Nonfinite"):
        round_projection(torch.full((16, 32), float("nan")))
    for direction in (torch.ones(33), torch.full((32,), float("inf"))):
        with expect_error(ValueError, "direction"):
            round_projection(torch.ones(16, 32), direction)


def test_half_input_w1_is_uniform_compact_and_verified(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import fitted_digest
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import verify_packing

    g = torch.Generator().manual_seed(421)
    up = torch.randn(96, 64, generator=g).bfloat16()
    down = torch.randn(64, 96, generator=g).bfloat16()

    class Source:
        n = 2

        def weight(self, expert, projection):
            return (up if projection == "w1" else down) * (expert + 1)

    layer = {"experts": Source(), "routed_expert_down_proj.weight": torch.randn(64, 96, generator=g)}
    converted = HalfInputExperts(layer)
    with expect_error(ValueError, "every routed expert"):
        converted.verify_deltas()
    verify_packing(converted)
    converted.verify_deltas()
    assert fitted_digest(converted, converted.delta) != fitted_digest(converted, {})
    for expert in range(2):
        raw = layer["experts"].weight(expert, "w1")
        primary = converted.weight(expert, "w1")
        delta = converted.delta[expert]
        assert delta.shape == (96, 32)
        assert primary.dtype == delta.dtype == torch.bfloat16
        assert torch.equal(primary[:, :32], round_projection(raw[:, :32]))
        assert torch.equal(primary[:, 32:], project_bfp4(raw[:, 32:], converted.direction[32:]))
        before = primary.clone()
        total = converted.effective_weight(expert, "w1")
        assert torch.equal(primary, before)
        assert torch.equal(total[:, 32:], before[:, 32:])
        assert torch.equal(total[:, :32], before[:, :32].float() + delta.float())
        assert (total - raw).norm() < (primary.float() - raw).norm()
        assert converted.effective_weight(expert, "w2") is converted.weight(expert, "w2")
        assert torch.equal(converted.weight(expert, "w2"), round_projection(layer["experts"].weight(expert, "w2")))

    converted.delta[0] = converted.delta[0][:, :16]
    with expect_error(ValueError, "correction for expert 0"):
        converted.verify_deltas()
    with expect_error(ValueError, "whole 32-column tiles"):
        HalfInputExperts({**layer, "routed_expert_down_proj.weight": torch.eye(96)})


def test_uniform_correction_preserves_expert_order_and_has_no_padding(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import verify_packing

    g = torch.Generator().manual_seed(743)
    up = torch.randn(64, 512, generator=g).bfloat16()

    class Source:
        n = 4

        def weight(self, expert, projection):
            return (up if projection == "w1" else up.T.contiguous()) * (expert + 1)

    layer = {"experts": Source(), "routed_expert_down_proj.weight": torch.randn(512, 32, generator=g)}
    converted = HalfInputExperts(layer)
    correction = HalfInputCorrection(converted, 2)
    slots = torch.tensor([[2, 0], [3, 1]])
    with expect_error(ValueError, "every routed expert"):
        correction.prepare(slots)
    verify_packing(converted)
    assert correction.prepare(slots) is slots and correction.k_blocks == 1
    for e in range(4):
        assert correction.delta[e].shape == (64, 256)
        assert torch.equal(correction.weight(e, "w1"), converted.effective_weight(e, "w1"))
        assert torch.equal(correction.weight(e, "w2"), converted.weight(e, "w2"))
    for bad in (slots.flatten(), torch.tensor([[2, 0], [3, 0]])):
        with expect_error(ValueError, "exactly once"):
            correction.prepare(bad)
    with expect_error(ValueError, "equal expert counts"):
        HalfInputCorrection(converted, 3)
    with expect_error(ValueError, "complete 256-input blocks"):
        HalfInputCorrection(HalfInputExperts({**layer, "routed_expert_down_proj.weight": torch.eye(64)}), 2)


def test_paired_terms_keep_k_slices_and_bind_both_corrections(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import PairedCorrection, PairedExperts
    from models.demos.nemochonk_flash_422b_a24b_preview.scripts.stored_replay import conversion_digest, fitted_digest
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.moe_reference import verify_packing
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.packing_fixture import flash_plan

    g = torch.Generator().manual_seed(725)
    raw = {"w1": torch.randn(7168, 1536, generator=g).bfloat16(), "w2": torch.randn(1536, 7168, generator=g).bfloat16()}

    class Source:
        n = 1

        def weight(self, expert, projection):
            assert expert == 0
            return raw[projection]

    layer = {"experts": Source(), "routed_expert_down_proj.weight": torch.randn(1536, 32, generator=g)}
    owners = torch.zeros(1, 1, dtype=torch.int64)
    for name, up, down in (("half-both", 3, 7), ("wide-both", 5, 12), ("full-both", 6, 14)):
        terms = PairedExperts(layer, name)
        pair = PairedCorrection(terms, per_chip=1)
        with expect_error(ValueError, "Incomplete"):
            pair.prepare(owners)
        verify_packing(terms)
        assert torch.equal(pair.prepare(owners), owners)
        assert pair.delta[0].shape == (7168, up * 256)
        assert pair.down_delta[0].shape == (1536, 8 * down * 64)
        for matrix, groups, width in (("w1", 1, up * 256), ("w2", 8, down * 64)):
            w = raw[matrix].float().view(raw[matrix].shape[0], groups, -1)
            q = terms.weight(0, matrix).float().view_as(w)
            restored = pair.weight(0, matrix).view_as(w)
            assert torch.equal(restored[:, :, width:], q[:, :, width:])
            before = (w - q)[:, :, :width]
            assert torch.equal((restored - q)[:, :, :width], round_projection(before.flatten(1)).view_as(before))
            assert (w - restored).norm() < (w - q).norm()
        layout = dict(
            flash_plan(32),
            down_ksplit=8,
            down_weights_per_load=True,
            down_weight_ring_experts=2,
            gate_up_weight_ring_blocks=12,
            up_residual_k_blocks=up,
            down_residual_k_blocks=down,
            # Six equal-width workers fit wholly in each bank on this layout.
            down_bank_patterns=[[bank] * 8 for bank in range(8) for _ in range(6)],
        )
        assert PairedCorrection(terms).check_traffic(layout) == 32 * (2 * 6193152 + up * 1032192 + down * 442368)
        digest = fitted_digest(terms, pair.delta)
        bound = conversion_digest(terms, pair)
        assert bound == pair.bind_down(digest)
        pair.down_delta[0][0, 0] += 1
        assert bound != conversion_digest(terms, pair)
        with expect_error(ValueError, "original owner"):
            pair.prepare(owners + 1)
