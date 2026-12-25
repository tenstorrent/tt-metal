# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Test the algebra before quantization and the original routing loop after quantization."""

import pytest
import torch

from models.demos.deepseek_v3_d_p.tests.moe_block.block_cases import _bfp4_round_trip
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_conversion import _terms
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_input import InputExperts, InputTransform
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.routed_precision import (
    _bfp8_round_trip,
    input_controls,
    metrics,
)


def _weights(seed):
    rng = torch.Generator().manual_seed(seed)
    down = torch.randn(64, 32, generator=rng) * 0.1 + torch.randn(64, 1, generator=rng) @ torch.randn(
        1, 32, generator=rng
    )
    up = torch.randn(96, 64, generator=rng)
    return down.bfloat16(), up.bfloat16()


@pytest.mark.parametrize("seed", [1, 101])
def test_transform_preserves_every_unrounded_input(seed):
    down, up = _weights(seed)
    old = down.float().clone()
    transform = InputTransform(down)
    first = up[:, transform.other].float()
    second = transform.anchor_weight(up)
    folded = torch.cat((first, second), dim=1)
    assert torch.equal(down.float(), old)
    assert torch.equal(transform.down[-16:], old[transform.anchors])
    assert torch.equal(torch.cat((transform.other, transform.anchors)).sort().values, torch.arange(64))
    torch.testing.assert_close(
        folded.double() @ transform.down.double(), up.double() @ down.double(), atol=8e-6, rtol=2e-6
    )


def test_correction_reduces_projected_error_on_the_native_bfp4_grid():
    down, up = _weights(2)
    transform = InputTransform(down)
    primary, correction = transform.terms(up)
    original = _terms(up, 1, up.shape[1])
    for actual, source in zip((primary, correction), original, strict=True):
        assert torch.equal(actual[:, :-16], source[:, transform.other])
        assert torch.equal(_bfp4_round_trip(actual.bfloat16()).float(), actual)
    target = transform.anchor_weight(up)
    a, b = _terms(target, 1, 16)
    assert torch.equal(a, primary[:, -16:])
    before = ((target - a - b) @ transform.direction).abs()
    after = ((target - a - correction[:, -16:]) @ transform.direction).abs()
    assert (after <= before + 1e-6).all()
    assert after.sum() < before.sum()


@pytest.mark.parametrize("bad", [torch.zeros(16, 32), torch.ones(32, 7), torch.full((32, 32), torch.inf)])
def test_rejects_invalid_projection(bad, expect_error):
    with expect_error(ValueError, "finite tile-aligned"):
        InputTransform(bad)


def test_projection_must_match_every_w1_input(expect_error):
    transform = InputTransform(_weights(11)[0])
    with expect_error(ValueError, "every latent channel"):
        transform.terms(torch.zeros(32, 32))


def test_input_controls_score_only_selected_rows():
    down, up = _weights(3)
    inputs = torch.randn(33, 32, generator=torch.Generator().manual_seed(1))
    routes = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.375, 0.625]]).repeat(11, 1)
    shared = torch.ones(33, 64)

    class Source:
        n_experts = 2
        clamp = 0
        _experts = NemoChonkReference._experts

        def __init__(self):
            self.w = {5: {"experts": self, "routed_expert_down_proj.weight": down}}

        def weight(self, expert, projection):
            if projection == "w1":
                return up * (expert + 1)
            return up.T.contiguous() * (2 - expert)

        def component(self, layer, name):
            assert layer == 5
            if name == "router":
                return lambda ctx, x: routes
            if name == "latent_down":
                return lambda ctx, x: x @ down.float().T
            assert name in ("latent_up", "shared_mlp")
            return lambda ctx, x: x

    ref = Source()
    raw = ref._experts(ref.w[5], inputs @ down.float().T, routes)
    observed = input_controls(
        ref, 5, dict(shortcut=inputs, router=routes, shared_out=shared, ffn_norm=shared, routed_out=raw)
    )
    assert observed.pop("assignments") == 44
    transform = InputTransform(down)
    for key, w in (("baseline", down), ("reorder", down[transform.order]), ("folded", transform.down)):
        z = _bfp8_round_trip((inputs @ _bfp8_round_trip(w.T.float()).contiguous()).bfloat16().float())
        if key == "reorder":
            z = z[:, transform.order.argsort()]
        ex = InputExperts(ref, transform if key == "folded" else None)
        final = torch.zeros_like(raw)
        for e in (0, 1):
            pre = z @ ex.weight(e, "w1").T
            h = _bfp8_round_trip(pre.relu().square())
            value = h @ ex.weight(e, "w2").T
            final += routes[:, e, None] * value
        assert observed[key] == pytest.approx(metrics(shared + final, shared + raw), abs=1e-6)
