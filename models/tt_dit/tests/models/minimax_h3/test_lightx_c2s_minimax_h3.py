# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host tests for temporal C2S on LightX2V."""

from types import SimpleNamespace

import pytest
import torch

from ....pipelines.minimax_h3.pipeline_minimax_h3_lightx_c2s import LightX2VC2SPipeline, phase_handoff, phase_resize
from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline


def test_orthonormal_temporal_crop_preserves_boundaries_and_does_not_mix_phases():
    basis = phase_resize(torch.eye(72), 72, 52)
    torch.testing.assert_close(basis @ basis.T, torch.eye(52))
    for i in (0, -1):
        assert torch.equal(basis[i], torch.eye(72)[i])
    for phase in range(5):
        other = torch.arange(70) % 5 != phase
        assert not basis[1:-1][phase::5, 1:-1][:, other].any()


def test_temporal_noise_never_leaves_the_handoff():
    noise = torch.randn(72 * 3, 8, generator=torch.Generator().manual_seed(41))
    low = phase_resize(noise, 72, 52)
    t = 0.947368443
    coarse = t * low + (1 - t)
    restored, high = phase_handoff(coarse, low, noise, t)
    assert high == pytest.approx(0.9551527)
    torch.testing.assert_close(restored, high * noise + (1 - high), atol=3e-7, rtol=1e-5)


def test_time_grid_rejects_splitting_a_chunk(expect_error):
    with expect_error(ValueError, r"phase_resize requires frame-major rows and 5n\+2 latent grids"):
        phase_resize(torch.eye(72), 72, 60)


def test_phase_request_state_is_scoped(monkeypatch, expect_error):
    pipe = SimpleNamespace(
        _sol_preset=lambda: "lightx2v",
        _requested_sol_schedule=lambda: None,
        task="t2va",
        vsa_config=None,
    )
    pipeline = object.__new__(LightX2VC2SPipeline)
    pipeline.__dict__.update(vars(pipe))
    monkeypatch.setattr(MiniMaxH3TurboPipeline, "__call__", lambda self, *a, **kw: self._c2s_late)
    call = dict(image=object(), last_image=object(), num_frames=243, height=768, width=1344, num_inference_steps=5)
    assert pipeline("scene", phase_c2s=True, **call)
    assert not pipeline._c2s_late
    assert not pipeline("scene", **call)
    with expect_error(
        ValueError, "phase_c2s requires four-step LightX2V FL2V, 243 frames at 1344x768 without Sol or VSA"
    ):
        pipeline("scene", phase_c2s=True, **(call | {"num_frames": 124}))
