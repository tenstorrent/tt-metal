# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for the MiniMax-H3 rectified-flow Euler scheduler: t = 1 - sigma (1 is clean),
x0 = x_t + sigma*v (a plus), and N requested steps run N forwards over N + 1 sigmas, as in sglang.
Golden digests pin the N + 1 sigma grid that `test_requested_steps_are_forwards_as_in_sglang` checks
against sglang's formula; when the minimax-h3 diffusers branch is installed, `test_matches_diffusers_reference`
also compares it to diffusers at 51 grid points (diffusers counts grid points, one more than forwards)."""

import hashlib
from types import SimpleNamespace

import pytest
import torch

from ....pipelines.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG
from ....pipelines.minimax_h3.pipeline_minimax_h3_fast import FASTH3_VSA_SPARSITY, MiniMaxH3FastPipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3HyperFlowPipeline, MiniMaxH3TurboPipeline
from ....pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler
from ....pipelines.minimax_h3.weights_minimax_h3 import (
    VSA_REF_KEEP_RATE_ENV,
    VSA_SPARSITY_ENV,
    VSA_TILE_SIZE_ENV,
    resolve_vsa_config,
)

# shift -> (num sigmas, model evaluations, sha256[:16] of sigmas) at 50 steps
GOLDEN = {
    12.0: (51, 50, "9f5aed90908ca157"),
    3.0: (51, 50, "acef7cee872f06e6"),
}

VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0


def _digest(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()[:16]


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
def test_schedule_matches_golden(shift):
    num_sigmas, evaluations, sigma_sha = GOLDEN[shift]
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(50)

    assert scheduler.sigmas.numel() == num_sigmas
    assert _digest(scheduler.sigmas) == sigma_sha
    assert scheduler.num_inference_steps == evaluations
    assert scheduler.timesteps.numel() == evaluations


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
def test_sigma_grid_conventions(shift):
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(50)
    sigmas = scheduler.sigmas

    assert sigmas[0].item() == 1.0
    assert sigmas[-1].item() == 0.0
    assert bool((sigmas[1:] < sigmas[:-1]).all())
    assert torch.equal(scheduler.timesteps, 1.0 - sigmas[:-1])
    assert bool((scheduler.timesteps[1:] > scheduler.timesteps[:-1]).all())
    assert scheduler.timesteps[0].item() == 0.0


def _sglang_time_shift_sigmas(num_steps: int, shift: float) -> torch.Tensor:
    """sglang's `minimax_h3_time_shift_sigmas` (`time_request.py`): N + 1 endpoints for N forwards."""
    sigmas = torch.linspace(1.0, 0.0, num_steps + 1, dtype=torch.float32)
    return shift * sigmas / (1 + (shift - 1) * sigmas)


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
@pytest.mark.parametrize("num_steps", [1, 2, 10, 50])
def test_requested_steps_are_forwards_as_in_sglang(shift, num_steps):
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(num_steps)

    assert scheduler.timesteps.numel() == num_steps
    assert scheduler.num_inference_steps == num_steps
    assert torch.equal(scheduler.sigmas, _sglang_time_shift_sigmas(num_steps, shift))


def test_video_and_audio_schedules_differ():
    video = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    audio = MiniMaxH3Scheduler(shift=AUDIO_SHIFT)
    video.set_timesteps(50)
    audio.set_timesteps(50)

    assert not torch.equal(video.sigmas, audio.sigmas)
    assert video.sigmas[25] > audio.sigmas[25]


def test_step_uses_data_ward_velocity():
    scheduler = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    scheduler.set_timesteps(50)
    sample = torch.zeros(1, 8)
    velocity = torch.ones(1, 8)

    stepped = scheduler.step(velocity, scheduler.timesteps[0], sample)
    assert bool((stepped > 0).all())


@pytest.mark.parametrize("timestep", [0.0, 0.5, MINIMAX_H3_KEYFRAME_NOISE_AUG, 1.0])
def test_scale_noise_is_the_forward_process(timestep):
    """noise_aug is a level, not a schedule entry -- never looked up in self.timesteps."""
    scheduler = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    sample = torch.randn(4, 96, generator=torch.Generator().manual_seed(7))
    noise = torch.randn(4, 96, generator=torch.Generator().manual_seed(8))

    out = scheduler.scale_noise(sample, timestep, noise)
    expected_t = torch.tensor(timestep, dtype=torch.float32)
    assert torch.equal(out, expected_t * sample + (1.0 - expected_t) * noise)


def test_scale_noise_needs_no_schedule():
    """It must work before set_timesteps, since conditioning is prepared first."""
    scheduler = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    sample = torch.ones(2, 8)
    out = scheduler.scale_noise(sample, 1.0, torch.zeros(2, 8))
    assert torch.equal(out, sample)


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
def test_explicit_sigmas_used_verbatim(shift):
    scheduler = MiniMaxH3Scheduler(shift=shift)
    sigmas = [1.0, 0.6, 0.3, 0.0]
    scheduler.set_timesteps(sigmas=sigmas)
    assert torch.equal(scheduler.sigmas, torch.tensor(sigmas, dtype=torch.float32))
    assert scheduler.num_inference_steps == 3


def test_matches_diffusers_reference():
    reference = pytest.importorskip(
        "diffusers.schedulers.scheduling_minimax_h3",
        reason="requires the minimax-h3 diffusers branch",
    )
    for shift in (VIDEO_SHIFT, AUDIO_SHIFT):
        ours = MiniMaxH3Scheduler(shift=shift)
        theirs = reference.MiniMaxH3Scheduler(shift=shift)
        ours.set_timesteps(50)
        # diffusers counts grid points: 51 points are our 50 forwards.
        theirs.set_timesteps(51)
        assert torch.equal(ours.sigmas, theirs.sigmas)
        assert torch.equal(ours.timesteps, theirs.timesteps)

        sample_ours = torch.randn(2, 128, generator=torch.Generator().manual_seed(11))
        sample_theirs = sample_ours.clone()
        generator = torch.Generator().manual_seed(12)
        for index, timestep in enumerate(ours.timesteps):
            velocity = torch.randn(2, 128, generator=generator)
            sample_ours = ours.step(velocity, timestep, sample_ours)
            sample_theirs = theirs.step(velocity, theirs.timesteps[index], sample_theirs, return_dict=False)[0]
        assert torch.equal(sample_ours, sample_theirs)


def test_fasth3_grid_is_the_shifted_dmd_ladder():
    """FastVideo's [999, 749, 500, 250] / 1000 plus the terminal 0, shifted per modality."""
    stub = SimpleNamespace(_warming=False, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    video, audio = MiniMaxH3FastPipeline._build_schedulers(stub, 4)

    expected_video = torch.tensor([11.988 / 11.989, 8.988 / 9.239, 12 / 13, 0.8, 0.0])
    torch.testing.assert_close(video.sigmas, expected_video, rtol=0, atol=1e-6)
    assert video.num_inference_steps == 4
    expected_audio = torch.tensor([2.997 / 2.998, 2.247 / 2.498, 0.75, 0.5, 0.0])
    torch.testing.assert_close(audio.sigmas, expected_audio, rtol=0, atol=1e-6)
    assert audio.num_inference_steps == 4


@pytest.mark.parametrize("keyframe", ["image", "last_image"])
def test_fasth3_refuses_a_keyframe(keyframe, expect_error):
    """The student was distilled for text-to-video+audio only."""
    stub = SimpleNamespace(_warming=False)
    with expect_error(ValueError, "text-to-video\\+audio only"):
        MiniMaxH3FastPipeline.__call__(stub, "prompt", **{keyframe: object()})


def test_hyperflow_refuses_an_adapter_without_its_header(expect_error):
    """Checked before the weights load, so a plain Turbo file fails at once rather than after warmup."""
    stub = SimpleNamespace(hyperflow=None, lora_path="turbo.safetensors")
    with expect_error(ValueError, "turbo.safetensors is not a HyperFlow adapter"):
        MiniMaxH3HyperFlowPipeline._check_adapter(stub)


def test_fasth3_refuses_a_hyperflow_adapter(expect_error):
    stub = SimpleNamespace(hyperflow=object(), lora_path="hyperflow.safetensors")
    with expect_error(ValueError, "hyperflow.safetensors is a HyperFlow adapter"):
        MiniMaxH3FastPipeline._check_adapter(stub)


@pytest.mark.parametrize("hyperflow", [None, object()], ids=["turbo", "hyperflow"])
def test_turbo_takes_either_adapter(hyperflow):
    MiniMaxH3TurboPipeline._check_adapter(SimpleNamespace(hyperflow=hyperflow, lora_path="adapter.safetensors"))


@pytest.mark.parametrize(
    ("pipeline", "task", "shifts"),
    [
        (MiniMaxH3TurboPipeline, "t2va", (6.0, 3.0)),
        (MiniMaxH3TurboPipeline, "ref2va", (12.0, 3.0)),
        (MiniMaxH3HyperFlowPipeline, "t2va", (12.0, 3.0)),
        (MiniMaxH3HyperFlowPipeline, "ref2va", (12.0, 3.0)),
        (MiniMaxH3FastPipeline, "t2va", (12.0, 3.0)),
    ],
)
def test_adapter_default_shifts(pipeline, task, shifts):
    """The published lightx2v 768p adapters run at video shift 6 for t2va/fl2va; the others at the checkpoint's."""
    assert pipeline._default_shifts(task) == shifts


@pytest.mark.parametrize(("env", "sparsity"), [(None, 0.85), ("0.5", 0.5), ("0", None)])
def test_vsa_config_takes_the_trained_sparsity_unless_overridden(monkeypatch, env, sparsity):
    if env is None:
        monkeypatch.delenv(VSA_SPARSITY_ENV, raising=False)
    else:
        monkeypatch.setenv(VSA_SPARSITY_ENV, env)
    vsa_config = resolve_vsa_config(0.85)
    assert (vsa_config and vsa_config.sparsity) == sparsity


@pytest.mark.parametrize(
    ("tile_env", "keep_env", "tile_size", "ref_keep_rate"),
    [
        (None, None, 128, 0.1),
        ("64", None, 64, 0.1),
        (None, "0", 128, None),
        (None, "", 128, None),
        (None, "0.5", 128, 0.5),
    ],
)
def test_vsa_config_takes_the_trained_tiles_unless_overridden(
    monkeypatch, tile_env, keep_env, tile_size, ref_keep_rate
):
    monkeypatch.delenv(VSA_SPARSITY_ENV, raising=False)
    for name, value in ((VSA_TILE_SIZE_ENV, tile_env), (VSA_REF_KEEP_RATE_ENV, keep_env)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    vsa_config = resolve_vsa_config(0.9, 128, 0.1)
    assert (vsa_config.sparsity, vsa_config.tile_size, vsa_config.ref_keep_rate) == (0.9, tile_size, ref_keep_rate)


def test_vsa_config_rejects_an_unknown_tile_size(monkeypatch, expect_error):
    monkeypatch.setenv(VSA_TILE_SIZE_ENV, "96")
    with expect_error(ValueError, "VSA tile size must be one of"):
        resolve_vsa_config(0.9)


def test_fasth3_defaults_to_its_trained_sparsity(monkeypatch):
    monkeypatch.delenv(VSA_SPARSITY_ENV, raising=False)
    received = {}
    monkeypatch.setattr(MiniMaxH3TurboPipeline, "__init__", lambda self, **kwargs: received.update(kwargs))
    MiniMaxH3FastPipeline(lora_path="fasth3.safetensors")
    assert received["vsa_config"].sparsity == FASTH3_VSA_SPARSITY
