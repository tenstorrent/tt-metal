# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for the MiniMax-H3 rectified-flow Euler scheduler: t = 1 - sigma (1 is clean),
x0 = x_t + sigma*v (a plus), and a sigma grid whose terminal 0 counts toward the step count.
Golden digests come from a run verified bit-exact against the minimax-h3 diffusers branch."""

import hashlib
import math
from types import SimpleNamespace

import pytest
import torch

from ....pipelines.minimax_h3.packing import MINIMAX_H3_KEYFRAME_NOISE_AUG
from ....pipelines.minimax_h3.pipeline_minimax_h3_fast import MiniMaxH3FastPipeline
from ....pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler, refine_sigmas

# shift -> (num sigmas, model evaluations, sha256[:16] of sigmas) at 50 grid points
GOLDEN = {
    12.0: (50, 49, "a7deafcaa754cc05"),
    3.0: (50, 49, "2e303820aa08a609"),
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
        theirs.set_timesteps(50)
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


def _comfy_simple_sigmas(shift, steps):
    """ComfyUI's `simple` schedule on its flow sigmas, typed out from `simple_scheduler` (comfy/samplers.py) and
    `ModelSamplingDiscreteFlow` (comfy/model_sampling.py) at commit 77a66bf3."""
    t = torch.arange(1, 1001) / 1000
    table = shift * t / (1 + (shift - 1) * t)
    return torch.tensor([float(table[-(1 + int(x * len(table) / steps))]) for x in range(steps)] + [0.0])


def _comfy_sample_lcm(model, x, sigmas, noise_sampler):
    """ComfyUI's `sample_lcm` (comfy/k_diffusion/sampling.py) with the flow model's `CONST` sampling
    (comfy/model_sampling.py), typed out at commit 77a66bf3. `model` returns ComfyUI's output, noise minus clean."""
    for i in range(len(sigmas) - 1):
        x = x - model(x, sigmas[i]) * sigmas[i]  # CONST.calculate_denoised
        if sigmas[i + 1] > 0:
            x = sigmas[i + 1] * noise_sampler() + (1.0 - sigmas[i + 1]) * x  # CONST.noise_scaling
    return x


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
@pytest.mark.parametrize("forwards, atol", [(8, 1e-6), (6, 1e-3)])
def test_sigmas_are_comfy_simple_schedule(shift, forwards, atol):
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(forwards + 1)
    assert torch.allclose(scheduler.sigmas, _comfy_simple_sigmas(shift, forwards), rtol=0, atol=atol)


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
def test_lcm_step_matches_comfy_sample_lcm(shift):
    """Every step of a run equals ComfyUI's on the same sigmas, noise and model, whose output here is clean minus
    noise, the other sign."""
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(9)

    def comfy_model(x, sigma):
        return torch.tanh(x) * sigma + 0.25 * x.flip(-1)

    start = torch.randn(3, 128, generator=torch.Generator().manual_seed(11))
    reference_noise = torch.Generator().manual_seed(12)
    reference = _comfy_sample_lcm(
        comfy_model, start, scheduler.sigmas, lambda: torch.randn(start.shape, generator=reference_noise)
    )

    sample, noise = start, torch.Generator().manual_seed(12)
    for i in range(scheduler.num_inference_steps):
        sample = scheduler.lcm_step(i, sample, -comfy_model(sample, scheduler.sigmas[i]), noise)
    assert torch.equal(sample, reference)


def _comfy_sample_res_multistep(model, x, sigmas):
    """ComfyUI's `sample_res_multistep` (comfy/k_diffusion/sampling.py, `res_multistep` at eta 0, cfg_pp off) with
    the flow model's `CONST` sampling, typed out. `model` returns ComfyUI's output, noise minus clean."""
    old_denoised = None
    for i in range(len(sigmas) - 1):
        sigma, sigma_next = float(sigmas[i]), float(sigmas[i + 1])
        denoised = x - model(x, sigmas[i]) * sigma
        if sigma_next == 0 or old_denoised is None:
            x = x + (x - denoised) / sigma * (sigma_next - sigma)
        else:
            t, t_next, t_prev = -math.log(sigma), -math.log(sigma_next), -math.log(float(sigmas[i - 1]))
            h = t_next - t
            c2 = (t_prev - t) / h
            phi1 = math.expm1(-h) / -h
            phi2 = (phi1 - 1) / -h
            x = math.exp(-h) * x + h * ((phi1 - phi2 / c2) * denoised + phi2 / c2 * old_denoised)
        old_denoised = denoised
    return x


@pytest.mark.parametrize("shift", [VIDEO_SHIFT, AUDIO_SHIFT])
@pytest.mark.parametrize("forwards", [6, 8])
def test_res_multistep_step_matches_comfy_sample_res_multistep(shift, forwards):
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(forwards + 1)

    def comfy_model(x, sigma):
        return torch.tanh(x) * sigma + 0.25 * x.flip(-1)

    start = torch.randn(3, 128, generator=torch.Generator().manual_seed(11))
    reference = _comfy_sample_res_multistep(comfy_model, start, scheduler.sigmas)

    sample, clean = start, None
    for i in range(scheduler.num_inference_steps):
        velocity = -comfy_model(sample, scheduler.sigmas[i])
        stepped, clean = scheduler.res_multistep_step(i, sample, velocity, clean)
        if i == 0:  # the first step is the Euler step
            assert torch.allclose(stepped, sample + scheduler.step_coefficient(0) * velocity, rtol=0, atol=1e-6)
        sample = stepped
    assert torch.allclose(sample, reference, rtol=0, atol=1e-5)


def test_lcm_last_step_is_the_clean_latent_and_draws_no_noise():
    scheduler = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    scheduler.set_timesteps(9)
    sample = torch.randn(2, 16, generator=torch.Generator().manual_seed(11))
    velocity = torch.randn(2, 16, generator=torch.Generator().manual_seed(12))
    noise = torch.Generator().manual_seed(13)
    state = noise.get_state()

    last = scheduler.num_inference_steps - 1
    stepped = scheduler.lcm_step(last, sample, velocity, noise)
    assert torch.equal(stepped, sample + float(scheduler.sigmas[last]) * velocity)
    assert torch.equal(noise.get_state(), state)

    scheduler.lcm_step(0, sample, velocity, noise)
    assert not torch.equal(noise.get_state(), state)


def test_lcm_noise_drawn_ahead_steps_to_the_same_bytes():
    """The pipeline draws a step's noise before it reads the model output back (video then audio off one
    generator); the latents and the generator's state after are those of the draw inside the step."""
    video, audio = MiniMaxH3Scheduler(shift=VIDEO_SHIFT), MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    video.set_timesteps(4)
    audio.set_timesteps(4)
    rows = [torch.randn(6, 128, generator=torch.Generator().manual_seed(11)), torch.randn(5, 8).double()]
    inline_rows, ahead_rows = [r.clone() for r in rows], [r.clone() for r in rows]
    inline, ahead = torch.Generator().manual_seed(13), torch.Generator().manual_seed(13)
    for i in range(video.num_inference_steps):
        model = torch.Generator().manual_seed(20 + i)
        velocities = [torch.randn(r.shape, dtype=r.dtype, generator=model) for r in rows]
        drawn = [s.lcm_noise(i, r, ahead) for s, r in zip((video, audio), ahead_rows)]
        if i == video.num_inference_steps - 1:
            assert drawn == [None, None]
        else:
            assert [(n.shape, n.dtype) for n in drawn] == [(r.shape, r.dtype) for r in rows]
        for k, s in enumerate((video, audio)):
            inline_rows[k] = s.lcm_step(i, inline_rows[k], velocities[k], inline)
            ahead_rows[k] = s.lcm_step(i, ahead_rows[k], velocities[k], ahead, drawn[k])
        assert all(torch.equal(a, b) for a, b in zip(inline_rows, ahead_rows))
        assert torch.equal(inline.get_state(), ahead.get_state())


def test_lcm_step_coefficients_step_as_lcm_step_does():
    """The device applies a step as ``keep * sample + gain * model_output + back * noise``: ``lcm_step`` with the
    same noise, on the steps that add noise back and on the one that lands on sigma 0."""
    scheduler = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    scheduler.set_timesteps(4)
    draw = torch.Generator().manual_seed(11)
    sample, velocity, noise = (torch.randn(6, 128, generator=draw) for _ in range(3))
    for i in range(scheduler.num_inference_steps):
        keep, gain, back = scheduler.lcm_step_coefficients(i)
        stepped = keep * sample + gain * velocity + back * noise
        torch.testing.assert_close(stepped, scheduler.lcm_step(i, sample, velocity, draw, noise), rtol=1e-5, atol=1e-6)
    assert (keep, back) == (1.0, 0.0)


def test_lcm_noise_generator_is_seed_plus_one_and_wraps():
    def draw(generator):
        return torch.randn(4, generator=generator)

    assert torch.equal(draw(MiniMaxH3Scheduler.lcm_noise_generator(41)), draw(torch.Generator().manual_seed(42)))
    # the largest seed: seed + 1 is past what manual_seed takes
    assert torch.equal(
        draw(MiniMaxH3Scheduler.lcm_noise_generator(2**64 - 1)), draw(torch.Generator().manual_seed(0))
    )


def test_fasth3_grid_is_the_shifted_dmd_ladder():
    """FastVideo's [999, 749, 500, 250] / 1000 plus the terminal 0, shifted per modality."""
    stub = SimpleNamespace(_warming=False, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    video, audio = MiniMaxH3FastPipeline._build_schedulers(stub, 5)

    expected_video = torch.tensor([11.988 / 11.989, 8.988 / 9.239, 12 / 13, 0.8, 0.0])
    torch.testing.assert_close(video.sigmas, expected_video, rtol=0, atol=1e-6)
    assert video.num_inference_steps == 4
    expected_audio = torch.tensor([2.997 / 2.998, 2.247 / 2.498, 0.75, 0.5, 0.0])
    torch.testing.assert_close(audio.sigmas, expected_audio, rtol=0, atol=1e-6)
    assert audio.num_inference_steps == 4


def _comfy_linear_quadratic_sigmas(steps, denoise, threshold_noise=0.025):
    """ComfyUI's `BasicScheduler("linear_quadratic", steps, denoise)` on a flow model (sigma_max 1), typed out from
    `BasicScheduler.get_sigmas` (comfy_extras/nodes_custom_sampler.py) and `linear_quadratic_schedule`
    (comfy/samplers.py) at commit 77a66bf3."""
    total = int(steps / denoise)
    linear_steps = total // 2
    linear = [i * threshold_noise / linear_steps for i in range(linear_steps)]
    threshold_noise_step_diff = linear_steps - threshold_noise * total
    quadratic_steps = total - linear_steps
    quadratic_coef = threshold_noise_step_diff / (linear_steps * quadratic_steps**2)
    linear_coef = threshold_noise / linear_steps - 2 * threshold_noise_step_diff / (quadratic_steps**2)
    const = quadratic_coef * (linear_steps**2)
    quadratic = [quadratic_coef * (i**2) + linear_coef * i + const for i in range(linear_steps, total)]
    return torch.FloatTensor([1.0 - x for x in linear + quadratic + [1.0]])[-(steps + 1) :]


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("denoise", [0.3, 0.2, 0.45, 0.5])
def test_refine_sigmas_are_comfy_linear_quadratic_at_the_denoise(steps, denoise):
    sigmas = refine_sigmas(steps, denoise)
    assert torch.allclose(sigmas.float(), _comfy_linear_quadratic_sigmas(steps, denoise), rtol=0, atol=1e-6)
    scheduler = MiniMaxH3Scheduler(shift=VIDEO_SHIFT)
    scheduler.set_timesteps(sigmas=sigmas)  # strictly decreasing to 0, or this raises
    assert scheduler.num_inference_steps == steps
