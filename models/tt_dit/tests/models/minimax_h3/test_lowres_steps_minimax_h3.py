# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for the low-res first steps (`MINIMAX_H3_LOWRES_STEPS`): the schedule split, the noise and
hand-off maths, what each of the two denoise stages is given, a start or last frame job that asks for them, which
requests run them by default, and where the full-resolution stage then starts the Sol-Attn schedule
(`H3_SOL_COUNT_LOWRES`)."""

import dataclasses
import hashlib
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

import ttnn

from ....models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from ....models.transformers.minimax_h3 import transformer_minimax_h3
from ....pipelines.events import null_callback
from ....pipelines.minimax_h3 import pipeline_minimax_h3, policy
from ....pipelines.minimax_h3.packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    build_packed_sequence,
    patchify_video_latents,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from ....pipelines.minimax_h3.packing_ref2va import (
    MiniMaxH3PreparedReference,
    MiniMaxH3Reference,
    build_ref2va_packed_sequence,
)
from ....pipelines.minimax_h3.pipeline_minimax_h3 import (
    EROS_MAX_BETA7_FIX1,
    LOWRES_DEFAULTS,
    LOWRES_FREE_PICTURES_ENV,
    LOWRES_SCALE_ENV,
    LOWRES_STEPS_ENV,
    LOWRES_UPSCALE_ENV,
    WARMUP_SPLIT_VOICE_ENV,
    MiniMaxH3Pipeline,
    draw_request_latents,
    lowres_handoff_rows,
    lowres_noise_rows,
)
from ....pipelines.minimax_h3.pipeline_minimax_h3_fast import MiniMaxH3FastPipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import MiniMaxH3FlashPipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from ....pipelines.minimax_h3.policy import (
    EROS_MAX_BETA7_FIX1,
    EROS_MAX_V1_TURBO,
    EROS_MAX_V1_TURBO_MYSTIC_025,
    FAST_SOUND_ENV,
    FIRST_LATENT_HOLD_ENV,
    MINIMAX_H3_DURATIONS_S,
    PROMPT_KEYFRAMES_ENV,
    REFINE_COLOR_ENV,
    REFINE_DENOISE_ENV,
    REFINE_SOUND_ENV,
    REFINE_STEPS_ENV,
    SAMPLER_ENV,
    SolSchedule,
    get_num_frames,
    sol_schedule,
)
from ....pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler
from .test_decode_order_minimax_h3 import PROMPT_REUSE_ENV
from .test_decode_order_minimax_h3 import _pipeline as _decode_pipeline

PATCH = (1, 2, 2)
CHANNELS, FRAMES, HEIGHT, WIDTH = 4, 3, 8, 12
SHAPE = (FRAMES, HEIGHT, WIDTH, CHANNELS, PATCH, HEIGHT // 2, WIDTH // 2)
AUDIO_LATENTS = 5


def _scheduler(shift=12.0, grid_points=9):
    scheduler = MiniMaxH3Scheduler(shift=shift)
    scheduler.set_timesteps(grid_points)
    return scheduler


def _layout(height=HEIGHT, width=WIDTH, anchors=(), frames=FRAMES):
    return build_packed_sequence(torch.ones(7, dtype=torch.long), frames, height, width, AUDIO_LATENTS, PATCH, anchors)


@pytest.mark.parametrize("steps", [1, 2, 7])
def test_windows_split_the_schedule(steps):
    scheduler = _scheduler()
    total = scheduler.num_inference_steps
    first, rest = scheduler.window(0, steps), scheduler.window(steps, total)

    assert torch.equal(torch.cat([first.timesteps, rest.timesteps]), scheduler.timesteps)
    coefficients = [first.step_coefficient(i) for i in range(steps)]
    coefficients += [rest.step_coefficient(i) for i in range(total - steps)]
    assert coefficients == [scheduler.step_coefficient(i) for i in range(total)]
    assert (first.num_inference_steps, rest.num_inference_steps) == (steps, total - steps)


@pytest.mark.parametrize("height, width", [(32, 48), (24, 36)])  # 16x24 is 1/2 of the first, 2/3 of the second
def test_lowres_noise_is_the_low_frequencies_of_the_noise(height, width):
    # Still unit variance, and below its own highest frequency it is the request's noise.
    video = torch.randn((1, CHANNELS, 16, height, width), generator=torch.Generator().manual_seed(0))
    rows = lowres_noise_rows(patchify_video_latents(video, PATCH), 16, height, width, CHANNELS, PATCH, 16, 24)
    lowres = unpatchify_video_tokens(rows, 16, 16, 24, CHANNELS, PATCH)

    assert abs(float(lowres.std()) - 1.0) < 0.02
    spectrum, lowres_spectrum = torch.fft.fft2(video, norm="ortho"), torch.fft.fft2(lowres, norm="ortho")
    assert torch.allclose(lowres_spectrum[..., :8, :12], spectrum[..., :8, :12], atol=1e-4)
    # The one frequency that is the highest on both axes has the power of every other.
    assert torch.allclose(lowres_spectrum[..., 8, 12].real, spectrum[..., -8, -12].real * 2**0.5, atol=1e-4)


def test_handoff_upscales_in_space_only():
    # One value per low-res frame: every full-resolution pixel of that frame gets it, no frame bleeds into the next.
    frames = torch.arange(FRAMES, dtype=torch.float32).reshape(1, 1, FRAMES, 1, 1)
    lowres = patchify_video_latents(frames.expand(1, CHANNELS, FRAMES, HEIGHT // 2, WIDTH // 2), PATCH)
    expected = patchify_video_latents(frames.expand(1, CHANNELS, FRAMES, HEIGHT, WIDTH), PATCH)

    assert torch.equal(lowres_handoff_rows(lowres, torch.zeros_like(expected), 0.0, *SHAPE), expected)


def test_a_bicubic_handoff_is_each_frames_own_bicubic_upscale():
    lowres = torch.randn((1, CHANNELS, FRAMES, HEIGHT // 2, WIDTH // 2), generator=torch.Generator().manual_seed(4))
    noise = torch.zeros((FRAMES * (HEIGHT // 2) * (WIDTH // 2), CHANNELS * 4))
    rows = lowres_handoff_rows(patchify_video_latents(lowres, PATCH), noise, 0.0, *SHAPE, "bicubic")

    upscaled = unpatchify_video_tokens(rows, FRAMES, HEIGHT, WIDTH, CHANNELS, PATCH)
    for frame in range(FRAMES):
        expected = torch.nn.functional.interpolate(lowres[:, :, frame], size=(HEIGHT, WIDTH), mode="bicubic")
        assert torch.equal(upscaled[:, :, frame], expected)


def _stage_pipeline(calls, pdd=None):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    pipeline.transformer_config = {"patch_size": PATCH}
    pipeline.vae_config = SimpleNamespace(latent_channels=CHANNELS)
    pipeline._pdd_active = pdd
    pipeline._log = lambda message: None

    def denoise(transformer, layout, prompt, video, audio, scheduler, audio_scheduler, **kwargs):
        calls.append((layout, prompt, video.clone(), scheduler, audio_scheduler, pipeline._pdd_active, kwargs))
        # The stand-in model: the low-res video comes out all 2.0, and each audio step adds one.
        video.fill_(2.0)
        audio.add_(float(audio_scheduler.num_inference_steps))
        return video, audio

    pipeline._denoise = denoise
    return pipeline


def _run_lowres(
    pipeline,
    scheduler,
    audio_scheduler,
    layout=None,
    width=WIDTH,
    frames=FRAMES,
    height=HEIGHT,
    condition=None,
    audio=None,
    **job,
):
    """`_denoise_lowres` on a request's noise, behind the full-size `condition` rows of a frame or reference job;
    `job` is what only such a job passes. With what it returns, whether `_first_pass` said the stage the request
    asked for does not run."""
    layout = layout or _layout(height, width, frames=frames)
    noise = torch.randn(
        (frames * (height // 2) * (width // 2), CHANNELS * 4), generator=torch.Generator().manual_seed(2)
    )
    if condition is not None:
        noise = torch.cat([condition, noise])
    if audio is None:
        audio = torch.zeros((AUDIO_LATENTS * MINIMAX_H3_AUDIO_CHANNELS, 3))
    steps = scheduler.num_inference_steps
    stage = pipeline._first_pass(
        layout, steps, frames, height, width, job.get("lowres_condition_rows"), job.get("lowres_job")
    )
    result = pipeline._denoise_lowres(
        "transformer",
        layout,
        "prompt",
        noise,
        audio,
        scheduler,
        audio_scheduler,
        frames,
        height,
        width,
        AUDIO_LATENTS,
        None,
        **job,
        stage=stage,
    )
    return layout, noise, audio, (*result, isinstance(stage, str))


def _condition_rows(anchors, seed=3):
    """Stand-ins for a frame job's condition rows: at full size, and at half the height and width."""
    generator = torch.Generator().manual_seed(seed)
    rows = len(anchors) * (HEIGHT // 2) * (WIDTH // 2)
    return [torch.randn((count, CHANNELS * 4), generator=generator) for count in (rows, rows // 4)]


@pytest.mark.parametrize(
    "steps, kwargs",
    [
        ("8", {}),  # no full-resolution forward left
        ("2", {"width": 10}),  # 10 does not halve onto 2x2 patches
        # condition rows that came without their low-size form: ref2va, a frame job that did not ask for the stage
        ("2", {"layout": _layout(anchors=("first",)), "keyframe_anchors": ("first",)}),
        (
            "2",  # a reference job's audio condition rows have no low size
            {
                "layout": dataclasses.replace(_layout(anchors=("first",)), num_condition_audio_rows=4),
                "keyframe_anchors": ("first",),
                "lowres_condition_rows": _condition_rows(("first",))[1],
            },
        ),
    ],
)
def test_requests_the_stage_does_not_apply_to_run_as_before(monkeypatch, steps, kwargs):
    monkeypatch.setenv(LOWRES_STEPS_ENV, steps)
    calls = []
    scheduler, audio_scheduler = _scheduler(12.0), _scheduler(3.0)
    _layout_, noise, audio, result = _run_lowres(_stage_pipeline(calls), scheduler, audio_scheduler, **kwargs)

    # the rows and schedules as they came, and the word that the stage it asked for did not run
    assert result[0] is noise and result[1] is audio and result[2:] == (scheduler, audio_scheduler, True)
    assert not calls


@pytest.mark.parametrize("steps", [1, 2])
def test_lowres_stage_hands_off_video_and_carries_audio(monkeypatch, steps):
    monkeypatch.setenv(LOWRES_STEPS_ENV, str(steps))
    calls = []
    scheduler, audio_scheduler = _scheduler(12.0), _scheduler(3.0)
    layout, noise, audio, result = _run_lowres(_stage_pipeline(calls), scheduler, audio_scheduler)
    assert float(scheduler.sigmas[steps]) > 0.0, "the parent schedule keeps its own sigmas"
    video_rows, audio_rows, rest, audio_rest, no_lowres = result
    assert not no_lowres

    lowres_layout, prompt, lowres_video, first, audio_first, _pdd, kwargs = calls[0]
    assert len(calls) == 1 and kwargs["first_stage"] is True and prompt == "prompt"
    # Same text and audio rows, a quarter of the video rows.
    assert lowres_layout.sequence_length == layout.sequence_length - 3 * lowres_video.shape[0]
    assert torch.equal(lowres_layout.text_indices, layout.text_indices)
    assert torch.equal(lowres_video, lowres_noise_rows(noise, *SHAPE))

    # Video: its last low-res step lands on clean, then the upscale is re-noised to the next step's sigma.
    assert first.step_coefficient(steps - 1) == float(scheduler.sigmas[steps - 1])
    sigma = float(scheduler.sigmas[steps])
    assert torch.allclose(video_rows, (1.0 - sigma) * 2.0 + sigma * noise)
    assert torch.equal(rest.sigmas, scheduler.sigmas[steps:])

    # Audio: the same rows, stepped through the first `steps` of their own schedule and no further.
    assert audio_rows is audio and torch.equal(audio, torch.full_like(audio, float(steps)))
    assert torch.equal(torch.cat([audio_first.sigmas, audio_rest.sigmas[1:]]), audio_scheduler.sigmas)


@pytest.mark.parametrize(
    "steps, upscale, mode",
    [("8", None, "bicubic"), ("8", "trilinear", "trilinear"), ("2", None, "trilinear"), ("2", "bicubic", "bicubic")],
)
def test_ahead_of_a_refine_pass_the_stage_may_run_every_forward_and_upscales_as_asked(
    monkeypatch, steps, upscale, mode
):
    monkeypatch.setenv(LOWRES_STEPS_ENV, steps)
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    monkeypatch.delenv(LOWRES_UPSCALE_ENV, raising=False)
    if upscale:
        monkeypatch.setenv(LOWRES_UPSCALE_ENV, upscale)
    modes, handoff = [], pipeline_minimax_h3.lowres_handoff_rows
    monkeypatch.setattr(
        pipeline_minimax_h3, "lowres_handoff_rows", lambda *a, **kw: modes.append(a[-1]) or handoff(*a, **kw)
    )
    calls = []
    pipeline = _stage_pipeline(calls)
    pipeline._warming = False
    _layout_, _noise, audio, result = _run_lowres(pipeline, _scheduler(12.0), _scheduler(3.0))
    video_rows, _audio, rest, audio_rest, _no_lowres = result

    forwards = int(steps)
    assert modes == [mode] and len(calls) == 1 and calls[0][3].num_inference_steps == forwards
    assert rest.num_inference_steps == audio_rest.num_inference_steps == 8 - forwards
    if forwards == 8:
        # No forward is left at full resolution: the clean estimate's upscale with no noise on it, the sound done.
        assert torch.allclose(video_rows, torch.full_like(video_rows, 2.0))
        assert torch.equal(audio, torch.full_like(audio, 8.0))


def test_warm_up_which_runs_no_refine_pass_keeps_a_full_resolution_forward(monkeypatch):
    monkeypatch.setenv(LOWRES_STEPS_ENV, "8")
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    calls = []
    pipeline = _stage_pipeline(calls)
    pipeline._warming = True
    _layout_, noise, _audio, result = _run_lowres(pipeline, _scheduler(12.0), _scheduler(3.0))
    assert result[0] is noise and not calls


def test_a_stage_with_no_forward_left_returns_its_rows_untouched():
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)  # no model: a forward would raise
    done = _scheduler().window(8, 8)
    rows = pipeline._denoise(None, None, None, "video", "audio", done, done, num_latent_frames=FRAMES)
    assert rows == ("video", "audio")


@pytest.mark.parametrize("anchors", [("first",), ("last",), ("first", "last")])
def test_a_frame_job_runs_the_stage_on_its_lowres_condition_rows(monkeypatch, anchors):
    monkeypatch.setenv(LOWRES_STEPS_ENV, "2")
    calls = []
    scheduler, audio_scheduler = _scheduler(12.0), _scheduler(3.0)
    condition, lowres_condition = _condition_rows(anchors)
    layout, video, _audio, result = _run_lowres(
        _stage_pipeline(calls),
        scheduler,
        audio_scheduler,
        layout=_layout(anchors=anchors),
        condition=condition.clone(),
        keyframe_anchors=anchors,
        lowres_condition_rows=lowres_condition,
    )
    num_cond, noise = condition.shape[0], video[condition.shape[0] :]

    # The low-size stage: the same anchors on the low-size grid, the low-size condition rows ahead of the noise.
    lowres_layout, _prompt, lowres_video, _first, _audio_first, _pdd, kwargs = calls[0]
    assert len(calls) == 1 and kwargs["first_stage"] is True and kwargs["keyframe_anchors"] == anchors
    assert lowres_layout.digest() == _layout(HEIGHT // 2, WIDTH // 2, anchors).digest()
    assert lowres_layout.num_condition_video_rows == lowres_condition.shape[0] == num_cond // 4
    assert torch.equal(lowres_video, torch.cat([lowres_condition, lowres_noise_rows(noise, *SHAPE)]))

    # The hand-off: the full-size condition rows as they came, and only the target rows from the low-size estimate.
    sigma = float(scheduler.sigmas[2])
    assert result[0].shape == video.shape and torch.equal(result[0][:num_cond], condition)
    assert torch.allclose(result[0][num_cond:], (1.0 - sigma) * 2.0 + sigma * noise)
    assert result[2].num_inference_steps == scheduler.num_inference_steps - 2


def _voice_layout(anchors, height=HEIGHT, width=WIDTH):
    """A reference job's layout at this size: a voice of two latents, then a picture at each of `anchors`."""
    voice = MiniMaxH3PreparedReference("audio", has_audio=True, num_audio_latents=2)
    size = dict(latent_height=height, latent_width=width)
    pictures = [MiniMaxH3PreparedReference("image", anchor=anchor, **size) for anchor in anchors]
    tags = torch.ones(7, dtype=torch.long)
    return build_ref2va_packed_sequence(tags, [voice, *pictures], FRAMES, height, width, AUDIO_LATENTS, PATCH)


# `()` is no job a request accepts (it refuses a voice alone): that case only takes `_denoise_lowres` down its path
# with no condition video rows. The other is a voice beside a first and a last picture.
@pytest.mark.parametrize("anchors", [(), ("first", "last")])
def test_a_reference_job_runs_the_stage_on_the_layout_and_blocks_of_its_lowres_job(monkeypatch, anchors):
    monkeypatch.setenv(LOWRES_STEPS_ENV, "2")
    calls = []
    scheduler = _scheduler(12.0)
    condition, lowres_condition = _condition_rows(anchors)
    kinds = ["audio"] + ["anchored-image"] * len(anchors)
    blocks = {"condition_spec": [("audio", 4)] + [("video", 6)] * len(anchors), "reference_kinds": kinds}
    lowres_job = (_voice_layout(anchors, HEIGHT // 2, WIDTH // 2), blocks)
    layout, video, _audio, result = _run_lowres(
        _stage_pipeline(calls),
        scheduler,
        _scheduler(3.0),
        layout=_voice_layout(anchors),
        condition=condition.clone(),
        lowres_condition_rows=lowres_condition if anchors else None,
        lowres_job=lowres_job,
    )
    num_cond, noise = condition.shape[0], video[condition.shape[0] :]

    # The stage runs, for all the voice's condition rows: on the job's own layout, with the job's block list.
    assert layout.num_condition_audio_rows == 4 and not result[-1]
    lowres_layout, _prompt, lowres_video, _first, _audio_first, _pdd, kwargs = calls[0]
    assert len(calls) == 1 and lowres_layout is lowres_job[0] and kwargs["first_stage"] is True
    assert {name: kwargs[name] for name in blocks} == blocks
    assert torch.equal(lowres_video, torch.cat([lowres_condition, lowres_noise_rows(noise, *SHAPE)]))
    # The hand-off: the full-size condition rows as they came, and the target rows from the low-size estimate.
    sigma = float(scheduler.sigmas[2])
    assert result[0].shape == video.shape and torch.equal(result[0][:num_cond], condition)
    assert torch.allclose(result[0][num_cond:], (1.0 - sigma) * 2.0 + sigma * noise)


def _stand_in_reference_encoders(pipeline, encoded, width):
    """A reference request's encoders on a stand-in model. A picture's rows say how far it was shrunk from `width`,
    as moments with no spread, and its size joins `encoded`; each sound latent is the sample at its start, on every
    channel."""

    def encode_clips(pictures):
        encoded.append([(p.shape[4], p.shape[3]) for p in pictures])
        shapes = [(1, CHANNELS, 1, p.shape[3] // 16, p.shape[4] // 16) for p in pictures]
        means = [torch.full(shape, width / p.shape[4]) for shape, p in zip(shapes, pictures)]
        return [torch.cat([mean, torch.full_like(mean, -30.0)], 1) for mean in means]

    pipeline._vae.encode_clips, pipeline._reference_rows = encode_clips, {}
    pipeline.audio_config |= {"latents_mean": [0.0] * 3, "latents_std": [1.0] * 3}
    pipeline._audio_ccl_transient = nullcontext
    pipeline.vae_config.latents_mean, pipeline.vae_config.latents_std = [0.0] * CHANNELS, [1.0] * CHANNELS
    pipeline.vae_ccl_manager = SimpleNamespace(transient_ping_pong_buffers=nullcontext)
    pipeline._prepare_audio_encoder = lambda: lambda waveform: [waveform[..., ::800].expand(-1, 3, -1)]


def _frame_request(
    monkeypatch,
    env,
    last_frame=False,
    seed=5,
    weights=None,
    size=(1344, 768),
    seconds=10,
    log=None,
    in_stage=None,
    forwards=4,
    references=None,
    request=None,
    text=False,
):
    """A 10 s 4-forward 1344x768 request with a start frame (and a last one, or none with `text`) through `__call__`
    on a stand-in model:
    the sizes each encode was given, the layout, rows and keyword arguments of each `_denoise` stage (its audio
    rows among them), and the number of noise draws. `log` takes the pipeline's log lines, and `in_stage` is called
    in each stage with the number of stages before it. A request for the learned upscale runs in a process that
    loaded the upscaler, on the 4x8 mesh, with zeros of the full size standing in for its latent. `references`
    makes it a reference request of those instead of the frames, on a pipeline of that task. `request` is called
    with the pipeline in place of that request."""
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: False)
    for name in (
        LOWRES_STEPS_ENV,
        LOWRES_SCALE_ENV,
        LOWRES_UPSCALE_ENV,
        REFINE_STEPS_ENV,
        REFINE_COLOR_ENV,
        REFINE_SOUND_ENV,
        FAST_SOUND_ENV,
        SAMPLER_ENV,
        FIRST_LATENT_HOLD_ENV,
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    pipeline = _decode_pipeline(False, [])
    pipeline.task = "t2va" if references is None else "ref2va"
    pipeline.trace_denoise = pipeline._warming = False
    pipeline._force_bucket = pipeline._force_pad_to = pipeline._pdd = pipeline._pdd_active = None
    pipeline.video_shift = pipeline.audio_shift = 3.0
    pipeline.transformer_config, pipeline.arena_caps = {"patch_size": PATCH}, pipeline_minimax_h3.MiniMaxH3ArenaCaps()
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16, latent_channels=CHANNELS)
    pipeline.audio_config["latent_channels"] = 3
    pipeline.encode_prompt = lambda prompt, keyframes, references=(): (None, torch.ones(7, dtype=torch.long))
    monkeypatch.setenv(PROMPT_REUSE_ENV, "0")  # the encode is a stand-in: nothing to keep
    monkeypatch.setenv(pipeline_minimax_h3._KEYFRAME_REUSE_ENV, "0")  # every call's keyframe encode is counted
    pipeline._lowres_weights = lambda: weights
    if log is not None:
        pipeline._log = log.append
    if env.get(LOWRES_UPSCALE_ENV) == "learned":
        pipeline._latent_upscaler, pipeline.mesh_device.shape = True, (4, 8)
        pipeline._learned_upscale = lambda latents, size: latents.new_zeros(*latents.shape[:3], *size)
    encoded, stages, draws = [], [], []

    def encode(vae, keyframes):  # each keyframe's rows say how far it was shrunk: 1.0 at the canvas size
        encoded.append([k.size for k in keyframes])
        blocks = [torch.full((k.height * k.width // 32**2, CHANNELS * 4), size[0] / k.width) for k in keyframes]
        return torch.cat(blocks)

    def denoise(transformer, layout, prompt, video, audio, *schedules, **kwargs):
        if in_stage is not None:
            in_stage(len(stages))
        job = {"forwards": schedules[0].num_inference_steps, "audio": audio.clone()}
        stages.append((layout, video.clone(), kwargs | job))
        return video, audio

    pipeline._encode_keyframes, pipeline._denoise = encode, denoise
    _stand_in_reference_encoders(pipeline, encoded, size[0])
    randn = torch.randn
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: draws.append(args) or randn(*args, **kwargs))
    frame = Image.new("RGB", size, (90, 60, 30))
    frames = dict(image=None if text else frame, last_image=frame if last_frame else None)
    job = dict(width=size[0], height=size[1], num_frames=get_num_frames(seconds), num_inference_steps=forwards + 1)
    if request is None:
        pipeline("a prompt", **(frames if references is None else dict(references=references)), **job, seed=seed)
    else:
        request(pipeline)
    return encoded, stages, len(draws)


@pytest.mark.parametrize("env", [{}, {LOWRES_STEPS_ENV: "0"}, {LOWRES_SCALE_ENV: "2/3"}])
@pytest.mark.parametrize("last_frame", [False, True])
def test_a_frame_request_that_does_not_ask_for_the_stage_runs_as_before(monkeypatch, env, last_frame):
    encoded, stages, draws = _frame_request(monkeypatch, env, last_frame)
    frames = 1 + last_frame

    assert encoded == [[(1344, 768)] * frames]  # one encode, at the canvas size
    ((layout, video, kwargs),) = stages  # one denoise, every forward at full resolution
    assert layout.num_condition_video_rows == frames * 24 * 42 and video.shape[0] == (frames + 72) * 24 * 42
    assert not kwargs["after_lowres"] and kwargs["sol_first_step"] == 0
    assert draws == frames + 2  # each frame's conditioning noise, the video's, the audio's


def _prompt_encodes(monkeypatch):
    """Stands in for the request's prompt encode: the flavor and keyframe sizes each one was given."""
    prompts = []

    def encode(pipeline, flavor, prompt, keyframes, *references):
        prompts.append((flavor, [k.size for k in keyframes]))
        return None, torch.ones(7, dtype=torch.long)

    monkeypatch.setattr(pipeline_minimax_h3.MiniMaxH3Pipeline, "_encode_request_prompt", encode)
    monkeypatch.delenv(PROMPT_KEYFRAMES_ENV, raising=False)
    return prompts


@pytest.mark.parametrize("asked", [None, "1", "0"])
@pytest.mark.parametrize("last_frame", [False, True])
def test_a_frame_request_sends_its_prompt_as_text_alone_only_when_asked(monkeypatch, asked, last_frame):
    """`MINIMAX_H3_PROMPT_KEYFRAMES=0` keeps the frames out of the prompt encode, which is then a text request's;
    their VAE encode, the layout's condition rows and the noise draws are the request's either way."""
    prompts = _prompt_encodes(monkeypatch)
    env = {} if asked is None else {PROMPT_KEYFRAMES_ENV: asked}
    encoded, ((layout, _video, _kwargs),), draws = _frame_request(monkeypatch, env, last_frame)
    frames = 1 + last_frame

    assert prompts == [("t2va", []) if asked == "0" else ("fl2va", [(1344, 768)] * frames)]
    assert encoded == [[(1344, 768)] * frames]
    assert layout.num_condition_video_rows == frames * 24 * 42 and draws == frames + 2


def test_a_frame_request_with_an_unknown_prompt_form_is_refused_before_its_encode(monkeypatch, expect_error):
    prompts = _prompt_encodes(monkeypatch)
    with expect_error(ValueError, "MINIMAX_H3_PROMPT_KEYFRAMES is '0' or '1'"):
        _frame_request(monkeypatch, {PROMPT_KEYFRAMES_ENV: "text"})
    assert prompts == []


def _asks(lowres, refine, sampler="lcm"):
    """The request keys of a low-res first pass of `lowres` forwards (2/3 of the size, the learned upscale) and a
    refine pass of `refine` under `sampler` (None: the request names no sampler)."""
    keys = {LOWRES_STEPS_ENV: str(lowres), REFINE_STEPS_ENV: str(refine)}
    keys |= {LOWRES_SCALE_ENV: "2/3", LOWRES_UPSCALE_ENV: "learned"}
    return keys if sampler is None else keys | {SAMPLER_ENV: sampler}


@pytest.mark.parametrize(
    ("job", "text_only"),
    [
        # ErosMax v1t, a start frame, 8 + 3 forwards with LCM: at 1344x768 alone, at every length.
        ({}, True),
        ({"seconds": 5}, True),
        ({"size": (768, 1344)}, False),
        ({"env": {PROMPT_KEYFRAMES_ENV: "1"} | _asks(8, 3)}, False),  # the off switch
        ({"env": _asks(8, 3, "euler")}, False),
        ({"env": _asks(8, 3, None)}, False),  # no sampler named: Euler
        ({"forwards": 6, "env": _asks(6, 3)}, False),
        ({"env": _asks(4, 3)}, False),  # 4 + 4 + 3: the first pass leaves forwards for full size
        ({"env": _asks(8, 2)}, False),
        ({"env": _asks(8, 0)}, False),
        ({"forwards": 4, "env": {}}, False),  # one pass
        # A two-pass job is listed for the first pass it was measured with: 2/3 of the size, the learned upscale.
        ({"env": _asks(8, 3) | {LOWRES_SCALE_ENV: "1/2"}}, False),
        ({"env": _asks(8, 3) | {LOWRES_UPSCALE_ENV: "bicubic"}}, False),
        ({"env": {LOWRES_STEPS_ENV: "8", LOWRES_SCALE_ENV: "2/3", REFINE_STEPS_ENV: "3", SAMPLER_ENV: "lcm"}}, False),
        ({"forwards": 4, "env": _asks(4, 3) | {LOWRES_UPSCALE_ENV: "trilinear"}}, False),
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, "euler") | {LOWRES_SCALE_ENV: "1/2"}}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "env": _asks(8, 3) | {LOWRES_SCALE_ENV: "1/2"}}, False),
        # The start frame held at latent 1 (`MINIMAX_H3_FIRST_LATENT_HOLD=1`) is the same start-frame job.
        ({"env": _asks(8, 3) | {FIRST_LATENT_HOLD_ENV: "1"}}, True),
        ({"env": _asks(8, 3) | {FIRST_LATENT_HOLD_ENV: "1", PROMPT_KEYFRAMES_ENV: "1"}}, False),
        # A start frame, 4 + 3 forwards with LCM: at 10 s 1344x768 alone.
        ({"forwards": 4, "env": _asks(4, 3)}, True),
        ({"forwards": 4, "env": _asks(4, 3, "euler")}, False),
        ({"forwards": 4, "env": _asks(4, 3, None)}, False),
        ({"forwards": 4, "env": _asks(4, 3), "seconds": 5}, False),
        ({"forwards": 4, "env": _asks(4, 3), "seconds": 15}, False),
        ({"forwards": 4, "env": {PROMPT_KEYFRAMES_ENV: "1"} | _asks(4, 3)}, False),
        ({"forwards": 4, "env": _asks(4, 3), "size": (768, 1344)}, False),
        ({"forwards": 4, "env": _asks(4, 2)}, False),
        ({"last_frame": True, "forwards": 4, "env": _asks(4, 3)}, False),
        # A start and a last frame: 3 + 1 forwards with Euler at 10 s 1344x768 alone.
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, "euler")}, True),
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, None)}, True),
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, "lcm")}, False),
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, "euler"), "seconds": 5}, False),
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, "euler"), "seconds": 15}, False),
        ({"last_frame": True, "forwards": 3, "env": {PROMPT_KEYFRAMES_ENV: "1"} | _asks(3, 1, "euler")}, False),
        ({"last_frame": True, "forwards": 3, "env": _asks(3, 1, "euler"), "size": (768, 1344)}, False),
        ({"last_frame": True}, False),
        ({"forwards": 3, "env": _asks(3, 1, "euler")}, False),  # a start frame alone
        # A start and a last frame: one pass of 4 forwards with Euler at 10 s 1344x768 alone.
        ({"last_frame": True, "forwards": 4, "env": {}}, True),
        ({"last_frame": True, "forwards": 4, "env": {SAMPLER_ENV: "euler"}}, True),
        ({"last_frame": True, "forwards": 4, "env": {LOWRES_SCALE_ENV: "1/2", LOWRES_UPSCALE_ENV: "bicubic"}}, True),
        ({"last_frame": True, "forwards": 4, "env": {SAMPLER_ENV: "lcm"}}, False),
        ({"last_frame": True, "forwards": 4, "env": {}, "seconds": 5}, False),
        ({"last_frame": True, "forwards": 4, "env": {}, "seconds": 15}, False),
        ({"last_frame": True, "forwards": 4, "env": {PROMPT_KEYFRAMES_ENV: "1"}}, False),
        ({"last_frame": True, "forwards": 4, "env": {}, "size": (768, 1344)}, False),
        ({"last_frame": True, "forwards": 8, "env": {}}, False),
        # Mystic 0.25 on v1t, the same job.
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025}, True),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "seconds": 5}, True),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "env": {PROMPT_KEYFRAMES_ENV: "1"} | _asks(8, 3)}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "env": _asks(8, 3, "euler")}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "size": (768, 1344)}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "forwards": 4, "env": _asks(4, 3)}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "forwards": 4, "env": _asks(4, 3, "euler")}, True),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "last_frame": True}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "last_frame": True, "forwards": 3, "env": _asks(3, 1, None)}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025, "last_frame": True, "forwards": 4, "env": {}}, False),
        ({"weights": EROS_MAX_BETA7_FIX1}, False),
        ({"weights": None}, False),
    ],
)
def test_only_the_listed_frame_jobs_send_their_prompt_as_text_alone_by_default(monkeypatch, job, text_only):
    """`PROMPT_TEXT_ONLY`, read from an ErosMax v1t start-frame request of 8 + 3 LCM forwards at 10 s 1344x768."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    prompts = _prompt_encodes(monkeypatch)
    job = {"weights": EROS_MAX_V1_TURBO, "forwards": 8, "env": _asks(8, 3)} | job
    _frame_request(monkeypatch, job.pop("env"), **job)

    assert [flavor for flavor, _frames in prompts] == ["t2va" if text_only else "fl2va"]


@pytest.mark.parametrize("last_frame", [False, True])
def test_a_frame_request_gets_no_stage_from_the_default_table(monkeypatch, last_frame):
    """`LOWRES_DEFAULTS` holds text cells: a frame request of a cell's weights, length, size and forwards runs whole."""
    assert (EROS_MAX_BETA7_FIX1, 47, 48, 84, 4) in LOWRES_DEFAULTS
    encoded, stages, _draws = _frame_request(monkeypatch, {}, last_frame, weights=EROS_MAX_BETA7_FIX1, seconds=6)

    assert encoded == [[(1344, 768)] * (1 + last_frame)]
    ((_layout, _video, kwargs),) = stages
    assert not kwargs["after_lowres"] and kwargs["sol_first_step"] == 0


@pytest.mark.parametrize("last_frame", [False, True])
def test_a_frame_request_that_asks_for_the_stage_encodes_its_frames_at_the_low_size_too(monkeypatch, last_frame):
    asked = {LOWRES_STEPS_ENV: "2", LOWRES_SCALE_ENV: "2/3"}
    encoded, (lowres, full), draws = _frame_request(monkeypatch, asked, last_frame)
    _encoded, ((_layout_, plain, _kwargs),), plain_draws = _frame_request(monkeypatch, {}, last_frame)
    frames = 1 + last_frame
    anchors = ("first", "last")[:frames]

    assert encoded == [[(1344, 768)] * frames + [(896, 512)] * frames]  # one encode: the canvas frames, then the small
    assert lowres[2]["first_stage"] is True and full[2]["after_lowres"] is True
    assert lowres[2]["keyframe_anchors"] == full[2]["keyframe_anchors"] == anchors
    assert lowres[0].num_condition_video_rows == frames * 16 * 28
    assert lowres[1].shape[0] == (frames + 72) * 16 * 28
    # No noise beyond the request's own draws: the low-size frames sit under the low frequencies of the
    # conditioning noise the full-size ones got.
    assert draws == plain_draws
    scheduler = MiniMaxH3Scheduler(shift=3.0)
    condition_noise, _video, _audio = draw_request_latents(
        torch.Generator().manual_seed(5),
        condition_latent_shapes=((1, 48, 84),) * frames,
        latent_channels=CHANNELS,
        num_latent_frames=72,
        latent_height=48,
        latent_width=84,
        num_audio_latents=1,
        audio_latent_channels=3,
        patch_size=PATCH,
    )
    lowres_noise = lowres_noise_rows(condition_noise, frames, 48, 84, CHANNELS, PATCH, 32, 56)
    expected = scheduler.scale_noise(torch.full_like(lowres_noise, 1.5), MINIMAX_H3_KEYFRAME_NOISE_AUG, lowres_noise)
    assert torch.equal(lowres[1][: frames * 16 * 28], expected)
    # The full-resolution stage: the condition rows of a request without the stage, bit for bit.
    num_cond = frames * 24 * 42
    assert full[0].num_condition_video_rows == num_cond and torch.equal(full[1][:num_cond], plain[:num_cond])


@pytest.mark.parametrize("last_frame", [False, True])
def test_a_frame_request_runs_the_two_pass_recipe_as_one_request(monkeypatch, last_frame):
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    asked = {LOWRES_STEPS_ENV: "4", LOWRES_SCALE_ENV: "2/3", REFINE_STEPS_ENV: "3"}
    encoded, (lowres, full, refine), _draws = _frame_request(monkeypatch, asked, last_frame)
    frames = 1 + last_frame

    assert encoded == [[(1344, 768)] * frames + [(896, 512)] * frames]  # one encode of the frames at each pass's size
    # The first pass: every forward of the request at the low size, none left at full size.
    assert lowres[2]["first_stage"] is True and lowres[0].num_condition_video_rows == frames * 16 * 28
    assert [stage[2]["forwards"] for stage in (lowres, full, refine)] == [4, 0, 3]
    # The second pass: the full-size layout and frames, on the upscaled latent.
    assert (
        refine[2]["first_stage"] is True
        and refine[0].num_condition_video_rows == frames * 24 * 42
        and refine[2]["after_lowres"] is True
    )
    assert refine[1].shape[0] == (frames + 72) * 24 * 42


VOICE = torch.linspace(0.1, 1.0, 32000)[None]  # a second of mono sound at the audio VAE's rate: 40 latents
VOICE_ROWS = VOICE[0, ::800, None].expand(-1, 3).repeat(2, 1)  # what the stand-in encoder makes of it, per channel


def _voice_request(monkeypatch, env, pictures, **job):
    """`_frame_request` for a 2-forward reference request: a picture for each of `pictures`, which names its anchor
    (None: a free reference picture), each of its own colour, and then a voice."""
    colours = [(90, 60, 30), (30, 60, 90)]
    references = [
        MiniMaxH3Reference(image=Image.new("RGB", (1344, 768), colour), anchor=anchor)
        for colour, anchor in zip(colours, pictures)
    ]
    references.append(MiniMaxH3Reference(audio=VOICE))
    return _frame_request(monkeypatch, env, forwards=2, references=references, **job)


@pytest.mark.parametrize("pictures", [("first",), ("first", "last")])
def test_a_voice_request_with_anchored_pictures_runs_the_recipes_first_pass_at_the_low_size(monkeypatch, pictures):
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    count, asked = len(pictures), _asks(2, 2)
    encoded, stages, _draws = _voice_request(monkeypatch, asked, pictures)
    _encoded, frame_stages, _draws = _frame_request(monkeypatch, asked, count == 2, forwards=2)
    lowres, full, refine = stages

    assert hasattr(MiniMaxH3Pipeline._call_ref2va, "__wrapped__")  # torch.no_grad() is on it, not on a helper above it
    assert encoded == [[(1344, 768)] * count + [(896, 512)] * count]  # one encode: the canvas pictures, then the small
    assert [stage[2]["forwards"] for stage in stages] == [2, 0, 2] and lowres[2]["first_stage"] is True
    assert full[0] is refine[0] and full[1].shape[0] == (count + 72) * 24 * 42  # the request's layout from there on
    # Each pass has the layout and the block list of its own size: the pictures' rows at that size, the voice's as
    # they were encoded.
    for (layout, video, kwargs), size, frame_stage in zip(stages, (16 * 28, 24 * 42, 24 * 42), frame_stages):
        assert (layout.num_condition_audio_rows, layout.num_condition_video_rows) == (80, count * size)
        assert layout.sequence_length == 7 + 80 + kwargs["audio"].shape[0] - 80 + (count + 72) * size
        assert kwargs["condition_spec"] == [("audio", 80)] + [("video", size)] * count
        assert kwargs["reference_kinds"] == ["audio"] + ["anchored-image"] * count
        assert torch.equal(kwargs["audio"][:80], VOICE_ROWS)
        # The pictures' rows and the noise are those of a frame request at this seed, bit for bit: the low-size
        # pictures sit under the low frequencies of the conditioning noise, and nothing more is drawn for them.
        assert torch.equal(video, frame_stage[1])


@pytest.mark.parametrize(
    ("pictures", "env", "said"),
    [
        ((None,), _asks(2, 2), 1),  # a free reference picture has no low-size form
        (("first", "last"), {LOWRES_SCALE_ENV: "2/3"}, 0),  # no stage asked
    ],
)
def test_a_voice_request_with_a_free_picture_or_no_stage_asked_runs_one_pass_as_before(
    monkeypatch, pictures, env, said
):
    lines = []
    encoded, stages, _draws = _voice_request(monkeypatch, env, pictures, log=lines)

    assert encoded == [[(1344, 768)] * len(pictures)]  # one encode, at the canvas size
    ((layout, video, kwargs),) = stages  # one denoise: the request's forwards at full size, and no refine pass
    assert kwargs["forwards"] == 2 and "first_stage" not in kwargs and not kwargs["after_lowres"]
    assert (layout.num_condition_audio_rows, layout.num_condition_video_rows) == (80, len(pictures) * 24 * 42)
    assert video.shape[0] == (len(pictures) + 72) * 24 * 42 and torch.equal(kwargs["audio"][:80], VOICE_ROWS)
    assert sum("its reference rows have no low-res form; one pass at full size" in line for line in lines) == said


@pytest.mark.parametrize(
    ("env", "forwards", "own"),
    [
        (_asks(2, 2), [2, 0, 2], True),
        (_asks(2, 2) | {REFINE_SOUND_ENV: "off"}, [2, 0, 2], False),  # the job's off key: the low-res stage's sound
        ({REFINE_STEPS_ENV: "2"}, [2, 2], False),
    ],
)
def test_a_voice_request_decodes_its_refine_passs_sound_only_after_a_lowres_first_pass(monkeypatch, env, forwards, own):
    """A voice request that asks for the refine pass alone ran all its forwards at full size before it: the sound
    stays that first pass's, as it does for a request with no voice. The audio decode is given the sound's rows."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    passes, refine_pass = [], MiniMaxH3Pipeline._denoise_refine

    def denoise_refine(self, transformer, layout, prompt, video, audio, *args, **job):
        _video, sound = refine_pass(self, transformer, layout, prompt, video, audio, *args, **job)
        passes.append((self, audio, sound))
        return _video, sound

    monkeypatch.setattr(MiniMaxH3Pipeline, "_denoise_refine", denoise_refine)
    _encoded, stages, _draws = _voice_request(monkeypatch, env, ("first",))

    assert [kwargs["forwards"] for _layout, _video, kwargs in stages] == forwards
    ((pipeline, first_pass, refined),) = passes
    assert (refined is first_pass) is not own
    (decoded,) = pipeline.sounds
    assert decoded is refined


def test_a_request_with_a_bad_refine_sound_key_is_refused_before_any_device_work(monkeypatch, expect_error):
    prompts = _prompt_encodes(monkeypatch)  # the prompt encode is a reference request's first device call
    with expect_error(ValueError, "MINIMAX_H3_REFINE_SOUND is 'on' or 'off', got '0'"):
        _voice_request(monkeypatch, {REFINE_SOUND_ENV: "0"}, ("first",))
    assert prompts == []


@pytest.mark.parametrize(
    ("env", "voice"),
    [
        ({}, True),  # a voice and no split keys
        (_asks(2, 2), False),  # the split keys and no voice
        (_asks(2, 2) | {REFINE_SOUND_ENV: "off"}, False),
    ],
)
def test_a_reference_request_with_no_split_keys_or_no_voice_runs_its_one_pass(monkeypatch, env, voice):
    """The split recipe is a path a voice job asks for by its keys. Without them, or without a voice, a reference
    request runs one pass at full size on the rows of the same request under no keys at all, and no refine pass."""
    refined = []
    monkeypatch.setattr(MiniMaxH3Pipeline, "_denoise_refine", lambda *args, **job: refined.append(job))

    def request(env):
        references = [MiniMaxH3Reference(image=Image.new("RGB", (1344, 768), (90, 60, 30)), anchor="first")]
        references += [MiniMaxH3Reference(audio=VOICE)] * voice
        return _frame_request(monkeypatch, env, forwards=2, references=references)

    encoded, ((layout, video, kwargs),), draws = request(env)

    assert encoded == [[(1344, 768)]] and not refined
    assert kwargs["forwards"] == 2 and "first_stage" not in kwargs and not kwargs["after_lowres"]
    if not env:  # the request under no keys is this one: nothing to set it beside
        return
    plain_encoded, ((plain_layout, plain_video, plain_kwargs),), plain_draws = request({})
    assert encoded == plain_encoded and draws == plain_draws
    assert layout.sequence_length == plain_layout.sequence_length
    assert torch.equal(video, plain_video) and torch.equal(kwargs["audio"], plain_kwargs["audio"])


def _picture_request(monkeypatch, env, references, **job):
    """A 2-forward reference request of these (size, anchor) pictures, and of a voice for None."""
    references = [
        MiniMaxH3Reference(audio=VOICE)
        if reference is None
        else MiniMaxH3Reference(image=Image.new("RGB", reference[0], (90, 60, 30)), anchor=reference[1])
        for reference in references
    ]
    return _frame_request(monkeypatch, env, forwards=2, references=references, **job)


_FREE = [((1024, 1024), None), ((768, 1344), None)]


def test_free_pictures_run_the_first_pass_at_their_own_size_only_where_their_key_is_set(monkeypatch):
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    asked = _asks(2, 2)
    one_encoded, ((one_layout, one_video, one_kwargs),), one_draws = _picture_request(monkeypatch, asked, _FREE)
    assert one_kwargs["forwards"] == 2 and "first_stage" not in one_kwargs

    encoded, stages, draws = _picture_request(monkeypatch, asked | {LOWRES_FREE_PICTURES_ENV: "1"}, _FREE)
    assert [kwargs["forwards"] for _layout, _video, kwargs in stages] == [2, 0, 2]
    assert encoded == one_encoded  # no low-size copy of a picture is made
    given = one_layout.num_condition_video_rows
    for (layout, video, kwargs), size in zip(stages, (16 * 28, 24 * 42, 24 * 42)):
        assert layout.num_condition_video_rows == given and video.shape[0] == given + 72 * size
        assert torch.equal(video[:given], one_video[:given])  # each pass sees the pictures as the one pass does
        assert kwargs["condition_spec"] == one_kwargs["condition_spec"]
        assert kwargs["reference_kinds"] == one_kwargs["reference_kinds"]
    # The first pass starts from the low frequencies of the clip's own noise: nothing is drawn for it.
    low = MiniMaxH3Pipeline._lowres_noise_rows(None, one_video[given:], 72, 48, 84, CHANNELS, PATCH, 32, 56)
    assert torch.equal(stages[0][1][given:], low) and draws == one_draws + 2  # the refine pass's picture and sound


@pytest.mark.parametrize("extra", [((1344, 768), "first"), None])
def test_free_pictures_beside_a_start_picture_or_a_voice_keep_one_pass(monkeypatch, extra):
    env = _asks(2, 2) | {LOWRES_FREE_PICTURES_ENV: "1"}
    _encoded, ((_layout, _video, kwargs),), _draws = _picture_request(monkeypatch, env, [*_FREE, extra])
    assert kwargs["forwards"] == 2 and "first_stage" not in kwargs


def _warm_up(monkeypatch, task, env, in_stage=None):
    """The warm-up of a worker of that task started with that environment, its own stages stand-ins and the learned
    upscaler loaded: what `_frame_request` returns for the clip that follows them."""

    def warm(pipeline):
        pipeline.task, pipeline.bucket_denoise, pipeline.dynamic_length = task, True, False
        pipeline.trace_audio = pipeline._audio_encoder_kept = False
        pipeline._warm_denoise_buckets = pipeline._capture_traces = lambda *args: {}
        pipeline._warm_prompt_encoder = lambda: None
        pipeline.lowres_default_requests = list
        pipeline._latent_upscaler, pipeline.mesh_device.shape = True, (4, 8)
        pipeline._learned_upscale = lambda latents, size: latents.new_zeros(*latents.shape[:3], *size)
        pipeline.warmup()

    monkeypatch.setenv("MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "1")
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    return _frame_request(monkeypatch, env, request=warm, in_stage=in_stage)


_SPLIT_JOB = " ".join(f"{key}={value}" for key, value in _asks(2, 2).items())


@pytest.mark.parametrize(
    ("task", "env", "forwards"),
    [
        # A reference worker started with the key: one voice job on the split recipe, 2 small forwards, the upscale
        # and 2 full ones. A job key the worker was started with gives way for that clip alone.
        ("ref2va", {WARMUP_SPLIT_VOICE_ENV: _SPLIT_JOB}, [2, 0, 2]),
        ("ref2va", {WARMUP_SPLIT_VOICE_ENV: _SPLIT_JOB, SAMPLER_ENV: "euler"}, [2, 0, 2]),
        # No key, or a worker that serves no references, whatever its key holds: the warm-up as before.
        ("ref2va", {}, []),
        ("t2va", {WARMUP_SPLIT_VOICE_ENV: _SPLIT_JOB}, []),
        ("t2va", {WARMUP_SPLIT_VOICE_ENV: LOWRES_STEPS_ENV}, []),
    ],
)
def test_the_warm_up_key_ends_the_warm_up_with_one_voice_job_on_the_split_recipe(monkeypatch, task, env, forwards):
    samplers = []
    encoded, stages, _ = _warm_up(monkeypatch, task, env, lambda stage: samplers.append(os.environ[SAMPLER_ENV]))
    assert [stage[2]["forwards"] for stage in stages] == forwards
    assert samplers == ["lcm"] * len(forwards)
    # The job's keys end with the clip: each is as the worker was started.
    assert {key: os.environ.get(key) for key in _asks(2, 2)} == {key: env.get(key) for key in _asks(2, 2)}
    if forwards:
        assert encoded == [[(1344, 768)] * 2 + [(896, 512)] * 2]
        assert stages[0][2]["reference_kinds"] == ["audio", "anchored-image", "anchored-image"]
        assert stages[0][2]["condition_spec"][0] == ("audio", 800)  # a voice as long as the clip


@pytest.mark.parametrize(
    "value",
    [LOWRES_STEPS_ENV, f"{REFINE_STEPS_ENV}=2", f"{LOWRES_STEPS_ENV}=2 =3"],  # no `=`; no low-res steps; no name
)
def test_a_reference_worker_refuses_a_malformed_warm_up_key_by_name(monkeypatch, expect_error, value):
    with expect_error(ValueError, f"{WARMUP_SPLIT_VOICE_ENV} is KEY=VALUE items, .* got '{value}'"):
        _warm_up(monkeypatch, "ref2va", {WARMUP_SPLIT_VOICE_ENV: value})


def test_the_refine_noise_is_drawn_on_the_host_while_the_first_pass_runs(monkeypatch):
    """The refine pass's noise hangs on the seed alone. Its draw does not wait for the passes before it: a host
    thread makes it while they hold the mesh, and the pass gets the rows the draw at the seed plus 1000 gives."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    drawn, threads, made, waited, passed = threading.Event(), [], [], [], []
    draw, refine_pass = MiniMaxH3Pipeline._refine_noise, MiniMaxH3Pipeline._denoise_refine

    def refine_noise(self, *args):
        threads.append(threading.current_thread())
        made.append(draw(self, *args))
        drawn.set()
        return made[0]

    def denoise_refine(self, *args, **job):
        passed.append(args[-1])
        return refine_pass(self, *args, **job)

    monkeypatch.setattr(MiniMaxH3Pipeline, "_refine_noise", refine_noise)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_denoise_refine", denoise_refine)
    asked = {LOWRES_STEPS_ENV: "4", LOWRES_SCALE_ENV: "2/3", REFINE_STEPS_ENV: "3"}
    # The first pass (stage 0) waits for the draw: one made only after it, on this thread, never comes.
    in_stage = lambda before: before or waited.append(drawn.wait(60))
    _encoded, stages, _draws = _frame_request(monkeypatch, asked, seed=5, in_stage=in_stage)

    assert waited == [True] and len(stages) == 3
    assert len(threads) == 1 and threads[0] is not threading.current_thread()
    assert passed == made
    noise = torch.randn((1, CHANNELS, 72, 48, 84), generator=torch.Generator().manual_seed(1005))
    assert torch.equal(made[0][0], patchify_video_latents(noise, PATCH))


@pytest.mark.parametrize("form", ["first", "first+last", "text", "voice+first+last"])
def test_the_request_noise_is_drawn_on_the_host_while_the_prompt_is_encoded(monkeypatch, form):
    """The request's start noise, and the rows a low-res first stage cuts from it, hang on the seed and the shape
    alone. Neither waits for the prompt encode, whatever the request is (text, frames, or a voice with anchored
    pictures, whose shapes the request knows before the encode): a host thread makes both while the encoder holds the
    mesh, and the stage starts from the bytes the same draw and cut give on one thread."""
    cut_done, threads, waited = threading.Event(), [], []
    draw, cut = pipeline_minimax_h3.draw_request_latents, pipeline_minimax_h3.lowres_noise_rows
    encode = MiniMaxH3Pipeline._encode_request_prompt

    def draw_latents(*args, **shape):
        threads.append(threading.current_thread())
        return draw(*args, **shape)

    def cut_rows(rows, num_frames, *shape):
        cut_from = cut(rows, num_frames, *shape)
        if num_frames == 72:  # the video rows: the conditioning noise is cut after the frames' encode
            threads.append(threading.current_thread())
            cut_done.set()
        return cut_from

    def encode_prompt(self, *args):
        # The encode waits for the draw and the cut: ones made only after it, on this thread, never come.
        waited.append(cut_done.wait(60))
        return encode(self, *args)

    monkeypatch.setattr(pipeline_minimax_h3, "draw_request_latents", draw_latents)
    monkeypatch.setattr(pipeline_minimax_h3, "lowres_noise_rows", cut_rows)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_encode_request_prompt", encode_prompt)
    asked = {LOWRES_STEPS_ENV: "2", LOWRES_SCALE_ENV: "2/3"}
    frames, voice_rows = form.count("first") + form.count("last"), 0
    if form.startswith("voice"):
        monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
        _encoded, (lowres, _full, _refine), _draws = _voice_request(monkeypatch, _asks(2, 2), ("first", "last"), seed=5)
        voice_rows = len(VOICE_ROWS)
    else:
        _encoded, (lowres, _full), _draws = _frame_request(
            monkeypatch, asked, "last" in form, seed=5, text=form == "text"
        )

    assert waited == [True]
    # The request's two draws, on the one thread (a refine pass's own draw comes after them, on its thread).
    assert [thread.name for thread in threads[:2]] == ["h3_request_noise_0"] * 2
    assert threading.current_thread() not in threads
    _condition, video, audio = draw(
        torch.Generator().manual_seed(5),
        condition_latent_shapes=((1, 48, 84),) * frames,
        latent_channels=CHANNELS,
        num_latent_frames=72,
        latent_height=48,
        latent_width=84,
        num_audio_latents=pipeline_minimax_h3.audio_latent_num_frames(get_num_frames(10)),
        audio_latent_channels=3,
        patch_size=PATCH,
    )
    assert torch.equal(lowres[1][frames * 16 * 28 :], cut(video, 72, 48, 84, CHANNELS, PATCH, 32, 56))
    # The last draw off the generator: the order is the reference's.
    assert torch.equal(lowres[2]["audio"][voice_rows:], audio)


def _refine_draws(monkeypatch) -> list:
    """The refine-noise draws of the requests that follow: the latent shape each one asked for."""
    draws, draw = [], MiniMaxH3Pipeline._refine_noise

    def refine_noise(self, seed, *shape):
        draws.append(shape)
        return draw(self, seed, *shape)

    monkeypatch.setattr(MiniMaxH3Pipeline, "_refine_noise", refine_noise)
    return draws


RECIPE = {LOWRES_SCALE_ENV: "2/3", LOWRES_UPSCALE_ENV: "learned", REFINE_STEPS_ENV: "3"}  # and its forwards
NOT_ON_GRID = "2/3 of this size is not a smaller one on the patch grid"


# The web's sizes as latent rows and columns: 16:9, 1:1 and 9:16, 21:9, then 4:3 and 3:4 with why the recipe cannot run.
@pytest.mark.parametrize(
    ("height", "width", "reason"),
    [(48, 84, None), (48, 48, None), (84, 48, None), (42, 96, None), (48, 64, NOT_ON_GRID), (64, 48, NOT_ON_GRID)],
)
def test_the_recipe_runs_at_every_length_of_a_web_size_or_says_why_not(monkeypatch, height, width, reason):
    for name, value in (RECIPE | {LOWRES_STEPS_ENV: "8"}).items():
        monkeypatch.setenv(name, value)
    pipeline = _stage_pipeline([])
    pipeline._warming, pipeline.mesh_device = False, SimpleNamespace(shape=(4, 8))
    for seconds in MINIMAX_H3_DURATIONS_S:
        frames = video_latent_num_frames(get_num_frames(seconds))
        assert pipeline._lowres_stage(8, frames, height, width) == (reason or (8, height * 2 // 3, width * 2 // 3))


def test_a_recipe_request_at_a_shape_the_recipe_cannot_run_renders_one_pass(monkeypatch):
    size = (1024, 768)
    lines, refine_draws = [], _refine_draws(monkeypatch)
    asked = RECIPE | {LOWRES_STEPS_ENV: "4"}
    encoded, stages, _draws = _frame_request(monkeypatch, asked, size=size, seconds=5, log=lines)

    assert encoded == [[size]] and not refine_draws  # one encode, at the canvas size, and no noise for a second pass
    ((_layout, _video, kwargs),) = stages  # one denoise: the request's forwards at full size, and no refine pass
    assert kwargs["forwards"] == 4 and not kwargs["after_lowres"] and not kwargs["keep_prompt"]
    (line,) = (line for line in lines if "low-res" in line or "upscale" in line or "refine" in line)
    assert f"37 latent frames at {size[0] // 16}x{size[1] // 16}: {NOT_ON_GRID}" in line


def test_a_listed_request_whose_first_pass_cannot_run_still_sends_its_prompt_as_text_alone(monkeypatch):
    prompts = _prompt_encodes(monkeypatch)
    monkeypatch.setattr(MiniMaxH3Pipeline, "_lowres_stage", lambda *request: NOT_ON_GRID)
    _encoded, stages, _draws = _frame_request(monkeypatch, _asks(8, 3), weights=EROS_MAX_V1_TURBO, forwards=8)

    assert len(stages) == 1 and prompts == [("t2va", [])]  # one pass, as the request's kind sends its prompt


@pytest.mark.parametrize(("weights", "forwards"), [(None, [4, 3]), (EROS_MAX_BETA7_FIX1, [4])])
def test_a_request_for_the_refine_pass_alone_gets_it_unless_a_default_stage_did_not_run(monkeypatch, weights, forwards):
    """With no first stage asked, the request's forwards and then the refine pass. Where `LOWRES_DEFAULTS` gives the
    request a stage, which a frame job does not run, the log line's one pass is what renders."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    lines, refine_draws = [], _refine_draws(monkeypatch)
    job = dict(weights=weights, seconds=6, log=lines)
    _encoded, stages, _draws = _frame_request(monkeypatch, {REFINE_STEPS_ENV: "3"}, **job)

    assert [kwargs["forwards"] for _layout, _video, kwargs in stages] == forwards
    assert sum("one pass at full size" in line for line in lines) == (weights is not None)
    assert len(refine_draws) == len(forwards) - 1  # the pass's noise is drawn only where the pass runs


def test_lowres_stage_pdd_heads(monkeypatch):
    monkeypatch.setenv(LOWRES_STEPS_ENV, "2")
    contract = {"pdd_steps": 32, "pdd_step_indices": list(range(0, 33, 4))}
    indices = comfy_h3.pdd_step_indices(contract, 8)
    weights = {"video": "video weights", "audio": "audio weights"}
    calls = []
    pipeline = _stage_pipeline(calls, pdd=({"video": indices, "audio": indices}, weights))
    _run_lowres(pipeline, _scheduler(12.0), _scheduler(3.0))

    # Low-res stage: the video's second step fuses every interval down to clean; the audio keeps its own two blocks.
    assert calls[0][5] == ({"video": [0, 4, 32], "audio": [0, 4, 8]}, weights)
    # What the full-resolution stage then reads: the remaining blocks of the trained partition, for both.
    assert pipeline._pdd_active == ({"video": indices[2:], "audio": indices[2:]}, weights)


def test_lowres_stage_never_runs_sol():
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    pipeline._sol_schedule = SolSchedule()
    assert all(pipeline._is_sol_dense_step(step, first_stage=True, num_latent_frames=1) for step in range(4))


def _refine_pipeline(calls=None, cls=MiniMaxH3Pipeline):
    pipeline = _stage_pipeline(calls)
    pipeline.__class__ = cls
    pipeline._pdd, pipeline.hyperflow = None, None
    pipeline.video_shift, pipeline.audio_shift = 12.0, 3.0
    pipeline.audio_config = {"latent_channels": 3}
    return pipeline


def test_no_refine_pass_unless_the_switch_names_one_and_the_jobs_own_steps_never_change(monkeypatch):
    pipeline = _refine_pipeline()
    monkeypatch.delenv(REFINE_STEPS_ENV, raising=False)
    assert pipeline._refine_schedulers() is None
    unset = [schedule.sigmas for schedule in pipeline._build_schedulers(9)]
    monkeypatch.setenv(REFINE_STEPS_ENV, "0")
    assert pipeline._refine_schedulers() is None
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    assert all(torch.equal(schedule.sigmas, was) for schedule, was in zip(pipeline._build_schedulers(9), unset))


def test_three_refine_forwards_run_the_cards_second_pass_grid_on_both_modalities(monkeypatch):
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    video, audio = _refine_pipeline()._refine_schedulers()
    assert video.num_inference_steps == audio.num_inference_steps == 3
    assert torch.allclose(video.sigmas, torch.tensor([0.813, 0.618, 0.347, 0.0]), rtol=0, atol=1e-6)
    # ComfyUI's MiniMaxH3SigmaShift on the audio side: the video shift (12) taken out, the audio shift (3) put in.
    base = video.sigmas / (12 - 11 * video.sigmas)
    assert torch.allclose(audio.sigmas, 3 * base / (1 + 2 * base), rtol=0, atol=1e-6)
    assert torch.allclose(audio.sigmas, torch.tensor([0.521, 0.288, 0.117, 0.0]), rtol=0, atol=5e-4)


def test_a_refine_pass_is_refused_for_step_endpoints(monkeypatch, expect_error):
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    two_time = _refine_pipeline(cls=MiniMaxH3TurboPipeline)
    two_time.hyperflow = SimpleNamespace(endpoints=lambda sigmas: 1.0 - sigmas[1:])
    with expect_error(ValueError, "MINIMAX_H3_REFINE_STEPS: no refine pass for a file with step endpoints"):
        two_time._refine_schedulers()
    two_time.hyperflow = None  # a Turbo adapter is single-time
    assert two_time._refine_schedulers() is not None


@pytest.mark.parametrize("steps", [1, 2])
def test_flash_asks_its_last_lowres_forward_for_the_grids_endpoint(monkeypatch, steps):
    monkeypatch.setenv(LOWRES_STEPS_ENV, str(steps))
    calls = []
    flash = _refine_pipeline(calls, cls=MiniMaxH3FlashPipeline)
    flash._warming, flash.flash_layout = False, SimpleNamespace(gate=0.25)
    flash._all_dense = flash._text_job = True  # as `__call__` sets them for a text job of 4 forwards
    scheduler, audio_scheduler = flash._build_schedulers(5)  # the card's 4-forward grid, under shifts 12 and 3
    _run_lowres(flash, scheduler, audio_scheduler)
    first, audio_first = calls[0][3:5]

    # Each low-res forward is asked for its own interval of the grid, as at full resolution, and the last one not
    # for a jump to clean (1.0): the grid's 0.681872 and 0.205019 are sigma 0.962576 and 0.755782 under shift 12.
    video, audio = flash._step_endpoints(first, audio_first)
    assert torch.equal(video, 1.0 - scheduler.sigmas[1 : steps + 1])
    assert video.tolist() == pytest.approx([0.037424, 0.244218][:steps], abs=1e-6)
    assert torch.equal(audio, 1.0 - audio_scheduler.sigmas[1 : steps + 1])


def test_the_refine_pass_of_a_file_with_pdd_heads_steps_through_its_own_nodes(monkeypatch, expect_error):
    monkeypatch.setenv(REFINE_STEPS_ENV, "1")
    calls = []
    pipeline = _refine_pipeline(calls)
    # Old Eros's file: a 32-interval grid whose nodes 26 to 31 sit at video sigma 0.734, 0.689, 0.631, 0.553, 0.444
    # and 0.279.
    contract = {"pdd_steps": 32, "pdd_step_indices": [0, 8, 16, 24, 32]}
    pipeline._pdd = {"contract": contract, "shifts": {"video": 12.0, "audio": 3.0}}
    # One forward at the default 0.3 would start at 0.719: the nearest node is 26.
    video, audio = pipeline._refine_schedulers()
    assert torch.allclose(video.sigmas, torch.tensor([0.734, 0.0]), rtol=0, atol=5e-4)
    monkeypatch.setenv(REFINE_DENOISE_ENV, "0.1")  # 0.347: node 31, and the audio shift's sigma of that node
    video, audio = refine = pipeline._refine_schedulers()
    assert torch.allclose(video.sigmas, torch.tensor([0.2788, 0.0]), rtol=0, atol=5e-5)
    assert torch.allclose(audio.sigmas, torch.tensor([0.0881, 0.0]), rtol=0, atol=5e-5)
    # Its forward runs under the head fused for that node's interval, with the weights of the job's own plan.
    pipeline._pdd_active = ({"video": [32], "audio": [32]}, "weights")  # as a first pass of every forward leaves it
    rows = torch.ones((FRAMES * (HEIGHT // 2) * (WIDTH // 2), CHANNELS * 4))
    audio_rows = torch.zeros((AUDIO_LATENTS * MINIMAX_H3_AUDIO_CHANNELS, 3))
    noise = pipeline._refine_noise(42, FRAMES, HEIGHT, WIDTH, AUDIO_LATENTS)
    pipeline._denoise_refine("transformer", _layout(), "prompt", rows, audio_rows, *refine, 42, FRAMES, noise)
    assert calls[0][3:6] == (video, audio, ({"video": [31, 32], "audio": [31, 32]}, "weights"))
    # Three forwards at 0.3 (0.813, 0.618, 0.347) take nodes 23, 28 and 31; two at 0.1 (0.347, 0.183) both 31.
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    monkeypatch.setenv(REFINE_DENOISE_ENV, "0.3")
    assert pipeline._pdd_refine_nodes() == [23, 28, 31, 32]
    monkeypatch.setenv(REFINE_STEPS_ENV, "2")
    monkeypatch.setenv(REFINE_DENOISE_ENV, "0.1")
    with expect_error(ValueError, "MINIMAX_H3_REFINE_STEPS: two refine forwards start on one node"):
        pipeline._refine_schedulers()


def test_old_eros_at_three_forwards_keeps_the_first_and_last_step_of_its_trained_four():
    pipeline = _refine_pipeline()
    contract = {"pdd_steps": 32, "pdd_step_indices": [0, 8, 16, 24, 32]}
    pipeline._pdd = {"contract": contract, "shifts": {"video": 12.0, "audio": 3.0}}
    pipeline._lowres_weights = lambda: EROS_MAX_BETA7_FIX1
    trained = [schedule.sigmas for schedule in pipeline._build_schedulers(5)]
    assert pipeline._pdd_active[0] == {"video": [0, 8, 16, 24, 32], "audio": [0, 8, 16, 24, 32]}
    # `num_inference_steps` 4 is 3 forwards: nodes 0 8 24 32 rather than the balanced 0 10 21 32, per modality shift.
    video, audio = pipeline._build_schedulers(4)
    assert pipeline._pdd_active[0] == {"video": [0, 8, 24, 32], "audio": [0, 8, 24, 32]}
    assert torch.equal(video.sigmas, trained[0][[0, 1, 3, 4]]) and torch.equal(audio.sigmas, trained[1][[0, 1, 3, 4]])
    # Every other count of this file keeps the file's plan, and so does every other file at 3 forwards.
    pipeline._build_schedulers(3)
    assert pipeline._pdd_active[0]["video"] == [0, 16, 32]
    pipeline._lowres_weights = lambda: EROS_MAX_V1_TURBO
    pipeline._build_schedulers(4)
    assert pipeline._pdd_active[0]["video"] == [0, 10, 21, 32]


def test_a_refine_pass_under_a_forced_step_cache_is_refused_before_any_device_work(monkeypatch, expect_error):
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    monkeypatch.setenv("MINIMAX_H3_STEP_CACHE", "0.08807")
    pipeline = _refine_pipeline()
    pipeline.vae_output_type, pipeline._force_bucket, pipeline._force_pad_to = "pt", None, None
    # This pipeline has no device and no modules: a request that got as far as the prompt would not raise this.
    with expect_error(ValueError, "MINIMAX_H3_REFINE_STEPS: the refine pass runs without the step cache"):
        pipeline("a prompt")
    monkeypatch.setenv("MINIMAX_H3_STEP_CACHE", "0")
    assert pipeline._refine_schedulers() is not None


def test_an_upscale_the_stage_has_no_form_for_is_refused_before_any_device_work(monkeypatch, expect_error):
    monkeypatch.setenv(LOWRES_UPSCALE_ENV, "lanczos")
    pipeline = _refine_pipeline()
    pipeline.vae_output_type, pipeline._force_bucket, pipeline._force_pad_to = "pt", None, None
    with expect_error(ValueError, "MINIMAX_H3_LOWRES_UPSCALE is 'bicubic' or 'trilinear'"):
        pipeline("a prompt")


@pytest.mark.parametrize("anchors", [(), ("first",)])
def test_the_refine_pass_renoises_the_target_rows_and_leaves_the_sound_alone(monkeypatch, anchors):
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")
    calls = []
    pipeline = _refine_pipeline(calls)
    layout = _layout(anchors=anchors)
    first = layout.num_condition_video_rows
    assert bool(first) == bool(anchors)
    video = torch.ones((first + FRAMES * (HEIGHT // 2) * (WIDTH // 2), CHANNELS * 4))
    audio = torch.zeros((AUDIO_LATENTS * MINIMAX_H3_AUDIO_CHANNELS, 3))
    refine = pipeline._refine_schedulers()
    noise = pipeline._refine_noise(42, FRAMES, HEIGHT, WIDTH, AUDIO_LATENTS)
    result, sound = pipeline._denoise_refine("transformer", layout, "prompt", video, audio, *refine, 42, FRAMES, noise)

    _layout_, prompt, start, scheduler, audio_scheduler, _pdd, kwargs = calls[0]
    assert len(calls) == 1 and kwargs["first_stage"] is True and prompt == "prompt"
    assert (scheduler, audio_scheduler) == refine
    # Fresh noise at the seed plus 1000, drawn as a request draws its latents, at the grid's first sigma.
    noise = torch.randn((1, CHANNELS, FRAMES, HEIGHT, WIDTH), generator=torch.Generator().manual_seed(1042))
    sigma = float(scheduler.sigmas[0])
    assert torch.allclose(start[first:], (1.0 - sigma) + sigma * patchify_video_latents(noise, PATCH))
    assert torch.equal(start[:first], torch.ones_like(start[:first]))
    # The noise an LCM step draws: ComfyUI's seed plus one, of the pass's own seed.
    drawn = torch.randn(4, generator=kwargs["sampler_noise"])
    assert torch.equal(drawn, torch.randn(4, generator=torch.Generator().manual_seed(1043)))
    # The stand-in model's video comes back; its audio steps ran on a copy, and the sound is the first pass's.
    assert torch.equal(result, torch.full_like(video, 2.0))
    assert sound is audio and torch.equal(audio, torch.zeros_like(audio))


def _refine_a_soundtrack_request(monkeypatch, reference, **job):
    """The first pass's audio rows of a request with `reference` soundtrack rows ahead of the target rows, the
    sound its refine pass of 2 returns, and the audio rows that pass starts its target rows from."""
    monkeypatch.setenv(REFINE_STEPS_ENV, "2")
    pipeline = _refine_pipeline([])
    layout = dataclasses.replace(_layout(), num_condition_audio_rows=reference)
    video = torch.ones((FRAMES * (HEIGHT // 2) * (WIDTH // 2), CHANNELS * 4))
    audio = torch.cat([torch.full((reference, 3), 5.0), torch.zeros((AUDIO_LATENTS * MINIMAX_H3_AUDIO_CHANNELS, 3))])
    first_pass = audio.clone()
    refine = pipeline._refine_schedulers()
    noise = pipeline._refine_noise(42, FRAMES, HEIGHT, WIDTH, AUDIO_LATENTS)
    _video, sound = pipeline._denoise_refine(
        "transformer", layout, "prompt", video, audio, *refine, 42, FRAMES, noise, **job
    )
    assert torch.equal(audio, first_pass)  # the pass steps a copy
    return audio, sound, float(refine[1].sigmas[0]) * noise[1]


def test_the_refine_pass_of_a_request_with_a_reference_soundtrack_returns_its_own_sound(monkeypatch):
    """The first pass of such a request is a few small forwards; the refine pass's forwards step the sound at full
    size beside the clean reference rows, and that is the sound the request decodes."""
    reference = 4
    audio, sound, start = _refine_a_soundtrack_request(monkeypatch, reference, own_sound=True)

    assert sound is not audio
    # The target rows went back to the audio grid's first sigma under the pass's noise, and the stand-in model's
    # two steps added one each; the reference rows were not re-noised.
    assert torch.allclose(sound[reference:], start + 2.0)
    assert torch.equal(sound[:reference], torch.full((reference, 3), 7.0))


def test_the_refine_pass_of_a_soundtrack_request_with_no_lowres_stage_keeps_the_first_passs_sound(monkeypatch):
    """With no low-res stage the first pass is all the request's forwards at full size: its sound is not thrown
    away for one that the refine pass re-noised and redid in its 2."""
    audio, sound, _start = _refine_a_soundtrack_request(monkeypatch, 4)

    assert sound is audio


def test_the_refine_pass_given_own_sound_returns_it_with_no_reference_soundtrack_too(monkeypatch):
    """`own_sound` is the caller's word: the refine pass's sound is the one decoded, reference rows or not."""
    audio, sound, _start = _refine_a_soundtrack_request(monkeypatch, 0, own_sound=True)

    assert sound is not audio


def _plain_request_keeps_first_passs_sound(monkeypatch, env, weights, forwards):
    """Whether a request of no voice (text only) decodes its low-res first pass's sound, not its refine pass's."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    passes, refine_pass = [], MiniMaxH3Pipeline._denoise_refine

    def denoise_refine(self, transformer, layout, prompt, video, audio, *args, **job):
        _video, sound = refine_pass(self, transformer, layout, prompt, video, audio, *args, **job)
        passes.append((self, audio, sound))
        return _video, sound

    monkeypatch.setattr(MiniMaxH3Pipeline, "_denoise_refine", denoise_refine)
    _frame_request(monkeypatch, env, weights=weights, forwards=forwards, text=True)
    ((pipeline, first_pass, refined),) = passes
    (decoded,) = pipeline.sounds
    assert decoded is refined
    return refined is first_pass


def test_a_recipe_or_weights_the_table_does_not_list_keeps_the_first_passs_sound(monkeypatch):
    """`REFINE_SOUND_ON` lists the sound after the second pass of the authors' code: weights or a recipe it does not
    list keep the low-res stage's."""
    monkeypatch.setattr(policy, "REFINE_SOUND_ON", {EROS_MAX_V1_TURBO: ((3, 3, 1, "euler"),)})
    assert _plain_request_keeps_first_passs_sound(monkeypatch, _asks(3, 1, "euler"), EROS_MAX_BETA7_FIX1, 3)
    assert _plain_request_keeps_first_passs_sound(monkeypatch, _asks(2, 1, "euler"), EROS_MAX_V1_TURBO, 2)


@pytest.mark.parametrize(
    ("weights", "recipe"),
    [(weights, listed) for weights, recipes in policy.REFINE_SOUND_ON.items() for listed in recipes],
)
def test_every_recipe_the_table_lists_decodes_its_refine_passs_sound(monkeypatch, weights, recipe):
    lowres, forwards, refine, sampler = recipe
    env = _asks(lowres, refine, sampler)
    assert not _plain_request_keeps_first_passs_sound(monkeypatch, env, weights, forwards)
    assert _plain_request_keeps_first_passs_sound(monkeypatch, env | {REFINE_SOUND_ENV: "off"}, weights, forwards)


@pytest.mark.parametrize(
    ("weights", "recipe"),
    [
        (EROS_MAX_V1_TURBO, (3, 3, 1, "euler")),  # ErosMax fast
        (EROS_MAX_V1_TURBO, (8, 8, 3, "lcm")),  # ErosMax web default
        (EROS_MAX_V1_TURBO, (4, 4, 3, "lcm")),  # the picker's 4
        (EROS_MAX_V1_TURBO_MYSTIC_025, (8, 8, 3, "lcm")),  # Mystic
    ],
)
def test_the_served_two_pass_recipes_decode_their_refine_passs_sound(monkeypatch, weights, recipe):
    """Written out cell by cell, not read from the table: a row that is dropped or edited fails here."""
    lowres, forwards, refine, sampler = recipe
    env = _asks(lowres, refine, sampler)
    assert not _plain_request_keeps_first_passs_sound(monkeypatch, env, weights, forwards)


def _fast_sound_requests(monkeypatch, sounds, env, forwards=3, references=None):
    """One request per value of `MINIMAX_H3_FAST_SOUND` in `sounds` (None: unset), in turn on one LightX2V pipeline,
    each with a start and a last picture or with `references`: its denoise passes (the rows and the noise levels of
    the picture and the sound each was given, and the sound it left), the sound it decoded, and the switch's log
    lines. The stand-in model adds a pass's number of forwards to the target rows."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    runs, log, frame = [], [], Image.new("RGB", (1344, 768), (90, 60, 30))
    job = dict(image=frame, last_image=frame) if references is None else dict(references=references)
    job |= dict(width=1344, height=768, num_frames=get_num_frames(10), num_inference_steps=forwards + 1, seed=5)

    def denoise(transformer, layout, prompt, video, audio, *schedules, **kwargs):
        seen = SimpleNamespace(video=video.clone(), audio=audio.clone(), left=audio.clone())
        seen.picture_levels, seen.sound_levels = (schedule.sigmas.tolist() for schedule in schedules)
        seen.left[layout.num_condition_audio_rows :] += schedules[1].num_inference_steps
        runs[-1].passes.append(seen)
        return video + schedules[0].num_inference_steps, seen.left

    def request(pipeline):
        pipeline.__class__, pipeline._denoise = MiniMaxH3TurboPipeline, denoise
        pipeline.lora_path = Path("lightx2v/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors")
        pipeline.hyperflow, pipeline.video_shift, pipeline.audio_shift = None, 6.0, 3.0
        for sound in sounds:
            monkeypatch.delenv(FAST_SOUND_ENV, raising=False)
            if sound is not None:
                monkeypatch.setenv(FAST_SOUND_ENV, sound)
            runs.append(SimpleNamespace(passes=[]))
            log.clear()
            pipeline("a prompt", **job)
            runs[-1].sound, runs[-1].log = pipeline.sounds[-1], [line for line in log if FAST_SOUND_ENV in line]

    _frame_request(monkeypatch, env, references=references, request=request, log=log)
    return runs


def _pictures(*anchors):
    return [MiniMaxH3Reference(image=Image.new("RGB", (1344, 768), (90, 60, 30)), anchor=anchor) for anchor in anchors]


def _same_passes(run, today, *names):
    """Whether each denoise pass of `run` was given what `today`'s was, by the names of what it was given."""
    pairs = [(getattr(a, name), getattr(b, name)) for a, b in zip(run.passes, today.passes) for name in names]
    same = [torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b for a, b in pairs]
    return len(run.passes) == len(today.passes) and all(same)


def test_fast_sound_changes_the_sound_of_a_lightx2v_fast_request_and_not_its_picture_schedule(monkeypatch):
    fast = _asks(3, 1, "euler")
    # On one live pipeline: the switch is read at each request, and unset again it is as before.
    today, last, grid4, again = _fast_sound_requests(monkeypatch, (None, "last", "grid4", None), fast)
    first_pass, _no_forwards, refine = range(3)
    for run in (today, last, grid4, again):  # 3 small forwards, then 1 at full size, on the same picture
        assert [len(seen.picture_levels) - 1 for seen in run.passes] == [3, 0, 1]
        assert _same_passes(run, today, "video", "picture_levels")
    assert today.passes[first_pass].picture_levels == pytest.approx([1.0, 0.923, 0.75, 0.0], abs=1e-3)
    assert today.passes[refine].picture_levels == pytest.approx([0.719, 0.0], abs=1e-3)
    assert today.passes[refine].sound_levels == pytest.approx([0.561, 0.0], abs=1e-3)

    for run in (today, again):  # unset: the sound of the small forwards, which end on clean
        assert _same_passes(run, today, "audio", "sound_levels") and run.log == []
        assert run.passes[first_pass].sound_levels == pytest.approx([1.0, 0.857, 0.6, 0.0], abs=1e-3)
        assert torch.equal(run.sound, run.passes[first_pass].left) and run.sound is not run.passes[refine].left

    assert _same_passes(last, today, "audio", "sound_levels")
    assert last.sound is last.passes[refine].left and last.log == ["MINIMAX_H3_FAST_SOUND=last"]

    assert torch.equal(grid4.passes[first_pass].audio, today.passes[first_pass].audio)
    assert grid4.passes[first_pass].sound_levels == pytest.approx([1.0, 0.9, 0.75, 0.5])
    assert grid4.passes[refine].sound_levels == pytest.approx([0.5, 0.0])
    assert torch.equal(grid4.passes[refine].audio, grid4.passes[first_pass].left)  # as it was left: no fresh noise
    assert grid4.sound is grid4.passes[refine].left and grid4.log == ["MINIMAX_H3_FAST_SOUND=grid4"]

    # The same sound levels as 4 forwards of one schedule, 3 of them at the low size.
    (split,) = _fast_sound_requests(monkeypatch, (None,), fast | {REFINE_STEPS_ENV: "0"}, forwards=4)
    assert [seen.sound_levels for seen in split.passes] == [grid4.passes[i].sound_levels for i in (first_pass, refine)]


@pytest.mark.parametrize(("sound", "levels"), [("grid4", [1.0, 0.9, 0.75, 0.5]), ("even4", [1.0, 0.75, 0.5, 0.25])])
def test_the_sound_of_a_request_with_a_voice_steps_down_once_and_the_voice_stays_clean(monkeypatch, sound, levels):
    references = [*_pictures("first", "last"), MiniMaxH3Reference(audio=VOICE)]
    today, asked = _fast_sound_requests(monkeypatch, (None, sound), _asks(3, 1, "euler"), references=references)
    assert _same_passes(asked, today, "video", "picture_levels")
    first_pass, refine = asked.passes[0], asked.passes[-1]
    assert first_pass.sound_levels == pytest.approx(levels)
    assert refine.sound_levels == pytest.approx([levels[-1], 0.0])
    assert torch.equal(refine.audio[: len(VOICE_ROWS)], VOICE_ROWS)
    assert torch.equal(refine.audio, first_pass.left)  # as it was left: no fresh noise
    assert asked.sound is refine.left and asked.log == [f"MINIMAX_H3_FAST_SOUND={sound}"]


@pytest.mark.parametrize(
    ("sounds", "env", "forwards", "references", "why"),
    [
        (("last", "grid4"), {}, 4, None, "no low-res first stage with a refine pass"),  # 4 full steps
        (("last", "grid4"), {REFINE_STEPS_ENV: "1"}, 3, None, "no low-res first stage with a refine pass"),
        # Reference pictures with no soundtrack are one pass at full size, whatever the keys: its sound is stepped to
        # clean there and none is thrown away.
        *[
            (("last", "grid4"), _asks(3, 1, "euler"), 3, pictures, "no low-res first stage with a refine pass")
            for pictures in (_pictures("first", "last"), _pictures("first"), _pictures(None, None))
        ],
        (("last",), _asks(3, 1, "lcm"), 3, None, "the LCM sampler"),
        (
            ("last",),
            _asks(3, 1, "euler"),
            3,
            [*_pictures("first", "last"), MiniMaxH3Reference(audio=VOICE)],
            "with a reference soundtrack the refine pass gives the sound already",
        ),
    ],
)
def test_fast_sound_changes_nothing_on_any_other_request_and_says_so(
    monkeypatch, sounds, env, forwards, references, why
):
    today, *asked = _fast_sound_requests(monkeypatch, (None, *sounds), env, forwards=forwards, references=references)
    assert today.log == []
    for sound, run in zip(sounds, asked):
        assert _same_passes(run, today, "video", "picture_levels", "audio", "sound_levels", "left")
        assert torch.equal(run.sound, today.sound)
        assert run.log == [f"MINIMAX_H3_FAST_SOUND={sound} changes nothing: {why}"]


@pytest.mark.parametrize(
    ("env", "message"),
    [
        (
            {FAST_SOUND_ENV: "on"},
            "MINIMAX_H3_FAST_SOUND is one of last, grid4, even4, or unset for today's sound, got 'on'",
        ),
        (
            {FAST_SOUND_ENV: ""},
            "MINIMAX_H3_FAST_SOUND is one of last, grid4, even4, or unset for today's sound, got ''",
        ),
        ({FAST_SOUND_ENV: "last", REFINE_SOUND_ENV: "off"}, "unset MINIMAX_H3_REFINE_SOUND=off"),
        ({FAST_SOUND_ENV: "grid4", SAMPLER_ENV: "lcm"}, "MINIMAX_H3_FAST_SOUND=grid4 has no form for the LCM sampler"),
        ({FAST_SOUND_ENV: "even4", SAMPLER_ENV: "lcm"}, "MINIMAX_H3_FAST_SOUND=even4 has no form for the LCM sampler"),
    ],
)
def test_a_request_with_a_bad_fast_sound_is_refused_before_any_device_work(monkeypatch, expect_error, env, message):
    prompts = _prompt_encodes(monkeypatch)
    with expect_error(ValueError, message):
        _frame_request(monkeypatch, _asks(3, 1, None) | env, forwards=3)
    assert prompts == []


@pytest.mark.parametrize("file", ["hyperflow", "flash", "pdd", "fasth3"])
def test_fast_sound_grid4_is_refused_for_a_file_whose_steps_are_its_own(monkeypatch, expect_error, file):
    cls = {"flash": MiniMaxH3FlashPipeline, "fasth3": MiniMaxH3FastPipeline}.get(file, MiniMaxH3TurboPipeline)
    pipeline = _refine_pipeline(cls=cls)
    pipeline._warming, pipeline.flash_layout = False, SimpleNamespace(gate=0.0)
    if file == "pdd":
        pipeline._pdd = {}
    if file == "hyperflow":
        pipeline.hyperflow = SimpleNamespace(
            assert_forwards=lambda grid_points: None,
            modality_sigmas=lambda shift: _scheduler(shift, 5).sigmas,
            endpoints=lambda sigmas: 1.0 - sigmas[1:],
        )
    monkeypatch.delenv(SAMPLER_ENV, raising=False)
    monkeypatch.delenv(REFINE_SOUND_ENV, raising=False)
    monkeypatch.setenv(FAST_SOUND_ENV, "last")
    pipeline._check_fast_sound(5)
    monkeypatch.setenv(FAST_SOUND_ENV, "grid4")
    with expect_error(ValueError, "MINIMAX_H3_FAST_SOUND=grid4 has no form for a file with step endpoints, PDD heads"):
        pipeline._check_fast_sound(5)
    pipeline._warming = True  # a load's warm-up runs no refine pass: only a request is refused
    pipeline._check_fast_sound(5)


@pytest.mark.parametrize("anchors", [(), ("first", "last")])
def test_a_refine_pass_that_keeps_the_colour_moves_the_later_frames_by_one_amount_per_channel(monkeypatch, anchors):
    monkeypatch.setenv(REFINE_STEPS_ENV, "1")
    pipeline = _refine_pipeline([])
    layout = _layout(anchors=anchors)
    first, block = layout.num_condition_video_rows, (HEIGHT // 2) * (WIDTH // 2)
    random = torch.Generator().manual_seed(3)
    video = torch.randn((first + FRAMES * block, CHANNELS * 4), generator=random)
    passed = torch.randn(video.shape, generator=random)  # what the pass's forwards make of the rows
    pipeline._denoise = lambda *args, **kwargs: (passed.clone(), None)
    audio = torch.zeros((AUDIO_LATENTS * MINIMAX_H3_AUDIO_CHANNELS, 3))
    noise = pipeline._refine_noise(42, FRAMES, HEIGHT, WIDTH, AUDIO_LATENTS)

    def refine(**job):
        schedules = pipeline._refine_schedulers()
        return pipeline._denoise_refine(
            "transformer", layout, "prompt", video.clone(), audio, *schedules, 42, FRAMES, noise, **job
        )[0]

    def drift(rows):  # the later frames' mean per channel against the first frame's
        color = rows[first:].reshape(FRAMES, block, CHANNELS, 4).mean((1, 3))
        return (color[1:] - color[:1]).mean(0)

    assert torch.equal(refine(), passed)
    kept = refine(keep_color=True)
    # The keyframe rows and the first latent frame are the pass's own.
    assert torch.equal(kept[: first + block], passed[: first + block])
    # Every later row moved by the same amount per channel: what puts the drift back where it was before the pass.
    moved = (kept - passed)[first + block :].reshape(-1, CHANNELS, 4)
    assert torch.allclose(moved, moved[0, :, :1].expand_as(moved), atol=1e-6)
    assert torch.allclose(moved[0, :, 0], drift(video) - drift(passed), atol=1e-6)
    assert torch.allclose(drift(kept), drift(video), atol=1e-6) and moved.abs().min() > 1e-3


KEEPS_COLOR = "refine pass: the later frames' colour put back by one amount per channel"


@pytest.mark.parametrize(
    ("job", "kept"),
    [
        # ErosMax v1t, a start and a last frame, 3 + 1 forwards with Euler at 10 s 1344x768: the one job listed.
        ({}, True),
        ({"env": _asks(3, 1, "euler") | {REFINE_COLOR_ENV: "off"}}, False),  # the off switch
        ({"env": _asks(3, 1, "lcm")}, False),
        ({"seconds": 5}, False),
        ({"size": (768, 1344)}, False),
        ({"last_frame": False}, False),  # a start frame alone
        ({"env": _asks(3, 1, "euler") | {LOWRES_SCALE_ENV: "1/2"}}, False),
        ({"env": _asks(3, 3, "euler")}, False),
        ({"forwards": 4, "env": _asks(4, 1, "euler")}, False),
        ({"weights": EROS_MAX_V1_TURBO_MYSTIC_025}, False),
        # The start-frame job of 8 + 3 LCM forwards is not listed; the switch names any refine pass.
        ({"last_frame": False, "forwards": 8, "env": _asks(8, 3)}, False),
        ({"last_frame": False, "forwards": 8, "env": _asks(8, 3) | {REFINE_COLOR_ENV: "const"}}, True),
    ],
)
def test_only_the_listed_job_keeps_its_colour_through_the_refine_pass_by_default(monkeypatch, job, kept):
    """`REFINE_COLOR_CONST`, read from an ErosMax v1t request with a start and a last frame, of 3 + 1 Euler forwards
    at 10 s 1344x768."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the prompt is a stand-in
    _prompt_encodes(monkeypatch)
    log = []
    job = {"weights": EROS_MAX_V1_TURBO, "last_frame": True, "forwards": 3, "env": _asks(3, 1, "euler")} | job
    _frame_request(monkeypatch, job.pop("env"), log=log, **job)

    assert (KEEPS_COLOR in log) == kept


def test_a_refine_colour_the_switch_has_no_name_for_is_refused_before_the_prompt_encode(monkeypatch, expect_error):
    prompts = _prompt_encodes(monkeypatch)
    with expect_error(ValueError, f"{REFINE_COLOR_ENV} is 'const' or 'off', got 'line'"):
        _frame_request(monkeypatch, _asks(3, 1, "euler") | {REFINE_COLOR_ENV: "line"}, True, forwards=3)
    assert prompts == []


def _fullres_stage(weights, frames, forwards):
    """What `_denoise_and_decode` passes `_denoise` for the full-resolution stage of a 1344x768 request."""
    stages = []
    pipeline = _decode_pipeline(False, [])
    pipeline.transformer_config = {"patch_size": PATCH}
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16, latent_channels=CHANNELS)
    pipeline._pdd_active = None
    pipeline._lowres_weights = lambda: weights

    def denoise(transformer, layout, prompt, video, audio, *schedules, **kwargs):
        stages.append(kwargs)
        return video, audio

    pipeline._denoise = denoise
    pipeline._denoise_and_decode(
        layout=_layout(48, 84, frames=frames),
        prompt_embeds=None,
        video_rows=torch.zeros(frames * 24 * 42, CHANNELS * 4),
        audio_rows=torch.zeros(AUDIO_LATENTS * MINIMAX_H3_AUDIO_CHANNELS, 3),
        scheduler=_scheduler(12.0, forwards + 1),
        audio_scheduler=_scheduler(3.0, forwards + 1),
        num_inference_steps=forwards,
        num_latent_frames=frames,
        latent_height=48,
        latent_width=84,
        num_audio_latents=AUDIO_LATENTS,
        on_event=null_callback,
    )
    return stages[-1]


def _fullres_sol_first_step(weights, frames, forwards):
    """The Sol-Attn schedule step `_denoise_and_decode` starts the full-resolution stage of a 1344x768 request at."""
    return _fullres_stage(weights, frames, forwards)["sol_first_step"]


def _runs_sparse(step, env):
    """Whether step `step` of a 10 s text clip runs sparse under the Sol-Attn schedule `env` gives 10Eros-Max."""
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    pipeline.task, pipeline._warming, pipeline._sol_schedule = "t2va", False, sol_schedule(env, "10eros-max")
    dense = pipeline._is_sol_dense_step(step, num_latent_frames=72)
    return pipeline._sol_schedule is not None and not dense


def test_the_full_resolution_stage_counts_the_lowres_forwards_only_under_the_switch(monkeypatch):
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    monkeypatch.delenv("H3_SOL_COUNT_LOWRES", raising=False)
    cell = (EROS_MAX_BETA7_FIX1, 47, 4)  # 6 s: 2 low-res forwards, then 2 at full resolution
    # no cell counts by default
    assert _fullres_sol_first_step(*cell) == 0
    assert _fullres_sol_first_step(EROS_MAX_V1_TURBO, 72, 4) == 0  # 10 s: no low-res stage

    # the switch wins: 1 counts for every low-res clip, 0 is off for every request
    monkeypatch.setenv("H3_SOL_COUNT_LOWRES", "1")
    assert _fullres_sol_first_step(*cell) == 2
    assert _fullres_sol_first_step(EROS_MAX_V1_TURBO, 72, 8) == 0  # no low-res stage: nothing to count
    monkeypatch.setenv("H3_SOL_COUNT_LOWRES", "0")
    assert _fullres_sol_first_step(*cell) == 0

    # a low-res stage set by hand is counted under the switch, and only under it
    monkeypatch.delenv("H3_SOL_COUNT_LOWRES")
    monkeypatch.setenv(LOWRES_STEPS_ENV, "3")
    assert _fullres_sol_first_step(EROS_MAX_V1_TURBO, 72, 4) == 0
    monkeypatch.setenv("H3_SOL_COUNT_LOWRES", "1")
    assert _fullres_sol_first_step(EROS_MAX_V1_TURBO, 72, 4) == 3
    # which the file's default schedule runs sparse: its first 3 steps are the dense ones
    assert [_runs_sparse(step, {}) for step in range(4)] == [False, False, False, True]


def test_the_full_resolution_stage_is_told_whether_a_lowres_stage_ran_before_it(monkeypatch):
    monkeypatch.setenv(LOWRES_STEPS_ENV, "0")
    assert _fullres_stage(EROS_MAX_V1_TURBO, 72, 4)["after_lowres"] is False
    # 8 steps, 4 of them at full resolution: not a 4-step job of `policy.SOL_DEFAULT_ON_T2VA`
    monkeypatch.setenv(LOWRES_STEPS_ENV, "4")
    assert _fullres_stage(EROS_MAX_V1_TURBO, 72, 8)["after_lowres"] is True


@pytest.mark.parametrize(
    ("sol_env", "sparse"),
    [
        ({"H3_SOL_ATTN": "1"}, True),
        ({"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "3"}, True),
        ({"H3_SOL_DENSE_STEPS": "2"}, True),  # the low-res forwards run dense whatever the count
        ({"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "4"}, False),  # the worker asks for a 4th dense step
        ({"H3_SOL_DENSE_STEPS": "4"}, False),
        ({"H3_SOL_ATTN": "0"}, False),  # Sol-Attn off: every forward runs dense
        ({"H3_SOL_ATTN": "0", "H3_SOL_DENSE_STEPS": "2"}, False),
    ],
)
def test_a_workers_sol_switches_still_say_whether_the_counted_forward_runs_sparse(monkeypatch, sol_env, sparse):
    for name in ("H3_SOL_ATTN", "H3_SOL_DENSE_STEPS"):
        monkeypatch.delenv(name, raising=False)
    for name, value in (*sol_env.items(), (LOWRES_STEPS_ENV, "3"), ("H3_SOL_COUNT_LOWRES", "1")):
        monkeypatch.setenv(name, value)
    # the 10 s clip counts its 3 low-res forwards whatever the Sol-Attn switches say
    first = _fullres_sol_first_step(EROS_MAX_V1_TURBO, 72, 4)
    assert first == 3
    assert _runs_sparse(first, sol_env) is sparse


LIGHTX2V_V13 = "97b775707bb5732e01dba0cf3833d3fe2947c953859d4d05ea3bd74894c43d2b"
HYPERFLOW_V1 = "9297f4505bfdef59c3014d11274411809c19b0abfe26161cab2b425a696df447"


def _lowres_stages(weights, frames, forwards, height=48, width=84):
    """The low-res stages a request runs, each as (forwards, video rows); 48x84 is the latent of 1344x768."""
    calls = []
    pipeline = _stage_pipeline(calls)
    pipeline._lowres_weights = lambda: weights
    _run_lowres(pipeline, _scheduler(12.0, forwards + 1), _scheduler(3.0, forwards + 1), None, width, frames, height)
    return [(call[3].num_inference_steps, call[2].shape[0]) for call in calls]


@pytest.mark.parametrize(
    "weights, frames, forwards, lowres",
    [  # 47 latent frames: 6 s
        (EROS_MAX_BETA7_FIX1, 47, 4, 2),
    ],
)
def test_cells_that_passed_run_their_setting_by_default(monkeypatch, weights, frames, forwards, lowres):
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    # the first forwards at 896x512: a 32x56 latent, 16x28 rows a frame
    assert _lowres_stages(weights, frames, forwards) == [(lowres, frames * 16 * 28)]

    # the switch wins for every listed cell: 0 turns the stage off, any other count runs as it did before there was a
    # default (at 1/2)
    monkeypatch.setenv(LOWRES_STEPS_ENV, "0")
    assert _lowres_stages(weights, frames, forwards) == []
    monkeypatch.setenv(LOWRES_STEPS_ENV, "3")
    assert _lowres_stages(weights, frames, forwards) == [(3, frames * 12 * 21)]


@pytest.mark.parametrize(
    "weights, frames, forwards, size",
    [
        (None, 47, 4, (48, 84)),  # standard H3
        (LIGHTX2V_V13, 47, 4, (48, 84)),  # failed the look
        (EROS_MAX_BETA7_FIX1, 72, 8, (48, 84)),  # 10 s at 8 forwards failed the look
        (EROS_MAX_BETA7_FIX1, 72, 4, (48, 84)),  # 10 s at 4 forwards: nobody judged it on this file
        (EROS_MAX_V1_TURBO, 72, 4, (48, 84)),  # 3 low-res showed new artifacts, 2 more flicker than dense
        (EROS_MAX_V1_TURBO, 72, 8, (48, 84)),  # a forward count nobody judged on this file
        (EROS_MAX_V1_TURBO, 47, 4, (48, 84)),  # a length nobody judged on this file
        (EROS_MAX_BETA7_FIX1, 47, 8, (48, 84)),  # a forward count nobody judged
        (EROS_MAX_BETA7_FIX1, 47, 4, (36, 64)),  # a resolution nobody judged
    ],
)
def test_other_requests_stay_at_full_resolution_by_default(monkeypatch, weights, frames, forwards, size):
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    assert _lowres_stages(weights, frames, forwards, *size) == []


@pytest.mark.parametrize("frames", [47, 72])  # 6 s, 10 s; a text job and a start-frame job are the same request here
def test_hyperflow_runs_every_forward_at_full_resolution_unless_the_request_asks(monkeypatch, frames):
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    monkeypatch.delenv(LOWRES_SCALE_ENV, raising=False)
    assert _lowres_stages(HYPERFLOW_V1, frames, 8) == []  # its card describes no low-res pass
    # the request settings still give the stage: 2 forwards at 896x512, a 32x56 latent, 16x28 rows a frame
    monkeypatch.setenv(LOWRES_STEPS_ENV, "2")
    monkeypatch.setenv(LOWRES_SCALE_ENV, "2/3")
    assert _lowres_stages(HYPERFLOW_V1, frames, 8) == [(2, frames * 16 * 28)]


@pytest.mark.parametrize("weights", [EROS_MAX_BETA7_FIX1, EROS_MAX_V1_TURBO, HYPERFLOW_V1, None])
def test_lowres_default_requests_cover_every_default_cell_of_the_loaded_weights(monkeypatch, weights):
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    pipeline._lowres_weights = lambda: weights
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16)
    pipeline.task = "t2va"
    # each warm-up request, read the way a served request is: frames to latent frames, pixels to latent size
    cells = {
        (
            weights,
            video_latent_num_frames(request["num_frames"]),
            request["height"] // 16,
            request["width"] // 16,
            request["num_inference_steps"] - 1,
        )
        for request in pipeline.lowres_default_requests()
    }
    assert cells == {cell for cell in LOWRES_DEFAULTS if cell[0] == weights}

    # a ref2va request carries condition rows, which the low-res stage leaves at full resolution
    pipeline.task = "ref2va"
    assert pipeline.lowres_default_requests() == []
    pipeline.task = "t2va"

    # with the switch set no request reads the table, so warm-up has no cell of it to run
    monkeypatch.setenv(LOWRES_STEPS_ENV, "0")
    assert pipeline.lowres_default_requests() == []


def test_a_transformer_file_is_named_by_its_header_not_its_file_name(tmp_path):
    header = b'{"__metadata__":{"merge":"beta7 fix1"}}'
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    assert pipeline._lowres_weights() is None  # the plain weights

    pipeline.transformer_file = tmp_path / "10Eros_Max.safetensors"
    pipeline.transformer_file.write_bytes(len(header).to_bytes(8, "little") + header + bytes(64))
    assert pipeline._lowres_weights() == hashlib.sha256(header).hexdigest()
    pipeline.transformer_file = pipeline.transformer_file.rename(tmp_path / "q7a.safetensors")
    assert pipeline._lowres_weights() == hashlib.sha256(header).hexdigest()


@pytest.mark.parametrize(
    "strength, transformer_file, weights",
    [(1.0, None, "adapter"), (0.8, None, None), (1.0, Path("10Eros_Max.safetensors"), None)],
)
def test_an_adapter_names_the_weights_only_as_its_clips_were_judged(strength, transformer_file, weights):
    pipeline = MiniMaxH3TurboPipeline.__new__(MiniMaxH3TurboPipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    pipeline.lora_strength, pipeline.transformer_file, pipeline._lora_digest = strength, transformer_file, "adapter"
    assert pipeline._lowres_weights() == weights


@pytest.mark.parametrize("key, worst", [("1", 1e-3), ("0", None)])
def test_time_embedding_weight_bits(monkeypatch, key, worst):
    """On CPU, with a matmul that keeps 11 bits of the weight as the chip's does: the split weights give the
    embedding, whose terms nearly cancel, and the whole ones do not."""

    def matmul(x, w, **_):
        mantissa, exponent = torch.frexp(w.float())
        return x @ torch.ldexp(torch.trunc(mantissa * 2**11) / 2**11, exponent)

    class Layer:
        def __init__(self, w, out, **_):
            weight = torch.randn(w, out, generator=torch.Generator().manual_seed(w))
            weight[0] -= weight.sum(0) * 0.998  # ones in: a small rest of large terms
            self.weight, self.bias = SimpleNamespace(data=weight), SimpleNamespace(data=torch.zeros(1, out))
            self.compute_config = None

        def __call__(self, x):
            return matmul(x, self.weight.data)

    fake = SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        typecast=lambda t, d: t.to(d),
        subtract=torch.sub,
        add=torch.add,
        matmul=matmul,
        silu=torch.ones_like,
    )
    monkeypatch.setenv("MINIMAX_H3_EXACT_TIME_EMBED", key)
    monkeypatch.setattr(transformer_minimax_h3, "Linear", Layer)
    monkeypatch.setattr(transformer_minimax_h3, "ttnn", fake)
    embedder = transformer_minimax_h3.MiniMaxH3TimestepEmbedding(
        in_channels=256, hidden_dim=512, out_dim=64, mesh_device=None
    )
    want = embedder.linear_2.weight.data.double().sum(0)
    off = float((embedder.forward(torch.ones(1, 256)).double() - want).norm() / want.norm())
    assert off < worst if worst else off > 0.05, off
