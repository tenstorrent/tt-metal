# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for C2S on HyperFlow-Flash (`MINIMAX_H3_FLASH_C2S`): the key, the coarse grid and its sigmas,
the cosine resize, the return to the full grid, what the coarse stage and the full-grid stage of a Flash request
are given, and which requests run it."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from ....models.transformers.minimax_h3 import attention_minimax_h3
from ....models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from ....pipelines.minimax_h3.c2s_minimax_h3 import (
    C2S_COARSE_FORWARDS,
    C2S_ENV,
    C2S_RATIO,
    C2S_SOUND_HOLD_ENV,
    c2s_noise_rows,
    c2s_restore_rows,
    coarse_sigmas,
    coarse_size,
    coarse_window,
    cosine_resize,
    local_block_mask,
    local_device_tensors,
    local_mask_key,
    local_mask_stats,
    local_radius,
)
from ....pipelines.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from ....pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from ....pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_STEPS_ENV, LOWRES_UPSCALE_ENV, MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_STEPS_JOB_ENV, MiniMaxH3FlashPipeline
from ....pipelines.minimax_h3.scheduler import MiniMaxH3Scheduler
from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, vsa_min_padded_len
from .test_lowres_steps_minimax_h3 import (
    CHANNELS,
    FRAMES,
    PATCH,
    _refine_pipeline,
    _run_lowres,
    _scheduler,
    _stage_pipeline,
    _voice_layout,
)

# The video sigmas of a 6-forward Flash request: the card's grid under shift 12.
GRID = [1.0, 0.982655942440033, 0.9146425724029541, 0.6747556924819946, 0.38522374629974365, 0.15905533730983734, 0.0]
RATIO = C2S_RATIO[0] / C2S_RATIO[1]
HEIGHT, WIDTH = 12, 18  # the small full grid of the row and stage tests
LOW = (8, 12)  # and its coarse grid
SHAPE = (FRAMES, HEIGHT, WIDTH, CHANNELS, PATCH, *LOW)


def _noise(shape, seed, dtype=torch.float64):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


def _high_band(latents, full=(HEIGHT, WIDTH), low=LOW):
    """What of `latents` on the `full` grid the `low` grid does not hold."""
    return latents - cosine_resize(cosine_resize(latents, *low), *full)


def _video_scheduler():
    scheduler = MiniMaxH3Scheduler(shift=12.0)
    scheduler.set_timesteps(sigmas=GRID)
    return scheduler


@pytest.mark.parametrize(
    "full, coarse",
    [
        ((48, 84), (32, 56)),
        ((18, 42), (12, 28)),
        ((HEIGHT, WIDTH), LOW),
        ((46, 84), None),  # a side that is no multiple of 3
        ((48, 82), None),
        ((6, 9), None),  # an odd side: a full grid holds whole 2 x 2 patches
        ((9, 12), None),
    ],
)
def test_the_coarse_grid_is_two_thirds_of_a_full_grid_that_has_one(full, coarse):
    assert coarse_size(*full) == coarse


def test_coarse_sigmas_are_the_full_grids_states_as_the_coarse_grid_holds_them():
    sigmas = torch.tensor(GRID, dtype=torch.float64)
    low = coarse_sigmas(sigmas, RATIO)

    assert low.dtype == torch.float64 and coarse_sigmas(sigmas.float(), RATIO).dtype == torch.float64
    assert float(low[0]) == 1.0 and float(low[-1]) == 0.0
    assert low[1:3].tolist() == pytest.approx([0.9742075862147008, 0.8772046079955659], abs=1e-12)
    # The way back: the coarse sigma `t` is the full grid's `1.5 t / (1 + 0.5 t)`.
    assert torch.allclose(RATIO * low / (1.0 + (RATIO - 1.0) * low), sigmas, rtol=0.0, atol=1e-12)


def test_the_resize_keeps_noise_white_and_splits_it_into_two_bands():
    noise = _noise((256, 48, 84), 543)
    coarse = cosine_resize(noise, 32, 56)
    projected = cosine_resize(coarse, 48, 84)
    high = noise - projected

    # Unit-variance noise on the coarse grid, and nothing lost on the way up and down again.
    assert coarse.shape == (256, 32, 56) and abs(float(coarse.var()) - 1.0) < 0.01
    assert torch.allclose(cosine_resize(projected, 32, 56), coarse, rtol=0.0, atol=1e-10)
    # What the coarse grid does not hold is at right angles to what it holds, and has the rest of the variance.
    assert abs(float((projected * high).sum())) < 1e-6
    assert abs(float(high.var()) - (1.0 - 4.0 / 9.0)) < 0.01

    assert torch.equal(cosine_resize(noise, 48, 84), noise)
    assert cosine_resize(noise.float(), 32, 56).dtype == torch.float32


def test_a_picture_sampled_at_pixel_centres_comes_back_in_place_on_the_full_grid():
    """The coarse pictures are resized centre to centre, so the coarse grid's samples sit at the full grid's
    `1.5 j + 0.25`: the resize must bring them back there, both edges included (a Fourier grid, aligned at 0 and
    wrapping the right edge onto the left, moved the right edge of a C2S clip by 2 px)."""

    def picture(height, width):
        y = (torch.arange(height, dtype=torch.float64)[:, None] + 0.5) / height
        x = (torch.arange(width, dtype=torch.float64)[None, :] + 0.5) / width
        return 1.0 + x + torch.cos(math.pi * y) * torch.cos(3.0 * math.pi * x)

    # Smooth but not a cosine of the grid: what the coarse grid misses is its high band only, near zero.
    up = RATIO * cosine_resize(picture(32, 56), 48, 84)
    assert (up - picture(48, 84)).abs().max() < 0.01


def test_the_coarse_noise_rows_are_the_requests_noise_resized():
    noise = _noise((1, CHANNELS, FRAMES, HEIGHT, WIDTH), 5, torch.float32)
    rows = patchify_video_latents(noise, PATCH)
    kept = rows.clone()

    assert torch.equal(c2s_noise_rows(rows, FRAMES, HEIGHT, WIDTH, CHANNELS, PATCH, HEIGHT, WIDTH), rows)
    low = c2s_noise_rows(rows, *SHAPE)
    assert low.dtype == rows.dtype and low.shape == (FRAMES * (LOW[0] // 2) * (LOW[1] // 2), CHANNELS * 4)
    assert torch.equal(low, patchify_video_latents(cosine_resize(noise, *LOW), PATCH))
    assert torch.equal(rows, kept)


def test_the_return_puts_the_coarse_clean_part_under_the_requests_noise_in_every_band():
    sigma = GRID[2]
    low_sigma = float(coarse_sigmas(torch.tensor(sigma), RATIO))
    noise = _noise((1, CHANNELS, FRAMES, HEIGHT, WIDTH), 5)
    clean = _noise((1, CHANNELS, FRAMES, *LOW), 6)
    # What the coarse forwards leave: a coarse-grid state at the coarse sigma, under the request's noise there.
    low = (1.0 - low_sigma) * clean + low_sigma * cosine_resize(noise, *LOW)
    low_rows, noise_rows = patchify_video_latents(low, PATCH), patchify_video_latents(noise, PATCH)
    kept = low_rows.clone(), noise_rows.clone()

    rows = c2s_restore_rows(low_rows, noise_rows, sigma, *SHAPE)
    out = unpatchify_video_tokens(rows, FRAMES, HEIGHT, WIDTH, CHANNELS, PATCH)

    assert torch.equal(low_rows, kept[0]) and torch.equal(noise_rows, kept[1])
    # A full-grid state at `sigma`: the clean part at the full grid's scale, under the request's own noise.
    expected = (1.0 - sigma) * RATIO * cosine_resize(clean, HEIGHT, WIDTH) + sigma * noise
    assert rows.dtype == torch.float64 and torch.allclose(out, expected, rtol=0.0, atol=1e-10)
    # Above the coarse grid's band it is the start noise alone; on the coarse grid, the state the forwards left.
    assert float(_high_band(noise).abs().max()) > 0.1
    assert torch.allclose(_high_band(out), sigma * _high_band(noise), rtol=0.0, atol=1e-10)
    gain = RATIO - (RATIO - 1.0) * sigma
    assert torch.allclose(cosine_resize(out, *LOW), gain * low, rtol=0.0, atol=1e-10)

    assert c2s_restore_rows(low_rows, noise_rows.float(), sigma, *SHAPE).dtype == torch.float32


def test_the_coarse_window_is_the_first_forwards_on_the_coarse_grids_sigmas():
    scheduler = _video_scheduler()
    before = [getattr(scheduler, name).clone() for name in ("sigmas", "grid_sigmas", "timesteps")]
    part = coarse_window(scheduler, 2, RATIO)
    expected = coarse_sigmas(torch.tensor(GRID[:3], dtype=torch.float64), RATIO)

    assert part.num_inference_steps == 2
    assert part.sigmas.tolist() == pytest.approx(expected.tolist(), abs=1e-6)
    assert torch.equal(part.grid_sigmas, part.sigmas)
    assert torch.equal(part.timesteps, 1.0 - part.sigmas[:-1])
    assert part.step_coefficient(0) == pytest.approx(float(expected[0] - expected[1]), abs=1e-6)
    # The last coarse forward steps to the coarse sigma of the full grid's next one: not to clean, not to its own.
    assert float(part.sigmas[-1]) > 0.0 and abs(float(part.sigmas[-1]) - GRID[2]) > 0.03
    # The request's own schedule is as it was, for the forwards that are left.
    now = [getattr(scheduler, name) for name in ("sigmas", "grid_sigmas", "timesteps")]
    assert all(torch.equal(a, b) for a, b in zip(now, before))


def _stage_output(shape):
    """What the stand-in model makes of the coarse stage's video rows."""
    return _noise(shape, 7, torch.float32)


def _flash_stage_pipeline(calls, c2s="coarse"):
    """The neighbouring stage stand-in as a Flash pipeline in C2S mode `c2s`. Its coarse video comes out random and
    not flat, so the return to the full grid has something to carry."""
    pipeline = _stage_pipeline(calls)
    pipeline.__class__ = MiniMaxH3FlashPipeline
    pipeline._c2s, pipeline._warming = c2s, False
    flat = pipeline._denoise

    def denoise(*args, **kwargs):
        video, audio = flat(*args, **kwargs)
        return video.copy_(_stage_output(video.shape)), audio

    pipeline._denoise = denoise
    return pipeline


def _picture_rows(anchors):
    """Stand-ins for the condition rows of a job's pictures: on the full grid, and on the coarse one."""
    generator = torch.Generator().manual_seed(3)
    sizes = (HEIGHT // 2) * (WIDTH // 2), (LOW[0] // 2) * (LOW[1] // 2)
    return [torch.randn((len(anchors) * rows, CHANNELS * 4), generator=generator) for rows in sizes]


# A voice alone is no job a request accepts: that case only takes the stage down its path with no picture rows.
@pytest.mark.parametrize("anchors", [(), ("first", "last")])
def test_a_c2s_job_runs_two_coarse_forwards_then_returns_to_the_full_grid(monkeypatch, anchors):
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    calls = []
    pipeline = _flash_stage_pipeline(calls)
    scheduler, audio_scheduler = _video_scheduler(), _scheduler(3.0, 7)
    assert scheduler.num_inference_steps == audio_scheduler.num_inference_steps == 6
    assert pipeline._lowres_stage(6, FRAMES, HEIGHT, WIDTH) == (C2S_COARSE_FORWARDS, *LOW) == (2, 8, 12)

    condition, lowres_condition = _picture_rows(anchors)
    kinds = ["audio"] + ["anchored-image"] * len(anchors)
    blocks = {"condition_spec": [("audio", 4)] + [("video", 24)] * len(anchors), "reference_kinds": kinds}
    lowres_job = (_voice_layout(anchors, *LOW), blocks)
    _layout_, video, audio, result = _run_lowres(
        pipeline,
        scheduler,
        audio_scheduler,
        layout=_voice_layout(anchors, HEIGHT, WIDTH),
        height=HEIGHT,
        width=WIDTH,
        condition=condition.clone(),
        lowres_condition_rows=lowres_condition if anchors else None,
        lowres_job=lowres_job,
    )
    video_rows, audio_rows, rest, audio_rest, no_lowres = result
    num_cond, noise = condition.shape[0], video[condition.shape[0] :]
    assert len(calls) == 1 and not no_lowres

    # The coarse stage: the job's coarse layout and blocks, its coarse picture rows ahead of the noise resized.
    lowres_layout, _prompt, lowres_video, first, audio_first, _pdd, kwargs = calls[0]
    assert lowres_layout is lowres_job[0] and kwargs["first_stage"] is True
    assert {name: kwargs[name] for name in blocks} == blocks
    assert torch.equal(lowres_video, torch.cat([lowres_condition, c2s_noise_rows(noise, *SHAPE)]))
    # Its video forwards step through the coarse sigmas and do not end on clean; its audio ones are the request's.
    coarse = coarse_sigmas(scheduler.sigmas[:3], RATIO)
    assert first.num_inference_steps == 2 and first.sigmas.tolist() == pytest.approx(coarse.tolist(), abs=1e-6)
    assert float(first.sigmas[-1]) > 0.5
    assert torch.equal(audio_first.sigmas, audio_scheduler.window(0, 2).sigmas)
    assert torch.equal(audio_first.timesteps, audio_scheduler.timesteps[:2])

    # The full-grid stage: the picture rows as they came, then the coarse result returned at the third sigma.
    sigma = float(scheduler.sigmas[2])
    stepped = _stage_output(lowres_video.shape)[lowres_condition.shape[0] :]
    assert video_rows.shape == video.shape and torch.equal(video_rows[:num_cond], condition)
    assert torch.equal(video_rows[num_cond:], c2s_restore_rows(stepped, noise, sigma, *SHAPE))
    restored, start = (
        unpatchify_video_tokens(rows.double(), FRAMES, HEIGHT, WIDTH, CHANNELS, PATCH)
        for rows in (video_rows[num_cond:], noise)
    )
    assert torch.allclose(_high_band(restored), sigma * _high_band(start), rtol=0.0, atol=1e-5)
    assert torch.equal(rest.sigmas, scheduler.sigmas[2:]) and torch.equal(audio_rest.sigmas, audio_scheduler.sigmas[2:])
    assert audio_rows is audio and torch.equal(audio, torch.full_like(audio, 2.0))


@pytest.mark.parametrize("anchors", [(), ("first", "last")])
def test_the_sound_hold_key_starts_the_sound_on_the_full_grid(monkeypatch, anchors):
    """With `C2S_SOUND_HOLD_ENV` the coarse stage is the call it is without the key and the picture comes back the
    same; the sound comes back as it went in, bit for bit, and goes on with an audio grid of the full-size count."""
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    start = _noise((40, 3), 11, torch.float32)
    kinds = ["audio"] + ["anchored-image"] * len(anchors)
    blocks = {"condition_spec": [("audio", 4)] + [("video", 24)] * len(anchors), "reference_kinds": kinds}
    runs = []
    for hold in (False, True):
        calls = []
        pipeline = _flash_stage_pipeline(calls)
        pipeline._c2s_sound_hold, pipeline.audio_shift, pipeline.flash_layout = hold, 3.0, SimpleNamespace(gate=0.25)
        condition, lowres_condition = _picture_rows(anchors)
        _layout_, _video, audio, result = _run_lowres(
            pipeline,
            _video_scheduler(),
            _scheduler(3.0, 7),
            layout=_voice_layout(anchors, HEIGHT, WIDTH),
            height=HEIGHT,
            width=WIDTH,
            condition=condition,
            audio=start.clone(),
            lowres_condition_rows=lowres_condition if anchors else None,
            lowres_job=(_voice_layout(anchors, *LOW), blocks),
        )
        runs.append((calls, audio, result))
    (plain_calls, plain_audio, plain), (calls, stepped, held) = runs

    # The coarse stage: one call on the same rows and the same two grids, and the stand-in stepped the sound in it.
    assert len(calls) == len(plain_calls) == 1
    assert torch.equal(calls[0][2], plain_calls[0][2])
    for ours, theirs in zip(calls[0][3:5], plain_calls[0][3:5]):
        assert torch.equal(ours.sigmas, theirs.sigmas) and torch.equal(ours.timesteps, theirs.timesteps)
    assert torch.equal(stepped, plain_audio) and torch.equal(stepped, start + 2.0)
    # The picture and its grid are the ones of the run without the key.
    assert torch.equal(held[0], plain[0]) and torch.equal(held[2].sigmas, plain[2].sigmas)
    assert held[2].num_inference_steps == 4

    # Without the key the stepped sound goes on, on the tail of the request's audio grid.
    assert plain[1] is plain_audio and float(plain[3].sigmas[0]) < 1.0
    # With it the start rows go on, on Flash's 4-forward grid under the audio shift.
    assert torch.equal(held[1], start)
    assert held[3].num_inference_steps == 4 and float(held[3].sigmas[0]) == 1.0
    assert torch.equal(held[3].sigmas, pipeline.contract(4).modality_sigmas(3.0))
    assert held[3].sigmas.tolist() == pytest.approx([1.0, 0.8654, 0.4362, 0.1020, 0.0], abs=1e-4)


def test_a_c2s_job_on_a_latent_with_no_coarse_grid_runs_one_pass_at_full_size():
    calls = []
    pipeline = _flash_stage_pipeline(calls)
    scheduler, audio_scheduler = _video_scheduler(), _scheduler(3.0, 7)
    stage = pipeline._lowres_stage(6, FRAMES, 8, 12)
    assert isinstance(stage, str) and C2S_ENV in stage

    _layout_, noise, audio, result = _run_lowres(pipeline, scheduler, audio_scheduler)  # on that 8x12 latent
    assert result[0] is noise and result[1] is audio and result[2:] == (scheduler, audio_scheduler, True)
    assert not calls


def test_a_full_job_on_a_latent_with_no_coarse_grid_keeps_every_forward_dense():
    pipeline = _flash_stage_pipeline([], c2s="full")
    assert isinstance(pipeline._lowres_stage(6, FRAMES, 8, 12), str)
    assert not pipeline._tile_layout()
    assert isinstance(pipeline._lowres_stage(6, FRAMES, 48, 84), tuple)
    assert pipeline._tile_layout()
    pipeline._c2s = "coarse"
    assert isinstance(pipeline._lowres_stage(6, FRAMES, 48, 84), tuple)
    assert not pipeline._tile_layout()


def test_the_coarse_forwards_are_asked_for_the_coarse_grids_times_and_endpoints():
    flash = _refine_pipeline([], cls=MiniMaxH3FlashPipeline)
    flash._warming, flash.flash_layout, flash._c2s = False, SimpleNamespace(gate=0.25), "coarse"
    scheduler, audio_scheduler = flash._build_schedulers(7)
    assert scheduler.sigmas.tolist() == pytest.approx(GRID, abs=1e-6), "Flash's 6-forward video grid"

    first, audio_first = flash._lowres_window(scheduler, 2), audio_scheduler.window(0, 2)
    video, audio = flash._step_endpoints(first, audio_first)
    coarse = coarse_sigmas(scheduler.sigmas[:3], RATIO)
    assert (1.0 - first.timesteps).tolist() == pytest.approx(coarse[:2].tolist(), abs=1e-6)
    assert video.tolist() == pytest.approx((1.0 - coarse[1:]).tolist(), abs=1e-6)
    assert torch.equal(audio, 1.0 - audio_scheduler.sigmas[1:3])


def test_with_the_key_off_flash_runs_the_base_stage(monkeypatch):
    for key in (LOWRES_STEPS_ENV, LOWRES_UPSCALE_ENV):
        monkeypatch.delenv(key, raising=False)
    flash, base = _flash_stage_pipeline([], c2s="off"), _stage_pipeline([])
    scheduler = _video_scheduler()
    noise = _noise((FRAMES * (HEIGHT // 2) * (WIDTH // 2), CHANNELS * 4), 2, torch.float32)
    low = _noise((FRAMES * (LOW[0] // 2) * (LOW[1] // 2), CHANNELS * 4), 7, torch.float32)

    assert flash._lowres_keyed() is False and base._lowres_keyed() is False
    assert flash._lowres_stage(6, FRAMES, HEIGHT, WIDTH) is None
    window, base_window = flash._lowres_window(scheduler, 2), base._lowres_window(scheduler, 2)
    for name in ("sigmas", "grid_sigmas", "timesteps"):
        assert torch.equal(getattr(window, name), getattr(base_window, name))
    assert float(window.sigmas[-1]) == 0.0, "the base stage's last forward lands on clean"
    assert torch.equal(flash._lowres_noise_rows(noise, *SHAPE), base._lowres_noise_rows(noise, *SHAPE))
    for last in (False, True):
        handoff = flash._lowres_handoff(low, noise, GRID[2], SHAPE, last)
        assert torch.equal(handoff, base._lowres_handoff(low, noise, GRID[2], SHAPE, last))

    # The key alone asks a voice job for the stage: no `MINIMAX_H3_LOWRES_STEPS` beside it.
    flash._c2s = "coarse"
    assert flash._lowres_keyed() is True


@pytest.fixture
def log_lines():
    lines = []
    sink = logger.add(lambda message: lines.append(message.record["message"]), level="INFO")
    yield lines
    logger.remove(sink)


def _gate_pipeline(monkeypatch, warming=False):
    """A Flash pipeline with what `__call__` reads ahead of the base call, which is cut down to the C2S mode the
    request runs."""
    pipeline = MiniMaxH3FlashPipeline.__new__(MiniMaxH3FlashPipeline)
    pipeline._warming = warming
    monkeypatch.delenv(FLASH_STEPS_JOB_ENV, raising=False)
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, **kwargs: self._c2s)
    return pipeline


_PICTURE = Image.new("RGB", (64, 64))
_VOICE = MiniMaxH3Reference(audio=torch.zeros(1, 1600))
_FIRST, _LAST = (MiniMaxH3Reference(image=_PICTURE, anchor=anchor) for anchor in ("first", "last"))
_FIRST_LAST_VOICE = {"references": [_VOICE, _FIRST, _LAST]}


@pytest.mark.parametrize(
    "key, request_, mode",
    [
        pytest.param(None, _FIRST_LAST_VOICE, "off", id="key-unset"),
        pytest.param("off", _FIRST_LAST_VOICE, "off", id="key-off"),
        pytest.param("coarse", _FIRST_LAST_VOICE, "coarse", id="first-last-voice"),
        pytest.param("coarse", {**_FIRST_LAST_VOICE, "num_inference_steps": 7}, "coarse", id="7-grid-points"),
        pytest.param("coarse", {**_FIRST_LAST_VOICE, "num_inference_steps": 5}, "off", id="5-grid-points"),
        pytest.param("coarse", {"references": [_FIRST, _LAST]}, "off", id="no-voice"),
        pytest.param("coarse", {"references": [_VOICE, MiniMaxH3Reference(image=_PICTURE)]}, "off", id="free-picture"),
        pytest.param("coarse", {}, "off", id="text-job"),
    ],
)
def test_c2s_runs_only_for_a_6_forward_job_with_a_voice_and_anchored_pictures(
    monkeypatch, log_lines, key, request_, mode
):
    monkeypatch.delenv(C2S_ENV, raising=False)
    if key is not None:
        monkeypatch.setenv(C2S_ENV, key)
    pipeline = _gate_pipeline(monkeypatch)

    assert pipeline("a prompt", **request_) == mode
    # A job the key is on for and does not cover runs as with the key off, and says so once.
    assert len([line for line in log_lines if C2S_ENV in line]) == (key == "coarse" and mode == "off")
    # The next job is judged on its own.
    monkeypatch.delenv(C2S_ENV, raising=False)
    assert pipeline("a prompt", **request_) == "off"


@pytest.mark.parametrize(
    "mode, hold, held",
    [("coarse", None, False), ("coarse", "0", False), ("coarse", "1", True), ("full", "1", True), (None, "1", False)],
)
def test_the_sound_hold_key_counts_only_for_a_request_that_runs_c2s(monkeypatch, mode, hold, held):
    for name, value in ((C2S_ENV, mode), (C2S_SOUND_HOLD_ENV, hold)):
        monkeypatch.delenv(name, raising=False) if value is None else monkeypatch.setenv(name, value)
    pipeline = _gate_pipeline(monkeypatch)
    monkeypatch.setattr(MiniMaxH3Pipeline, "__call__", lambda self, prompt, **kwargs: self._c2s_sound_hold)
    assert pipeline("a prompt", **_FIRST_LAST_VOICE) is held
    # A request C2S does not run for goes without it, and so does a warm-up.
    assert pipeline("a prompt", references=[_FIRST, _LAST]) is False
    pipeline._warming = True
    assert pipeline("a prompt", **_FIRST_LAST_VOICE) is False


def test_a_bad_sound_hold_value_is_refused_before_the_base_call(monkeypatch, expect_error):
    monkeypatch.setenv(C2S_ENV, "coarse")
    monkeypatch.setenv(C2S_SOUND_HOLD_ENV, "yes")
    pipeline = _gate_pipeline(monkeypatch)
    with expect_error(ValueError, C2S_SOUND_HOLD_ENV):
        pipeline("a prompt", **_FIRST_LAST_VOICE)


def test_a_warm_up_never_runs_c2s(monkeypatch):
    monkeypatch.setenv(C2S_ENV, "coarse")
    assert _gate_pipeline(monkeypatch, warming=True)("a prompt", **_FIRST_LAST_VOICE) == "off"


def test_a_job_under_an_unknown_c2s_mode_is_refused_before_the_base_call(monkeypatch, expect_error):
    monkeypatch.setenv("MINIMAX_H3_FLASH_C2S", "fine")
    pipeline = _gate_pipeline(monkeypatch)
    with expect_error(ValueError, C2S_ENV):
        pipeline("a prompt", **_FIRST_LAST_VOICE)


# Mode full: the late local window (CPU only).
_SMALL_SEGMENTS, _SMALL_GRID, _SMALL_SP = (70,), (8, 8, 12), 2
_SMALL_RADIUS = (0, 1)


@pytest.fixture(scope="module")
def small_geometry():
    # Two blocks per shard above the shortest rung, so the layout has pad blocks.
    padded = vsa_min_padded_len(_SMALL_SEGMENTS, _SMALL_GRID, _SMALL_SP) + 2 * 64 * _SMALL_SP
    return build_vsa_geometry(_SMALL_SEGMENTS, _SMALL_GRID, sp_factor=_SMALL_SP, padded_len=padded)


def _brute_force_mask(geometry, radius):
    """The window rule from the packed token grid, one block pair at a time."""
    t, h, w = geometry.video_grid
    video_start = geometry.seq_len - t * h * w
    kinds = []
    for start, count, exempt in zip(
        geometry.block_starts.tolist(), geometry.valid_counts.tolist(), geometry.is_exempt.tolist()
    ):
        if count == 0:
            kinds.append("pad")
            continue
        rows = geometry.gather_index[start : start + count].tolist()
        assert min(rows) >= 0
        if exempt:
            assert max(rows) < video_start
            kinds.append("prefix")
            continue
        tokens = [r - video_start for r in rows]
        assert 0 <= min(tokens) and max(tokens) < t * h * w
        tiles = {((tok // w % h) // 4, (tok % w) // 4) for tok in tokens}
        assert len(tiles) == 1
        kinds.append(tiles.pop())
    expected = np.zeros((len(kinds), len(kinds)), dtype=bool)
    for q, kq in enumerate(kinds):
        for k, kk in enumerate(kinds):
            if "pad" in (kq, kk):
                continue
            if "prefix" in (kq, kk):
                expected[q, k] = True
            else:
                expected[q, k] = abs(kq[0] - kk[0]) <= radius[0] and abs(kq[1] - kk[1]) <= radius[1]
    return kinds, expected


def test_c2s_local_mask_on_a_small_geometry(small_geometry):
    geometry = small_geometry
    mask = local_block_mask(geometry, _SMALL_RADIUS)
    kinds, expected = _brute_force_mask(geometry, _SMALL_RADIUS)
    n = len(kinds)
    assert mask.dtype == torch.bool and tuple(mask.shape) == (n, n)
    pad = np.array([kind == "pad" for kind in kinds])
    prefix = np.array([kind == "prefix" for kind in kinds])
    assert pad.any() and prefix.any() and not (pad | prefix).all()
    got = mask.numpy()
    assert not got[pad].any() and not got[:, pad].any()
    assert got[np.ix_(prefix, ~pad)].all() and got[np.ix_(~pad, prefix)].all()
    video = ~(pad | prefix)
    assert (got[np.ix_(video, video)] == expected[np.ix_(video, video)]).all()
    assert (got == expected).all()
    # A radius of zero columns and one row is a real cut: some video pairs are dropped, some are kept.
    assert 0 < got[np.ix_(video, video)].sum() < video.sum() ** 2


def test_c2s_local_device_tensors_layout(small_geometry):
    geometry, heads = small_geometry, 3
    sp = geometry.sp_factor
    mask = local_block_mask(geometry, _SMALL_RADIUS)
    bps = geometry.blocks_per_shard
    nb_pad = -(-bps // 32) * 32
    dev_mask, dev_counts = local_device_tensors(mask, geometry.valid_counts, sp, heads)
    assert tuple(dev_mask.shape) == (sp, heads, nb_pad, sp * nb_pad)
    assert tuple(dev_counts.shape) == (1, 1, 1, sp * nb_pad)
    assert (dev_mask == dev_mask[:, :1]).all()
    col = lambda g: (g // bps) * nb_pad + g % bps  # noqa: E731
    seen = torch.zeros(sp * nb_pad, dtype=torch.bool)
    for gq in range(mask.shape[0]):
        for gk in range(mask.shape[1]):
            assert int(dev_mask[gq // bps, 0, gq % bps, col(gk)]) == int(mask[gq, gk])
    for g in range(mask.shape[0]):
        assert int(dev_counts[0, 0, 0, col(g)]) == int(geometry.valid_counts[g])
        seen[col(g)] = True
    # Everything off the blocks' columns and rows is zero.
    assert int(dev_mask.sum()) == int(mask.sum()) * heads
    assert int(dev_counts[0, 0, 0, ~seen].sum()) == 0


def test_c2s_local_mask_stats(small_geometry):
    geometry = small_geometry
    mask = local_block_mask(geometry, _SMALL_RADIUS)
    stats = local_mask_stats(geometry, mask)
    assert stats["block_pairs_kept"] == int(mask.sum())
    for key, value in stats.items():
        if key.endswith("_kept"):
            assert value <= stats[key[: -len("_kept")]], key
    assert stats["blocks"] == mask.shape[0]
    assert stats["real_blocks"] + stats["pad_blocks"] == stats["blocks"]
    wider = local_mask_stats(geometry, local_block_mask(geometry, (1, 1)))
    assert wider["block_pairs_kept"] > stats["block_pairs_kept"]


def test_c2s_local_clip_size_plan():
    grid = (72, 24, 42)
    padded = vsa_min_padded_len((5629,), grid, 8)
    geometry = build_vsa_geometry((5629,), grid, sp_factor=8, padded_len=padded)
    radius = local_radius(geometry.video_grid)
    assert radius == (2, 4)
    stats = local_mask_stats(geometry, local_block_mask(geometry, radius))
    assert (stats["video_tile_pairs_kept"], stats["video_tile_pairs"]) == (614304, 1411344)


def test_c2s_full_default_path_is_untouched():
    assert attention_minimax_h3.dispatch_record is None
    assert MiniMaxH3Pipeline._tile_layout(SimpleNamespace()) is False
    assert MiniMaxH3FlashPipeline._c2s == "off" and MiniMaxH3FlashPipeline._c2s_late is False
    stage = SimpleNamespace(_c2s_late=False, _c2s_bound=False)
    assert MiniMaxH3FlashPipeline._tile_warm(stage, object()) and MiniMaxH3Pipeline._tile_warm(stage, object())
    assert MiniMaxH3FlashPipeline._tile_stage(stage, object(), None, False) is None
    assert MiniMaxH3Pipeline._tile_stage(SimpleNamespace(), object(), None, False) is None


def test_a_trace_replay_reports_the_dispatch_of_its_capture(monkeypatch, log_lines):
    """The token refiner runs outside the trace, ahead of every forward: its calls are not the blocks' dispatch."""
    record, carry = [], SimpleNamespace(trace_key=(4096,), stack_args=(), stack_kwargs={})
    blocks = iter([["local sparse"] * 3, []])  # a capture runs the blocks in Python, a replay does not
    monkeypatch.setattr(attention_minimax_h3, "dispatch_record", record)
    monkeypatch.setattr(MiniMaxH3Transformer3DModel, "prologue", lambda self, **_inputs: (None, carry))
    monkeypatch.setattr(MiniMaxH3Transformer3DModel, "block_stack", lambda *_a, **_k: record.extend(next(blocks)))
    monkeypatch.setattr(MiniMaxH3Transformer3DModel, "epilogue", lambda *_args: None)
    model = MiniMaxH3Transformer3DModel.__new__(MiniMaxH3Transformer3DModel)
    vars(model)["_dispatch_by_key"] = {}
    for how in ("trace capture", "trace replay"):
        record.extend(["dense joint"] * 2)
        model.forward(traced=True)
        assert how in log_lines[-1] and "{'local sparse': 3}" in log_lines[-1]
    assert model._dispatch_by_key == {(4096,): {"local sparse": 3}}


def test_c2s_full_keeps_one_buffer_pair_and_one_trace_key_per_rung(monkeypatch, small_geometry):
    from ....pipelines.minimax_h3 import pipeline_minimax_h3_flash as flash_module

    class State:
        value = None

        def update(self, value, traced):
            self.value = value

    monkeypatch.setattr(flash_module, "StateTensor", State)
    monkeypatch.setattr(flash_module, "from_torch", lambda host, **_kwargs: host)
    bound, lines = [], []
    transformer = SimpleNamespace(set_local_routing=lambda routing, key=None: bound.append((key, routing)))
    stage = SimpleNamespace(
        _c2s_late=True,
        _c2s_bound=False,
        _c2s_held=None,
        _c2s_host=None,
        _c2s_warm=frozenset(),
        transformer_config={"num_attention_heads": 6},
        tp_factor=2,
        sp_factor=_SMALL_SP,
        sp_axis=0,
        mesh_device=None,
        _log=lines.append,
    )
    # The same rung with a longer prompt: other valid counts and another mask, the same buffers and trace key.
    longer = build_vsa_geometry(
        (_SMALL_SEGMENTS[0] + 40,), _SMALL_GRID, sp_factor=_SMALL_SP, padded_len=small_geometry.padded_len
    )
    radius = flash_module.local_radius(_SMALL_GRID)
    assert local_mask_key(longer, radius) != local_mask_key(small_geometry, radius)
    for geometry in (small_geometry, small_geometry, longer):
        MiniMaxH3FlashPipeline._tile_stage(stage, transformer, geometry, True)
        expected = local_device_tensors(local_block_mask(geometry, radius), geometry.valid_counts, _SMALL_SP, 3)
        assert torch.equal(bound[-1][1]["block_mask"], expected[0])
        assert torch.equal(bound[-1][1]["block_counts"], expected[1])
    assert len(stage._c2s_held) == 1 and len({key for key, _routing in bound}) == 1
    assert stage._c2s_warm == {small_geometry.padded_len}
    assert sum("C2S local window" in line for line in lines) == 2  # the host mask is built once per geometry
    stage._c2s_late = False
    MiniMaxH3FlashPipeline._tile_stage(stage, transformer, small_geometry, True)
    assert bound[-1] == (None, None) and not stage._c2s_bound
