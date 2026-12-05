# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks around the denoise of a request. The decode order after it: a coresident pipeline
decodes the audio first and hands it to `on_audio` before the video VAE starts; elsewhere the video goes
first. And the step-cache default a request hands to it."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn

from ....pipelines.events import null_callback
from ....pipelines.minimax_h3.pipeline_minimax_h3 import _PROMPT_REUSE_ENV as PROMPT_REUSE_ENV
from ....pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import EROS_MAX_V1_TURBO, get_num_frames, video_latent_num_frames


def _pipeline(coresident: bool, calls: list):
    pipeline = MiniMaxH3Pipeline.__new__(MiniMaxH3Pipeline)
    pipeline.vsa_config = None  # main's sparse-attention config; None keeps dense attention
    pipeline.coresident = coresident
    pipeline.dynamic_length = False
    pipeline.vae_residency_mode = "keep"
    pipeline.vae_output_type = "yuv420"
    pipeline.audio_config = {"decoder_rates": [8, 100]}
    pipeline.last_program_cache_misses = {}
    pipeline.mesh_device = SimpleNamespace(num_program_cache_entries=lambda: 0)
    pipeline.task, pipeline.transformer_file = "t2va", None
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16)
    pipeline.overlaps = []  # each `set_decode_tile_overlap` call: the overlap, and whether the video had decoded
    pipeline._vae = SimpleNamespace(
        modules=[],
        reserve_decode_output=lambda *shape: None,
        set_decode_tile_overlap=lambda overlap: pipeline.overlaps.append((overlap, "video" in calls)),
    )
    pipeline._log = lambda message: None
    pipeline._prepare_transformer = lambda: "transformer"
    pipeline.trace_denoise = False  # no denoise trace to release ahead of a listed job's first decode
    pipeline.denoises = []  # the keyword arguments of each `_denoise` call

    def denoise(transformer, layout, embeds, video, audio, *args, **kwargs):
        pipeline.denoises.append(kwargs)
        return video, audio

    pipeline._denoise = denoise
    pipeline._prepare_audio_decoder = lambda: "audio decoder"

    def decode_video(vae, rows, *args, on_frames=None):
        calls.append("video")
        return np.zeros((9, 6, 4), dtype=np.uint8)

    def decode_audio(decoder, rows, *args):
        calls.append("audio")
        return torch.zeros(1, 2, 16)

    pipeline._decode_video = decode_video
    pipeline._decode_audio = decode_audio
    return pipeline


def _run(pipeline, on_audio, **job):
    return pipeline._denoise_and_decode(
        **{
            **dict(
                layout=SimpleNamespace(num_condition_video_rows=0, num_condition_audio_rows=0),
                prompt_embeds=None,
                video_rows=torch.zeros(1),
                audio_rows=torch.zeros(1),
                scheduler=SimpleNamespace(num_inference_steps=1),
                audio_scheduler=None,
                num_inference_steps=1,
                num_latent_frames=1,
                latent_height=1,
                latent_width=1,
                num_audio_latents=1,
                on_event=null_callback,
                on_audio=on_audio,
            ),
            **job,
        }
    )


@pytest.mark.parametrize(
    "coresident, order", [(True, ["audio", "on_audio", "video"]), (False, ["video", "audio", "on_audio"])]
)
def test_the_audio_decodes_before_the_video_only_when_coresident(coresident, order):
    calls = []
    handed = []

    def on_audio(audio, rate):
        calls.append("on_audio")
        handed.append((audio, rate))

    out = _run(_pipeline(coresident, calls), on_audio)
    assert calls == order
    ((audio, rate),) = handed
    assert audio is out.audio and rate == out.sampling_rate and out.num_frames == 9


def test_an_on_audio_error_fails_the_request_before_the_video_decode(expect_error):
    calls = []

    def on_audio(audio, rate):
        raise RuntimeError("encoder gone")

    with expect_error(RuntimeError, "encoder gone"):
        _run(_pipeline(True, calls), on_audio)
    assert calls == ["audio"]


@pytest.mark.parametrize(
    "lowres_steps, handed",
    [
        (None, ["0.06276"]),  # the served request: no `LOWRES_DEFAULTS` cell for the base checkpoint
        ("0", ["0.06276"]),
        ("2", ["", ""]),  # the low-res first stage, then the rest of the schedule
    ],
)
def test_a_base_10_s_text_request_hands_its_step_cache_default_only_to_a_whole_schedule(
    monkeypatch, lowres_steps, handed
):
    monkeypatch.setattr(ttnn, "using_distributed_env", lambda: False)
    monkeypatch.delenv(LOWRES_STEPS_ENV, raising=False)
    if lowres_steps is not None:
        monkeypatch.setenv(LOWRES_STEPS_ENV, lowres_steps)
    pipeline = _pipeline(False, [])
    pipeline.task = "t2va"
    pipeline.trace_denoise = pipeline._warming = False
    pipeline._force_bucket = pipeline._force_pad_to = pipeline._pdd = pipeline._pdd_active = None
    pipeline.video_shift = pipeline.audio_shift = 3.0
    pipeline.transformer_config = {"patch_size": (1, 2, 2)}
    pipeline.vae_config = SimpleNamespace(spatial_compression_ratio=16, latent_channels=4)
    pipeline.audio_config["latent_channels"] = 3
    pipeline.encode_prompt = lambda prompt, keyframes: (None, torch.ones(7, dtype=torch.long))
    monkeypatch.setenv(PROMPT_REUSE_ENV, "0")  # the encode is a stand-in: nothing to keep

    pipeline("a prompt", num_frames=get_num_frames(10))

    assert [kwargs.get("step_cache_default", "") for kwargs in pipeline.denoises] == handed


def test_a_job_sets_the_decode_tile_overlap_before_its_video_decode():
    """Each job sets the VAE's tile overlap ahead of its own video decode (`_set_decode_tile_overlap`): the VAE's
    own for a job no table lists."""
    calls = []
    pipeline = _pipeline(True, calls)
    _run(pipeline, None)
    assert "video" in calls and pipeline.overlaps == [(None, False)]


def test_a_listed_job_asked_as_grid_points_decodes_at_32(monkeypatch):
    """`VAE_TILE_OVERLAP_32` counts forwards, a request counts grid points, one more: the listed 4-forward ErosMax
    first+last-frame job, asked as `num_inference_steps=5`, decodes at 32 px, and the same job of 5 forwards at the
    VAE's own. So does the listed job once a low-res stage or a refine pass runs beside its forwards."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the refine case frees its stand-in prompt

    def lowres(pipeline, left=lambda scheduler: SimpleNamespace(num_inference_steps=2), stage=(2, 32, 56)):
        # a low-res stage ran: the schedule that is left is a new one
        pipeline._first_pass = lambda *request: stage
        pipeline._denoise_lowres = (
            lambda transformer, layout, embeds, video, audio, scheduler, audio_scheduler, *rest, stage: (
                video,
                audio,
                left(scheduler),
                audio_scheduler,
            )
        )

    def refine(pipeline):  # no low-res stage, so the whole schedule runs, and a refine pass after it
        lowres(pipeline, left=lambda scheduler: scheduler, stage=None)
        pipeline._refine_schedulers = lambda: ("video schedule", "audio schedule")
        pipeline._refine_noise = lambda *shape: None
        pipeline._denoise_refine = lambda transformer, layout, embeds, video, *rest, **kwargs: video

    for forwards, passes, overlap in ((4, None, 32), (5, None, None), (4, lowres, None), (4, refine, None)):
        pipeline = _pipeline(True, [])
        pipeline._lowres_weights = lambda: EROS_MAX_V1_TURBO
        pipeline.transformer_config, pipeline._warming = {"patch_size": (1, 2, 2)}, False  # for the low-res gate
        if passes is not None:
            passes(pipeline)
        _run(
            pipeline,
            None,
            layout=SimpleNamespace(num_condition_video_rows=2, num_condition_audio_rows=0),
            scheduler=SimpleNamespace(num_inference_steps=forwards),
            num_inference_steps=forwards + 1,
            num_latent_frames=video_latent_num_frames(get_num_frames(10)),
            latent_height=48,
            latent_width=84,
            keyframe_anchors=("first", "last"),
        )
        assert pipeline.overlaps == [(overlap, False)], (forwards, passes)
