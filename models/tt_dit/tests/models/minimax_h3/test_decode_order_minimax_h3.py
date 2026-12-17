# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks around the denoise of a request. The decode order after it: a coresident pipeline
decodes the audio first and hands it to `on_audio` before the video VAE starts; elsewhere the video goes
first. The step-cache default a request hands to it. And the chroma trim of a listed job's decoded clip. And when
a stage waits for each of its steps on the device."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

import ttnn

from ....pipelines.events import null_callback
from ....pipelines.minimax_h3 import chroma_ramp, pipeline_minimax_h3
from ....pipelines.minimax_h3.pipeline_minimax_h3 import _PROMPT_REUSE_ENV as PROMPT_REUSE_ENV
from ....pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from ....pipelines.minimax_h3.policy import (
    CHROMA_PICTURE_REF_ENV,
    CHROMA_RAMP_TRIM_ENV,
    EROS_MAX_V1_TURBO,
    EROS_MAX_V1_TURBO_MYSTIC,
    LCM_DEVICE_STEP_ENV,
    LOWRES_UPSCALE_ENV,
    REFINE_STEPS_ENV,
    get_num_frames,
    video_latent_num_frames,
)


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
        decoder=SimpleNamespace(
            set_matmul_fidelity=lambda fidelity: pipeline.fidelities.append((fidelity, "video" in calls))
        ),
    )
    pipeline.fidelities = []  # each decoder `set_matmul_fidelity` call: the fidelity, and whether the video had decoded
    pipeline._log = lambda message: None
    pipeline._prepare_transformer = lambda: "transformer"
    pipeline.trace_denoise = False  # no denoise trace to release ahead of a listed job's first decode
    pipeline.denoises = []  # the keyword arguments of each `_denoise` call
    pipeline.sounds = []  # the rows each audio decode was given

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
        pipeline.sounds.append(rows)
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
    pipeline.encode_prompt = lambda prompt, keyframes, references=(): (None, torch.ones(7, dtype=torch.long))
    monkeypatch.setenv(PROMPT_REUSE_ENV, "0")  # the encode is a stand-in: nothing to keep

    pipeline("a prompt", num_frames=get_num_frames(10))

    assert [kwargs.get("step_cache_default", "") for kwargs in pipeline.denoises] == handed


def test_a_job_sets_the_decode_tile_overlap_before_its_video_decode(monkeypatch):
    """Each job sets the VAE's tile overlap ahead of its own video decode (`_set_decode_tile_overlap`): the VAE's
    own for a job no table lists. It sets the decoder's math fidelity there too: for a text job HiFi4 on the
    attention only, on every matmul under `hifi4`, and each op's own under `off`."""
    key, attention = pipeline_minimax_h3.VAE_DECODER_FIDELITY_ENV, pipeline_minimax_h3.ATTENTION_HIFI4
    monkeypatch.delenv(key, raising=False)
    hifi4 = ttnn.MathFidelity.HiFi4
    for value, fidelity in ((None, attention), ("", attention), ("attn", attention), ("hifi4", hifi4), ("off", None)):
        if value is not None:
            monkeypatch.setenv(key, value)
        calls = []
        pipeline = _pipeline(True, calls)
        _run(pipeline, None)
        assert "video" in calls and pipeline.overlaps == [(None, False)]
        assert pipeline.fidelities == [(fidelity, False)], value


def test_a_traced_pipeline_never_steps_lcm_on_the_device(monkeypatch):
    """`MINIMAX_H3_LCM_DEVICE_STEP=1` reaches an untraced pipeline's `_denoise`, never a traced one's: its cold
    request runs untraced, and stepped on the device it would give one seed two clips."""
    monkeypatch.setenv(LCM_DEVICE_STEP_ENV, "1")
    for traced in (False, True):
        pipeline = _pipeline(True, [])
        pipeline.trace_denoise = traced
        _run(pipeline, None)
        assert [kwargs["lcm_on_device"] for kwargs in pipeline.denoises] == [not traced]


def _lowres(pipeline, left=lambda scheduler: SimpleNamespace(num_inference_steps=2), stage=(2, 32, 56)):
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


def _refine(pipeline, stage=None):
    # the whole schedule runs, after a low-res `stage` if any, and a refine pass after it
    _lowres(pipeline, left=lambda scheduler: scheduler, stage=stage)
    pipeline._refine_schedulers = lambda: ("video schedule", "audio schedule")
    pipeline._refine_noise = lambda *shape: None
    pipeline._denoise_refine = lambda transformer, layout, embeds, video, audio, *rest, **kwargs: (video, audio)


def test_a_listed_job_asked_as_grid_points_decodes_at_32(monkeypatch):
    """`VAE_TILE_OVERLAP_32` counts forwards, a request counts grid points, one more: the listed 4-forward ErosMax
    first+last-frame job, asked as `num_inference_steps=5`, decodes at 32 px, and the same job of 5 forwards at the
    VAE's own. So does the listed job once a low-res stage or a refine pass runs beside its forwards. Each of these
    first+last-frame jobs decodes with HiFi4 on the decoder's attention, as every job does."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the refine case frees its stand-in prompt
    monkeypatch.delenv(pipeline_minimax_h3.VAE_DECODER_FIDELITY_ENV, raising=False)

    for forwards, passes, overlap in ((4, None, 32), (5, None, None), (4, _lowres, None), (4, _refine, None)):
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
        assert pipeline.fidelities == [(pipeline_minimax_h3.ATTENTION_HIFI4, False)], (forwards, passes)


def _ramp_clip(rise: float, num_frames: int = 20, height: int = 768, width: int = 1344) -> np.ndarray:
    """A planar yuv420 clip whose chroma about 128 grows over frames 1-8 to `rise` times frame 0's and stays there."""
    return _profile_clip([1 + (rise - 1) * min(at, 8) / 8 for at in range(num_frames)], height, width)


def _profile_clip(scales: list[float], height: int = 768, width: int = 1344) -> np.ndarray:
    """A planar yuv420 clip whose chroma about 128 is `scales[at]` times frame 0's in frame `at`."""
    rng = np.random.default_rng(0)
    clip = rng.integers(0, 256, (len(scales), height * 3 // 2, width), dtype=np.uint8)
    chroma = rng.integers(-60, 61, (height // 2, width)).astype(np.float32)
    for at, scale in enumerate(scales):
        clip[at, height:] = np.rint(128 + scale / scales[0] * chroma)
    return clip


def _chroma_magnitudes(clip: np.ndarray, height: int = 768) -> np.ndarray:
    u, v = np.split(clip[:, height:].astype(np.float32) - 128, 2, axis=1)
    return np.hypot(u, v).mean(axis=(1, 2))


def _picture_of(frame: np.ndarray, scale: float, height: int = 768) -> Image.Image:
    """An RGB picture at mid grey whose chroma (BT.601 limited range) is `scale` times one planar yuv420 frame's."""
    u, v = (scale * (plane.reshape(height // 2, -1).astype(np.float32) - 128) for plane in np.split(frame[height:], 2))
    rgb = np.rint(128 + np.stack([1.596 * v, -0.392 * u - 0.813 * v, 2.017 * u], axis=-1)).astype(np.uint8)
    return Image.fromarray(rgb.repeat(2, axis=0).repeat(2, axis=1))


def test_a_listed_two_pass_start_picture_clip_is_held_at_the_colour_of_its_first_frame(monkeypatch):
    """ErosMax's two-pass start-picture clip at 10 s 1344x768 gains colour over its first frames. Its decode scales
    the chroma of frames 1 on back to frame 0's, in the frames the request's `on_video_frames` gets and in the clip
    it returns alike, and leaves frame 0 and the luma. `MINIMAX_H3_CHROMA_RAMP_TRIM=0`, a clip whose colour does not
    rise or rises too far for a ramp, and every other job decode as before, through the request's own callback.

    Decoded frame 0 has more colour than the start picture too. With the picture every frame, frame 0 as well,
    takes the picture's chroma magnitude over frame 0's on top, when that is 0.90 to under 0.990: the clip is held
    at the picture's colour, and no frame of 1-8 is taken below it. A picture gain of 0.990 to 1.010 leaves the
    clip as decoded. `MINIMAX_H3_CHROMA_PICTURE_REF=0` and a picture gain under 0.90 leave the clip held at its own
    frame 0, and no other job reads the picture or that key."""
    monkeypatch.setattr(ttnn, "deallocate", lambda tensor: None)  # the refine pass frees its stand-in prompt
    monkeypatch.setenv(LOWRES_UPSCALE_ENV, "learned")
    monkeypatch.setenv(REFINE_STEPS_ENV, "3")

    def render(clip, weights=EROS_MAX_V1_TURBO, anchors=("first",), stage=(8, 32, 56), streamed=True, picture=None):
        """The clip a two-pass job returns, the frames it handed out, whether the decode got the request's own
        `on_frames`, and the trim's log lines."""
        logs, handed, given = [], [], []
        pipeline = _pipeline(True, [])
        pipeline._log = logs.append
        pipeline._lowres_weights = lambda: weights
        pipeline.transformer_config, pipeline._warming = {"patch_size": (1, 2, 2)}, False  # for the low-res gate
        _refine(pipeline, stage)

        def decode_video(vae, rows, *args, on_frames=None):
            # as the VAE: read-only views of the clip it returns, the first of 17 frames
            given.append(on_frames)
            out = clip.copy()
            for start, stop in ((0, 17), (17, len(out))):
                frames = out[start:stop]
                frames.flags.writeable = False
                if on_frames is not None:
                    on_frames(frames)
            return out

        pipeline._decode_video = decode_video
        on_video_frames = (lambda frames: handed.append(frames.copy())) if streamed else None
        output = _run(
            pipeline,
            None,
            layout=SimpleNamespace(num_condition_video_rows=2, num_condition_audio_rows=0),
            scheduler=SimpleNamespace(num_inference_steps=8),
            num_inference_steps=9,
            num_latent_frames=video_latent_num_frames(get_num_frames(10)),
            latent_height=48,
            latent_width=84,
            keyframe_anchors=anchors,
            on_video_frames=on_video_frames,
            start_picture=picture,
        )
        logs = [line for line in logs if line.startswith("chroma ramp trim")]
        return output.video, handed and np.concatenate(handed), given == [on_video_frames], logs

    rising = _ramp_clip(1.05)
    for streamed in (True, False):
        video, handed, own, logs = render(rising, streamed=streamed)
        assert not own and not logs
        assert not streamed or np.array_equal(handed, video)
        assert np.array_equal(video[0], rising[0]) and np.array_equal(video[:, :768], rising[:, :768])
        held = _chroma_magnitudes(video) / _chroma_magnitudes(rising)[0]
        assert np.abs(held - 1).max() < 0.005, held

    for clip in (_ramp_clip(1.0), _ramp_clip(1.10)):
        video, handed, own, logs = render(clip)
        assert np.array_equal(video, clip) and np.array_equal(handed, clip) and len(logs) == 1
    video, handed, own, logs = render(rising[:8])  # no frame 8 in the first frames out
    assert np.array_equal(video, rising[:8]) and len(logs) == 1

    held_at_frame_0 = render(rising)[0]
    picture = _picture_of(rising[0], 0.95)
    picture_gain = chroma_ramp._picture_magnitude(np.asarray(picture)) / chroma_ramp._magnitude(rising[0], 768)
    assert abs(picture_gain - 0.95) < 0.005, picture_gain
    video, handed, own, logs = render(rising, picture=picture)
    assert not own and not logs and np.array_equal(handed, video) and np.array_equal(video[:, :768], rising[:, :768])
    held = _chroma_magnitudes(video) / _chroma_magnitudes(rising)[0]
    assert np.abs(held - picture_gain).max() < 0.005, held
    flat = _ramp_clip(1.0)  # no ramp gain: the picture gain alone, on every frame
    video, handed, own, logs = render(flat, picture=picture)
    assert np.array_equal(handed, video) and np.array_equal(video[:, :768], flat[:, :768]) and len(logs) == 1
    held = _chroma_magnitudes(video) / _chroma_magnitudes(flat)
    assert np.abs(held - picture_gain).max() < 0.005, held
    # not the picture's content: held at its own frame 0
    video, handed, own, logs = render(rising, picture=_picture_of(rising[0], 0.85))
    assert np.array_equal(video, held_at_frame_0) and np.array_equal(handed, video) and len(logs) == 1

    def picture_gain_of(clip, picture):
        return chroma_ramp._picture_magnitude(np.asarray(picture)) / chroma_ramp._magnitude(clip[0], 768)

    # Frame 0 within 1% of the picture: a rise after it is the scene's, and the clip stays as decoded.
    for scale, rise in ((1.0, 1.05), (1 / 0.995, 1.03)):
        clip = _ramp_clip(rise)
        matched = _picture_of(clip[0], scale)
        assert 0.990 <= picture_gain_of(clip, matched) <= 1.010, picture_gain_of(clip, matched)
        video, handed, own, logs = render(clip, picture=matched)
        assert np.array_equal(video, clip) and np.array_equal(handed, clip) and len(logs) == 1, logs
        assert "within" in logs[0], logs

    # Frame 0 at 1.05 of the picture with a rise: every frame is trimmed to the picture.
    clip = _ramp_clip(1.04)
    above = _picture_of(clip[0], 1 / 1.05)
    video, handed, own, logs = render(clip, picture=above)
    assert not logs and np.array_equal(handed, video) and np.array_equal(video[:, :768], clip[:, :768])
    held = _chroma_magnitudes(video) / _chroma_magnitudes(clip)[0] / picture_gain_of(clip, above)
    assert np.abs(held - 1).max() < 0.005, held

    # A rise that falls back by frame 8 (to 1.05 at frame 4, 1.005 at frame 8): the running peak's gain would take
    # frame 8 on to 0.96 of the picture; the floor keeps frames 1-8 and those after at the picture or above.
    hump = _profile_clip([1, 1.02, 1.035, 1.045, 1.05, 1.04, 1.025, 1.012, 1.005] + [1.005] * 11)
    above = _picture_of(hump[0], 1 / 1.03)
    video, handed, own, logs = render(hump, picture=above)
    assert not logs and np.array_equal(handed, video)
    held = _chroma_magnitudes(video) / _chroma_magnitudes(hump)[0] / picture_gain_of(hump, above)
    assert held.min() > 0.995 and abs(held[0] - 1) < 0.005, held
    assert np.all(_chroma_magnitudes(video) <= _chroma_magnitudes(hump) + 0.01)  # never more colour than decoded
    monkeypatch.setenv(CHROMA_PICTURE_REF_ENV, "0")
    video, handed, own, logs = render(rising, picture=picture)
    assert not own and not logs and np.array_equal(video, held_at_frame_0) and np.array_equal(handed, video)
    monkeypatch.delenv(CHROMA_PICTURE_REF_ENV)

    def unreached(*args, **kwargs):
        raise AssertionError("a job outside the cell read the picture gain")

    monkeypatch.setattr(pipeline_minimax_h3, "chroma_picture_ref", unreached)
    monkeypatch.setattr(pipeline_minimax_h3, "ChromaRampTrim", unreached)
    for job in (
        dict(weights=EROS_MAX_V1_TURBO_MYSTIC),
        dict(weights=None),  # an adapter pipeline, the reference weights
        dict(anchors=()),
        dict(anchors=("first", "last")),
        dict(stage=(4, 32, 56)),
        dict(stage=None),  # one pass and a refine pass
    ):
        video, handed, own, logs = render(rising, picture=picture, **job)
        assert own and not logs and np.array_equal(video, rising) and np.array_equal(handed, rising), job
    monkeypatch.setenv(CHROMA_RAMP_TRIM_ENV, "0")
    video, handed, own, logs = render(rising, picture=picture)
    assert own and not logs and np.array_equal(video, rising) and np.array_equal(handed, rising)


def test_a_trimmed_frame_has_the_mean_chroma_of_all_its_pixels_at_every_second_pixel():
    """The trim's dither rounds each of the four every-second-pixel subsets of a chroma plane to the mean of the
    whole plane, within 0.05 code values, where the four hold the same values as decoded: the server's export
    colour hold reads the chroma at stride 2 and shifts every pixel by what it reads."""
    rng = np.random.default_rng(0)
    plane = rng.integers(-60, 61, (192, 336)).repeat(2, axis=0).repeat(2, axis=1).reshape(192, 1344)
    clip = np.full((9, 1152, 1344), 128, dtype=np.uint8)
    for at in range(9):
        clip[at, 768:] = np.rint(128 + (1 + at / 160) * np.tile(plane, (2, 1)))
    decoded = clip[8, 768:].copy()
    chroma_ramp.ChromaRampTrim(768, None, lambda line: None)(clip)
    assert (clip[8, 768:] != decoded).any()
    for trimmed in np.split(clip[8, 768:].astype(np.float32), 2):
        trimmed = trimmed.reshape(384, 672)
        for down, across in ((0, 0), (0, 1), (1, 0), (1, 1)):
            assert abs(trimmed[down::2, across::2].mean() - trimmed.mean()) < 0.05, (down, across)


@pytest.mark.parametrize(
    ("ahead", "calls"),
    [
        # Ahead, step i is waited for by its own event once step i + 1 is queued; the last step by a full sync.
        (True, ["mark 0", "mark 1", "event 0", "done 0", "event 1", "done 1", "sync", "done 2"]),
        (False, ["sync", "done 0", "sync", "done 1", "sync", "done 2"]),
    ],
)
def test_a_stage_waits_for_a_step_only_once_the_next_one_is_queued(monkeypatch, ahead, calls):
    seen, marks = [], iter(range(3))

    def record_event(device, cq_id):
        mark = next(marks)
        seen.append(f"mark {mark}")
        return mark

    monkeypatch.setattr(ttnn, "record_event", record_event)
    monkeypatch.setattr(ttnn, "event_synchronize", lambda mark: seen.append(f"event {mark}"))
    monkeypatch.setattr(ttnn, "synchronize_device", lambda device: seen.append("sync"))
    waits = pipeline_minimax_h3._StepWaits(
        object(), total=3, ahead=ahead, done=lambda index, sigma, began: seen.append(f"done {index}")
    )
    for index in range(3):
        waits.queued(index, 1.0 - 0.25 * index, 0.0)
    assert seen == calls
