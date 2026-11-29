# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks that a denoise re-capture leaves the audio decoder's traces and tpad masks alone, and that a
denoise names its job and its steps to the Sol-Attn schedule."""

from types import SimpleNamespace

import pytest
import torch

from ....models.audio_vae.minimax_h3.decoder_minimax_h3_audio import MiniMaxH3AudioDecoder
from ....models.audio_vae.vocoder_ltx import Vocoder
from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm


class _ReachedMetadata(Exception):
    """Raised by the fake `_device_metadata`: `_denoise` got past its trace-release block."""

    def __init__(self):
        super().__init__("reached _device_metadata")


def _audio_decoder():
    vocoder = object.__new__(Vocoder)
    object.__setattr__(vocoder, "_tpad_mask_cache", {(256, 49, "bf16"): ("M", "inv")})
    # Prepared persistent CCL buffers (34e6943a5b7): kept across a denoise re-capture, dropped by `release_trace`.
    object.__setattr__(vocoder, "_prepared_audio_ccl", {(256, 49, "bf16"): "prepared"})
    decoder = object.__new__(MiniMaxH3AudioDecoder)
    object.__setattr__(decoder, "decoder", vocoder)
    return decoder


def _fake_pipeline(*, trace_denoise):
    transformer = SimpleNamespace(released=0)
    transformer.release_traces = lambda: setattr(transformer, "released", transformer.released + 1)
    fake = SimpleNamespace(
        arena_caps=SimpleNamespace(
            prompt=1 << 20,
            video_rows=1 << 20,
            audio_rows=1 << 20,
            condition_video_rows=1 << 20,
            condition_audio_rows=1 << 20,
        ),
        task="fl2va",
        bucket_denoise=False,
        sp_factor=4,
        adaln_slot_roles=None,
        trace_denoise=trace_denoise,
        _buckets={},
        _request_state=SimpleNamespace(warm=False, holds=lambda shape_key: False),
        _audio_decoder=_audio_decoder(),
        _transformer=transformer,
        _log=lambda message: None,
        _padded_length=lambda seq_len: seq_len,
        _step_endpoints=lambda scheduler, audio_scheduler: None,
        _set_sol_attention=lambda *args, **kwargs: None,
        _is_sol_dense_step=lambda *args, **kwargs: False,
    )

    def device_metadata(layout, rung):
        raise _ReachedMetadata

    fake._device_metadata = device_metadata
    fake.release_traces = lambda: pm.MiniMaxH3Pipeline.release_traces(fake)
    fake._release_denoise_traces = lambda: pm.MiniMaxH3Pipeline._release_denoise_traces(fake)
    return fake


def _denoise_until_metadata(fake, monkeypatch, expect_error, *, condition_rows=0, steps=8, **request):
    monkeypatch.setattr(pm, "build_slot_routing", lambda layout, roles: (None, ()))
    layout = SimpleNamespace(
        num_condition_video_rows=condition_rows,
        num_condition_audio_rows=0,
        text_indices=torch.zeros(8),
        sequence_length=1000,
        digest=lambda: b"",
    )
    scheduler = SimpleNamespace(timesteps=torch.zeros(steps))
    with expect_error(_ReachedMetadata, "reached _device_metadata"):
        pm.MiniMaxH3Pipeline._denoise(
            fake,
            fake._transformer,
            layout,
            None,
            torch.zeros(condition_rows + 4, 1),
            torch.zeros(4, 1),
            scheduler,
            scheduler,
            num_latent_frames=1,
            **request,
        )


def test_cold_capture_keeps_the_audio_tpad_masks(monkeypatch, expect_error):
    monkeypatch.delenv(pm._RECAPTURE_KEEPS_AUDIO_ENV, raising=False)
    fake = _fake_pipeline(trace_denoise=True)
    masks = fake._audio_decoder.decoder._tpad_mask_cache
    _denoise_until_metadata(fake, monkeypatch, expect_error)
    assert fake._transformer.released == 1
    # `_capture_audio` traces with no prep run, so a cleared mask would be uploaded inside the capture.
    assert masks == {(256, 49, "bf16"): ("M", "inv")}
    assert fake._audio_decoder.decoder._prepared_audio_ccl == {(256, 49, "bf16"): "prepared"}


def test_gate_off_releases_the_audio_traces_too(monkeypatch, expect_error):
    monkeypatch.setenv(pm._RECAPTURE_KEEPS_AUDIO_ENV, "0")
    fake = _fake_pipeline(trace_denoise=True)
    _denoise_until_metadata(fake, monkeypatch, expect_error)
    assert fake._transformer.released == 1
    assert fake._audio_decoder.decoder._tpad_mask_cache == {}
    assert fake._audio_decoder.decoder._prepared_audio_ccl == {}


def test_untraced_denoise_releases_nothing(monkeypatch, expect_error):
    fake = _fake_pipeline(trace_denoise=False)
    _denoise_until_metadata(fake, monkeypatch, expect_error)
    assert fake._transformer.released == 0
    assert fake._audio_decoder.decoder._tpad_mask_cache == {(256, 49, "bf16"): ("M", "inv")}


def test_release_traces_still_drops_the_audio_tpad_masks():
    fake = _fake_pipeline(trace_denoise=False)
    pm.MiniMaxH3Pipeline.release_traces(fake)
    assert fake._transformer.released == 1
    assert fake._audio_decoder.decoder._tpad_mask_cache == {}
    assert fake._audio_decoder.decoder._prepared_audio_ccl == {}


@pytest.mark.parametrize(
    ("condition_rows", "steps", "request_kwargs", "job"),
    [
        (0, 4, {}, ("text", 4)),
        (2, 8, {"keyframe_anchors": ("first",)}, ("image", 8)),
        (2, 4, {"keyframe_anchors": ("last",)}, ("last-frame", 4)),
        (4, 4, {"keyframe_anchors": ("first", "last")}, ("last-frame", 4)),
        (2, 4, {"condition_spec": [("video", 2)], "reference_kinds": ["image"]}, ("reference", 4)),
        (2, 4, {"condition_spec": [("video", 2)], "reference_kinds": ["video"]}, ("media-reference", 4)),
    ],
)
def test_denoise_names_its_job_to_the_sol_schedule(
    monkeypatch, expect_error, condition_rows, steps, request_kwargs, job
):
    fake = _fake_pipeline(trace_denoise=False)
    fake.task, jobs = "ref2va", []
    fake._is_sol_dense_step = lambda step, first_stage, **request: jobs.append((step, request["job"]))
    _denoise_until_metadata(
        fake, monkeypatch, expect_error, condition_rows=condition_rows, steps=steps, **request_kwargs
    )
    assert jobs == [(step, job) for step in range(steps)]


def test_denoise_starts_the_sol_schedule_at_its_sol_first_step(monkeypatch, expect_error):
    fake = _fake_pipeline(trace_denoise=False)
    steps = []
    fake._is_sol_dense_step = lambda step, first_stage, **request: steps.append(step)
    _denoise_until_metadata(fake, monkeypatch, expect_error, steps=2, sol_first_step=3)
    assert steps == [3, 4]
