# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Device-free checks that a denoise re-capture leaves the audio decoder's traces and tpad masks alone, and that a
denoise names its job and its steps to the Sol-Attn schedule and refuses the LCM sampler where its step is not valid."""

from types import SimpleNamespace
from unittest.mock import MagicMock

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
    transformer = SimpleNamespace(released=0, set_balanced_rows_pins=lambda on: None)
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
        _request_state=SimpleNamespace(warm=False, holds=lambda shape_key: False, kept_tables=lambda shape_key: None),
        _audio_decoder=_audio_decoder(),
        _transformer=transformer,
        _pdd=None,
        _sol_schedule=None,
        _lowres_weights=lambda: None,
        _log=lambda message: None,
        _padded_length=lambda seq_len: seq_len,
        _sound_column_geometry=lambda *args: None,
        _step_endpoints=lambda scheduler, audio_scheduler: None,
        _before_denoise=lambda rung, canvas, steps: None,
        _tile_warm=lambda geometry: True,
        _tile_stage=lambda transformer, geometry, traced: None,
        _set_sol_attention=lambda *args, **kwargs: None,
        _is_sol_dense_step=lambda *args, **kwargs: False,
        _sol_job_dense_steps=lambda: None,
    )

    def device_metadata(layout, rung, vsa_geometry=None):
        raise _ReachedMetadata

    fake._device_metadata = device_metadata
    fake.release_traces = lambda: pm.MiniMaxH3Pipeline.release_traces(fake)
    fake._release_denoise_traces = lambda: pm.MiniMaxH3Pipeline._release_denoise_traces(fake)
    fake._release_traces_for_recapture = lambda: pm.MiniMaxH3Pipeline._release_traces_for_recapture(fake)
    fake.condition_video_short_rows = None
    fake._tt_cond_video = fake._tt_cond_video_short = MagicMock()
    fake._condition_video_buffer = lambda *args: pm.MiniMaxH3Pipeline._condition_video_buffer(fake, *args)
    return fake


_REACHED_METADATA = (_ReachedMetadata, "reached _device_metadata")


def _denoise_until_metadata(
    fake, monkeypatch, expect_error, *, condition_rows=0, steps=8, switch=None, stops=_REACHED_METADATA, **request
):
    monkeypatch.setattr(pm, "build_slot_routing", lambda layout, roles: (None, ()))
    monkeypatch.setattr(pm, "adaln_indices", lambda token_tags, row_slot: None)
    # The sampler is chosen before `_device_metadata`: a switch left set in the shell must not reach these tests.
    monkeypatch.delenv("MINIMAX_H3_SAMPLER", raising=False)
    if switch is not None:
        monkeypatch.setenv("MINIMAX_H3_SAMPLER", switch)
    layout = SimpleNamespace(
        num_condition_video_rows=condition_rows,
        num_condition_audio_rows=0,
        text_indices=torch.zeros(8),
        token_tags=torch.zeros(8),
        sequence_length=1000,
        digest=lambda: b"",
    )
    scheduler = SimpleNamespace(timesteps=torch.zeros(steps), step_coefficient=lambda i: 0.0)
    with expect_error(*stops):
        pm.MiniMaxH3Pipeline._denoise(
            fake,
            fake._transformer,
            layout,
            MagicMock(),  # the prompt: read only past `_device_metadata`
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


def test_a_request_the_balanced_pins_gate_turns_down_on_a_warm_rung_runs_untraced_once(monkeypatch, expect_error):
    """The table's programs at the pinned rows are not the pins', and `block_stack` captures a new trace key with no
    prep run: the first such request at a warm rung releases the denoise traces and runs untraced, as a cold rung.
    Once its steps have run `_denoise` marks the table's key warm (`_BucketState.warm_table`): the next is traced."""
    monkeypatch.delenv(pm._RECAPTURE_KEEPS_AUDIO_ENV, raising=False)
    monkeypatch.setattr(pm, "ttnn", MagicMock())
    stub, flags, traced = MagicMock(), [], []

    def log(message):
        if message.startswith("denoise breakdown"):  # the line `_denoise` logs once its steps have run
            raise LookupError("steps ran")

    fake = _fake_pipeline(trace_denoise=True)
    fake._request_state = MagicMock(warm=True, warm_table=False, tile_rows=False)
    transformer = fake._transformer = MagicMock(
        side_effect=lambda **inputs: traced.append(inputs["traced"]) or (stub, stub),
        set_balanced_rows_pins=flags.append,
    )
    stubbed = "_tt_cond_video _tt_video _tt_audio _tt_timestep _tt_logical_n _tt_video_out_idx _tt_audio_out_idx"
    vars(fake).update(
        dict.fromkeys(f"{stubbed} _pad_host_rows _logical_length _output_indices _before_step".split(), stub),
        _balanced_pins_at=lambda rung, canvas: canvas == (48, 84),
        _log=log,
        mesh_device=None,
        use_persistent_ccl_buffers=True,
        _index_shape_key=None,
        _adaln_segment=lambda *args: None,
        _timestep_inputs=lambda levels: (stub, None),
        _step_cache=lambda *args: (None, None),
    )
    for canvas in ((48, 84), (42, 96), (42, 96), None):
        _denoise_until_metadata(
            fake, monkeypatch, expect_error, canvas=canvas, steps=1, stops=(LookupError, "steps ran")
        )
    assert flags == [True, False, False, True], "the gate's answer reaches the transformer; no canvas: the pins"
    assert traced == [True, False, True, True]
    assert transformer.release_traces.call_count == 1


def test_the_first_request_of_a_condition_video_buffer_on_a_warm_rung_runs_untraced_once(monkeypatch, expect_error):
    """A model with a short buffer has two: the long one can first be asked for at a rung whose traces a short
    reference captured. That request binds it and compiles its programs, the refresh copy among them, untraced."""
    monkeypatch.delenv(pm._RECAPTURE_KEEPS_AUDIO_ENV, raising=False)
    monkeypatch.delenv(pm._CONDITION_SHORT_ENV, raising=False)
    monkeypatch.setattr(pm, "ttnn", MagicMock())
    stub, bound, traced = MagicMock(), MagicMock(), []

    def log(message):
        if message.startswith("denoise breakdown"):  # the line `_denoise` logs once its steps have run
            raise LookupError("steps ran")

    fake = _fake_pipeline(trace_denoise=True)
    fake._request_state = MagicMock(warm=True, warm_table=True, tile_rows=False)
    transformer = fake._transformer = MagicMock(
        side_effect=lambda **inputs: traced.append(inputs["traced"]) or (stub, stub)
    )
    long = MagicMock(value=None)
    long.update.side_effect = lambda *args, **kwargs: setattr(long, "value", bound)
    stubbed = "_tt_cond_video_short _tt_video _tt_audio _tt_timestep _tt_logical_n _tt_video_out_idx _tt_audio_out_idx"
    vars(fake).update(
        dict.fromkeys(f"{stubbed} _pad_host_rows _logical_length _output_indices _before_step".split(), stub),
        _tt_cond_video=long,
        condition_video_short_rows=8192,
        _balanced_pins_at=lambda rung, canvas: True,
        _log=log,
        mesh_device=None,
        use_persistent_ccl_buffers=True,
        _index_shape_key=None,
        _adaln_segment=lambda *args: None,
        _timestep_inputs=lambda levels: (stub, None),
        _step_cache=lambda *args: (None, None),
    )
    request = dict(keyframe_anchors=("first", "last"), steps=1, stops=(LookupError, "steps ran"))
    for condition_rows in (2016, 8200, 8200):
        _denoise_until_metadata(fake, monkeypatch, expect_error, condition_rows=condition_rows, **request)
    assert traced == [True, False, True]
    assert transformer.release_traces.call_count == 1
    assert pm.ttnn.copy.call_args_list.count(((bound, bound),)) == 1


def test_the_first_local_stage_of_c2s_full_on_a_warm_rung_runs_untraced_once(monkeypatch, expect_error):
    """Mode full's late local attention runs the sparse op's programs under a trace key of its own, and `block_stack`
    captures a new trace key with no prep run: the first full-grid stage at a warm rung releases the denoise traces
    and runs untraced, as a cold rung. The next is traced, and so is a request with the key off."""
    from ....pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf
    from ....pipelines.minimax_h3.vsa_geometry import build_vsa_geometry, vsa_min_padded_len

    monkeypatch.delenv(pm._RECAPTURE_KEEPS_AUDIO_ENV, raising=False)
    monkeypatch.setattr(pm, "ttnn", MagicMock())
    monkeypatch.setattr(pf, "StateTensor", MagicMock)
    monkeypatch.setattr(pf, "from_torch", lambda host, **kwargs: host)
    stub, traced = MagicMock(), []

    def log(message):
        if message.startswith("denoise breakdown"):  # the line `_denoise` logs once its steps have run
            raise LookupError("steps ran")

    class Geometry:  # a real tile geometry; the stubbed slot routing has no rows to permute
        def __init__(self, real):
            self.real = real

        def __getattr__(self, name):
            return getattr(self.real, name)

        def permute_metadata(self, rows):
            return rows

    grid, segments = (8, 8, 8), (40,)
    padded = vsa_min_padded_len(segments, grid, 4)
    geometry = Geometry(build_vsa_geometry(segments, grid, sp_factor=4, padded_len=padded))
    fake = _fake_pipeline(trace_denoise=True)
    fake._request_state = MagicMock(warm=True, warm_table=True, tile_rows=False)
    transformer = fake._transformer = MagicMock(
        side_effect=lambda **inputs: traced.append(inputs["traced"]) or (stub, stub)
    )
    stubbed = "_tt_cond_video _tt_video _tt_audio _tt_timestep _tt_logical_n _tt_video_out_idx _tt_audio_out_idx"
    vars(fake).update(
        dict.fromkeys(f"{stubbed} _pad_host_rows _logical_length _output_indices _before_step".split(), stub),
        _balanced_pins_at=lambda rung, canvas: True,
        _log=log,
        mesh_device=None,
        use_persistent_ccl_buffers=True,
        _index_shape_key=None,
        _adaln_segment=lambda *args: None,
        _timestep_inputs=lambda levels: (stub, None),
        _step_cache=lambda *args: (None, None),
        vsa_config=None,
        _vsa_geometry=lambda *args: geometry,
        _tile_warm=lambda geometry: pf.MiniMaxH3FlashPipeline._tile_warm(fake, geometry),
        _tile_stage=lambda *args: pf.MiniMaxH3FlashPipeline._tile_stage(fake, *args),
        _c2s_late=True,
        _c2s_bound=False,
        _c2s_held=None,
        _c2s_host=None,
        _c2s_warm=frozenset(),
        transformer_config={"num_attention_heads": 8},
        tp_factor=2,
        sp_axis=0,
    )
    request = dict(vsa_grid=grid, steps=1, stops=(LookupError, "steps ran"))
    for late in (True, True, False):
        fake._c2s_late = late
        _denoise_until_metadata(fake, monkeypatch, expect_error, **request)
    assert traced == [False, True, True]
    assert transformer.release_traces.call_count == 1
    assert transformer.set_local_routing.call_args_list[-1].args == (None,)
    assert fake._c2s_warm == {padded}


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


def _warm_sol_worker(monkeypatch):
    """A warm 10Eros-Max worker under `H3_SOL_ATTN=1` whose denoise runs the pipeline's own Sol-Attn hookup, with
    the steps its last denoise ran dense, each Sol request it made and its log lines."""
    monkeypatch.setenv("H3_SOL_ATTN", "1")
    for name in (pm.SOL_DENSE_JOB_ENV, pm.SOL_DENSE_STEPS_JOB_ENV):
        monkeypatch.delenv(name, raising=False)
    fake = _fake_pipeline(trace_denoise=True)
    requests, dense, log = [], [], []
    fake._log = log.append
    fake._transformer.set_sol_request = lambda sol, **kwargs: requests.append(sol)
    fake._requested_sol_schedule = lambda: pm.sol_schedule(pm.os.environ, "10eros-max")
    fake._sol_ref_jobs, fake._sol_t2va_jobs = lambda: None, lambda: {}
    fake._sol_schedule, fake._sol_key, fake._warming = fake._requested_sol_schedule(), None, False
    fake._set_sol_attention = lambda *args, **kwargs: pm.MiniMaxH3Pipeline._set_sol_attention(fake, *args, **kwargs)
    fake._sol_job_dense_steps = lambda: pm.MiniMaxH3Pipeline._sol_job_dense_steps(fake)

    def is_dense(*args, **kwargs):
        dense.append(pm.MiniMaxH3Pipeline._is_sol_dense_step(fake, *args, **kwargs))
        return dense[-1]

    fake._is_sol_dense_step = is_dense
    fake._request_state.warm = True
    return fake, dense, requests, log


def test_a_dense_job_between_sol_jobs_on_a_warm_rung_releases_no_trace(monkeypatch, expect_error):
    """`H3_SOL_DENSE_JOB=1` runs a job's every step dense under the Sol-Attn schedule in force: the rung stays warm
    and its denoise traces stay, so a worker going Sol, dense, Sol, dense recaptures nothing."""
    fake, dense, requests, _ = _warm_sol_worker(monkeypatch)
    schedule, state = fake._sol_schedule, fake._request_state
    image = dict(condition_rows=1, keyframe_anchors=("first",))
    for flag, request in (("", {}), ("1", {}), ("", image), ("1", image)):
        monkeypatch.setenv(pm.SOL_DENSE_JOB_ENV, flag)
        dense.clear()
        _denoise_until_metadata(fake, monkeypatch, expect_error, **request)
        assert dense == ([True] * 8 if flag else [True] * 3 + [False] * 5)
        assert fake._sol_schedule == schedule and state.warm
    assert fake._transformer.released == 0
    assert requests and None not in requests  # each request kept a Sol request on its rung


@pytest.mark.parametrize("steps", [4, 8])
def test_a_jobs_dense_step_count_on_a_warm_rung_releases_no_trace(monkeypatch, expect_error, steps):
    """`H3_SOL_DENSE_STEPS_JOB` keeps only a job's first steps dense under the Sol-Attn schedule in force, 3 dense
    steps here: the rung stays warm and its denoise traces stay whatever count each job asks, a count the schedule
    does not hold changes nothing but one log line, and a dense job stays dense."""
    fake, dense, requests, log = _warm_sol_worker(monkeypatch)
    schedule, state = fake._sol_schedule, fake._request_state
    frames = dict(condition_rows=2, keyframe_anchors=("first", "last"))
    jobs = [(None, {}, 3), ("2", frames, 2), ("1", frames, 1), (None, frames, 3), ("3", {}, 3), ("1", {}, 1)]
    jobs += [(value, frames, 3) for value in ("0", "4", "-1", "two", "", "1.0")]
    for value, request, count in [
        *jobs,
        ("1", {pm.SOL_DENSE_JOB_ENV: "1"}, steps),
        ("9", {"first_stage": True}, steps),
    ]:
        request = dict(request)
        monkeypatch.setenv(pm.SOL_DENSE_JOB_ENV, request.pop(pm.SOL_DENSE_JOB_ENV, ""))
        if value is None:
            monkeypatch.delenv(pm.SOL_DENSE_STEPS_JOB_ENV, raising=False)
        else:
            monkeypatch.setenv(pm.SOL_DENSE_STEPS_JOB_ENV, value)
        dense.clear(), log.clear()
        _denoise_until_metadata(fake, monkeypatch, expect_error, steps=steps, **request)
        assert dense == [step < count for step in range(steps)], value
        ignored = value not in (None, "1", "2", "3") and "first_stage" not in request
        assert len([line for line in log if pm.SOL_DENSE_STEPS_JOB_ENV in line]) == ignored, value
        assert fake._sol_schedule == schedule and state.warm
    assert fake._transformer.released == 0
    assert requests and None not in requests  # each request kept a Sol request on its rung


@pytest.mark.parametrize("after_lowres", [False, True])
def test_denoise_tells_the_sol_schedule_whether_a_lowres_stage_ran_before_it(monkeypatch, expect_error, after_lowres):
    fake = _fake_pipeline(trace_denoise=False)
    told = []
    fake._is_sol_dense_step = lambda step, first_stage, **request: told.append(request["after_lowres"])
    _denoise_until_metadata(fake, monkeypatch, expect_error, steps=2, after_lowres=after_lowres)
    assert told == [after_lowres, after_lowres]


_STEP_ENDPOINTS = {"_step_endpoints": lambda scheduler, audio_scheduler: (torch.zeros(8), torch.zeros(8))}
_USE_EULER = (ValueError, "use the Euler sampler")


@pytest.mark.parametrize(
    ("switch", "model", "noise", "stops"),
    [
        ("lcm", _STEP_ENDPOINTS, True, _USE_EULER),
        ("lcm", {"_pdd": {"heads": {}}}, True, _USE_EULER),
        ("lcm", {}, False, (ValueError, "sampler_noise")),
        ("LCM", {}, True, (ValueError, "MINIMAX_H3_SAMPLER")),
        ("lcm", {}, True, _REACHED_METADATA),
        (None, {**_STEP_ENDPOINTS, "_pdd": {"heads": {}}}, False, _REACHED_METADATA),
    ],
    ids=["step endpoints", "PDD heads", "no noise generator", "bad switch value", "lcm runs", "euler runs"],
)
def test_the_lcm_sampler_is_refused_where_its_step_is_not_valid(monkeypatch, expect_error, switch, model, noise, stops):
    """An LCM step takes the forward's output for the velocity to the clean latent, which a model with step endpoints
    or PDD heads does not give, and draws its noise off the request's generator."""
    fake = _fake_pipeline(trace_denoise=False)
    vars(fake).update(model)
    sampler_noise = torch.Generator() if noise else None
    _denoise_until_metadata(fake, monkeypatch, expect_error, switch=switch, stops=stops, sampler_noise=sampler_noise)


@pytest.mark.parametrize(("asked", "fidelity"), [(None, None), ("lofi", "LoFi"), ("HiFi2", "HiFi2")])
def test_each_forward_runs_its_sdpa_multiplies_at_the_fidelity_the_request_key_asks_for(
    monkeypatch, expect_error, asked, fidelity
):
    if asked is None:
        monkeypatch.delenv(pm.REQUEST_SDPA_FIDELITY_ENV, raising=False)
    else:
        monkeypatch.setenv(pm.REQUEST_SDPA_FIDELITY_ENV, asked)
    transformer = MagicMock()
    pm.MiniMaxH3Pipeline._before_step(SimpleNamespace(dynamic_length=False), transformer, 0)
    transformer.set_sdpa_matmul_fidelity.assert_called_once_with(fidelity and getattr(pm.ttnn.MathFidelity, fidelity))
    if asked is not None:  # dynamic length builds its SDPA configs once: the key is refused, not ignored
        with expect_error(ValueError, "DYNAMIC_LENGTH=0"):
            pm.MiniMaxH3Pipeline._before_step(SimpleNamespace(dynamic_length=True), transformer, 0)
