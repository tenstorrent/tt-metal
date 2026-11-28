# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn schedule (which denoise steps and blocks stay dense) and the per-request route constants. Host only,
no device."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ....models.transformers.minimax_h3.attention_minimax_h3 import MiniMaxH3Attention
from ....models.transformers.minimax_h3.sol_prepass import SolGeometry, build_route_constants, route_factors
from ....pipelines.minimax_h3.packing import video_latent_num_frames
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from ....pipelines.minimax_h3.policy import SolSchedule, SolTextCell

_SOL_ENV = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED")


_EROS = SolSchedule(tau=1.13, dense_steps=3, dense_layers=0, sinks=True)  # the 10Eros-Max card and a third dense step
_EROS_CELL = SolTextCell(tau=1.97, pooled=False, over_frames=158, max_frames=243)  # text jobs over 6 s up to 10 s
# with no switch set: clips up to 10 s, and the text cell
_EROS_DEFAULT = replace(_EROS, max_frames=243, max_frames_text=243, text_cell=_EROS_CELL)
_HF = SolSchedule(tau=1.0, dense_steps=3, dense_layers=2, sinks=False)  # NVIDIA's recipe and a third dense step
_HF_DEFAULT = replace(_HF, max_frames=158, max_frames_text=243)  # no switch set: up to 6 s, 10 s with no keyframe


@pytest.mark.parametrize(
    ("file", "task", "env", "expected"),
    [
        ("/models/v1/v1t.safetensors", "t2va", {}, _EROS_DEFAULT),
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_TAU": "1.2"}, replace(_EROS_DEFAULT, tau=1.2, text_cell=None)),
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_POOLED": "1"}, replace(_EROS_DEFAULT, text_cell=None)),
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_ATTN": "0"}, None),  # the off switch
        ("/models/v1/v1tm.safetensors", "t2va", {}, _EROS_DEFAULT),  # Mystic
        ("/models/v1/v1tm.safetensors", "t2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/v1/v1t.safetensors", "ref2va", {}, None),
        ("/models/v1/v1tm.safetensors", "ref2va", {}, None),
        ("/models/v1/v1t.safetensors", "ref2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/v1/v1tm.safetensors", "ref2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/v1/v1n.safetensors", "t2va", {}, None),  # the non-Turbo build
        (None, "t2va", {}, None),
    ],
)
def test_the_10eros_max_turbo_file_runs_sol_attn_by_default(monkeypatch, file, task, env, expected):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.task, pipeline.transformer_file = task, file and Path(file)
    assert pipeline._requested_sol_schedule() == expected


@pytest.mark.parametrize(
    ("hyperflow", "task", "env", "expected"),
    [
        (object(), "t2va", {}, _HF_DEFAULT),
        (object(), "t2va", {"H3_SOL_ATTN": "0"}, None),  # the off switch
        (object(), "t2va", {"H3_SOL_ATTN": "1"}, _HF),
        (object(), "ref2va", {}, None),
        (object(), "ref2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),
        (None, "t2va", {}, None),  # a Turbo build without the HyperFlow LoRA
        (None, "t2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),
    ],
)
def test_hyperflow_runs_sol_attn_by_default(monkeypatch, hyperflow, task, env, expected):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.task, pipeline.lora_path = hyperflow, task, Path("/adapters/other.safetensors")
    assert pipeline._requested_sol_schedule() == expected


_LIGHTX2V = "/adapters/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
_LIGHTX2V_REF = "/adapters/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors"


@pytest.mark.parametrize(
    ("lora", "task", "env", "expected"),
    [
        (_LIGHTX2V, "t2va", {}, SolSchedule(max_frames=243, max_frames_text=243)),  # no switch set: up to 10 s
        (_LIGHTX2V, "t2va", {"H3_SOL_ATTN": "0"}, None),
        (_LIGHTX2V, "ref2va", {}, None),
        (_LIGHTX2V_REF, "ref2va", {}, SolSchedule(max_frames=243, max_frames_text=243)),  # up to 10 s
        (_LIGHTX2V_REF, "ref2va", {"H3_SOL_ATTN": "0"}, None),
        (_LIGHTX2V_REF, "ref2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),
        (_LIGHTX2V_REF, "t2va", {}, None),
        ("/adapters/other.safetensors", "t2va", {}, None),
    ],
)
def test_the_lightx2v_adapter_runs_sol_attn_by_default(monkeypatch, lora, task, env, expected):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path, pipeline.task = None, Path(lora), task
    assert pipeline._requested_sol_schedule() == expected


@pytest.mark.parametrize(
    ("env", "num_frames", "keyframes", "sol"),
    [
        ({}, 243, False, True),  # a 10 s text job
        ({}, 243, True, False),  # a 10 s image job
        ({}, 158, True, True),  # a 6 s image job
        ({}, 260, False, False),
        ({"H3_SOL_ATTN": "0"}, 243, False, False),  # the off switch
        ({"H3_SOL_ATTN": "1"}, 243, True, True),
    ],
)
def test_hyperflow_default_reaches_10_s_only_for_text_jobs(monkeypatch, env, num_frames, keyframes, sol):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow = object()
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    sparse = [
        pipeline._sol_schedule is not None
        and not pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=keyframes)
        for step in range(8)
    ]
    assert sparse == ([False] * 3 + [True] * 5 if sol else [False] * 8)


def _pipeline(monkeypatch, env, cls=MiniMaxH3Pipeline):
    """A pipeline without `__init__`, holding only what the Sol-Attn hookup reads, under `env`."""
    for name in _SOL_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    pipeline = cls.__new__(cls)
    pipeline.task, pipeline.transformer_file = "t2va", None
    pipeline.dynamic_length = False
    pipeline._sol_schedule = None
    pipeline._warming = False
    return pipeline


@pytest.mark.parametrize(
    ("env", "warming", "num_frames", "dense"),
    [
        ({}, False, 158, [True] * 3 + [False] * 5),
        ({}, False, 243, [True] * 3 + [False] * 5),
        ({}, False, 260, [True] * 8),
        ({}, False, 362, [True] * 8),
        ({"H3_SOL_ATTN": "1"}, False, 362, [True] * 3 + [False] * 5),
        ({}, True, 362, [True] + [False] * 7),  # a rung's warm-up clip still captures the sparse trace
        # and the dense one, which a clip over the default's length replays, for a schedule with no dense step too
        ({"H3_SOL_DENSE_STEPS": "0"}, True, 158, [True] + [False] * 7),
    ],
)
def test_the_default_runs_a_clip_over_its_length_dense(monkeypatch, env, warming, num_frames, dense):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.transformer_file, pipeline._warming = Path("/models/v1/v1t.safetensors"), warming
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    assert [
        pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=True) for step in range(8)
    ] == dense


def test_a_new_prompt_length_keeps_the_denoise_traces(monkeypatch):
    pipeline = _pipeline(monkeypatch, {"H3_SOL_ATTN": "1"})
    pipeline.sp_factor, pipeline._buckets, pipeline._request_state = 1, {}, SimpleNamespace(warm=True)
    pipeline._sol_key, pipeline._log, releases = (None, None), lambda message: None, []
    pipeline._release_denoise_traces = lambda: releases.append(1)
    transformer = SimpleNamespace(set_sol_request=lambda sol, **schedule: None)
    job = {"num_latent_frames": 47, "keyframes": True}
    pipeline._set_sol_attention(transformer, 8, 4096, 512, **job)  # the first request brings the schedule: one release
    pipeline._set_sol_attention(transformer, 8, 4128, 544, **job)  # a longer prompt under it: the traces stay
    assert len(releases) == 1


@pytest.mark.parametrize(
    ("num_frames", "keyframes", "variant"),
    [
        (243, False, (1.97, False)),  # a 10 s text job: the cell
        (175, False, (1.97, False)),
        (243, True, (1.13, True)),  # a 10 s image job
        (158, False, (1.13, True)),  # a 6 s text job
        (260, False, (1.13, True)),
    ],
)
def test_the_10eros_max_text_cell_covers_text_jobs_over_6_s_up_to_10_s(num_frames, keyframes, variant):
    assert _EROS_DEFAULT.variant(video_latent_num_frames(num_frames), keyframes) == variant
    assert _EROS.variant(video_latent_num_frames(num_frames), keyframes) == (1.13, True)


def test_text_and_image_jobs_alternate_at_a_rung_and_keep_the_denoise_traces(monkeypatch):
    pipeline = _pipeline(monkeypatch, {})
    pipeline.transformer_file = Path("/models/v1/v1t.safetensors")
    pipeline.sp_factor, pipeline._buckets, pipeline._request_state = 1, {}, SimpleNamespace(warm=True)
    pipeline._sol_key, pipeline._log, releases, armed = (None, None), lambda message: None, [], []
    pipeline._release_denoise_traces = lambda: releases.append(1)
    transformer = SimpleNamespace(set_sol_request=lambda sol, **kwargs: armed.append((kwargs["tau"], kwargs["pooled"])))
    for latent, keyframes in ((72, False), (72, True), (47, False)):
        pipeline._set_sol_attention(transformer, 8, 4096, 512, num_latent_frames=latent, keyframes=keyframes)
        pipeline._warm_other_sol_variant(transformer, latent)  # warm-up's third step: the variant the clip does not run
    # a 6 s clip's text and image jobs run the same variant: its warm-up arms no other
    assert armed == [(1.97, False), (1.13, True), (1.13, True), (1.97, False), (1.13, True)]
    assert len(releases) == 1  # the schedule's arrival


def test_warm_up_runs_a_third_step_only_for_a_schedule_with_a_text_cell(monkeypatch):
    pipeline = _pipeline(monkeypatch, {"H3_SOL_ATTN": "1"})
    pipeline.transformer_file = Path("/models/v1/v1t.safetensors")
    pipeline._sol_schedule, pipeline._sol_key = pipeline._requested_sol_schedule(), ((8, 4096, 512), (1.13, True))
    pipeline._warm_other_sol_variant(SimpleNamespace(), 72)  # arms nothing
    runs, pipeline._force_bucket, pipeline.bucket_denoise = [], None, True
    monkeypatch.setattr(type(pipeline), "__call__", lambda self, prompt, **kwargs: runs.append(kwargs))
    pipeline._run_forced(8, "a prompt", {})
    monkeypatch.delenv("H3_SOL_ATTN")
    pipeline._run_forced(8, "a prompt", {})
    assert [run["num_inference_steps"] for run in runs] == [3, 4]


def test_a_new_tau_keeps_the_held_prepass():
    """Requests alternate between (tau, pooled) pairs at one padded length: its pre-pass, which keeps a route
    program per tau, stays."""
    prepared, released = [], []
    prepass = SimpleNamespace(
        tau=1.13, prepare=lambda geo, scale, constants: prepared.append(geo), _release_state=lambda: released.append(1)
    )
    attention = MiniMaxH3Attention.__new__(MiniMaxH3Attention)
    attention.__dict__.update(
        use_ring=True,
        dynamic_length=False,
        sdpa_scale=0.5,
        parallel_config=SimpleNamespace(sequence_parallel=SimpleNamespace(factor=8)),
        _sol={"prepass": {512: prepass}, "on": False, "dense_step": False, "tau": 1.0, "pooled": True},
    )
    for tau, pooled in ((1.13, True), (1.97, False), (1.13, True)):
        attention.set_sol_request((512, 4000, 64), tau=tau, constants=None, pooled=pooled)
        assert (attention._sol["tau"], attention._sol["pooled"], attention._sol["on"]) == (tau, pooled, True)
    assert attention._sol["prepass"] == {512: prepass}
    assert len(prepared) == 3 and released == []


_RULE = {"band": 1, "force_first_block": True, "dense_prefix_queries": True}


def _mask(hit, const_or, valid_blocks):
    """The route kernel's block mask for a score that passes (hit 1) or misses (hit 0) everywhere."""
    return ((hit + const_or) > 0.5).float() * valid_blocks


def _reference_masks(geo, sink_tokens, rule=_RULE):
    c = build_route_constants(geo, sink_tokens=sink_tokens, scale=0.125, **rule)
    return [_mask(hit, c["const_or"], c["valid_blocks"]) for hit in (0.0, 1.0)], c["n_valid_blocks"]


@pytest.mark.parametrize(
    "shards, rows, logical_n, sink_tokens",
    [
        (8, 9600, 73419, 843),  # 6 s rung
        (8, 9600, 73419, 0),
        (8, 9600, 76800, 843),  # no padding
        (8, 10336, 77467, 4607),  # ragged last block per shard, sink longer than a few blocks
        (8, 6592, 51983, 559),
        (8, 6592, 20000, 7000),  # whole shards of padding, sink past the first shard
        (8, 14400, 110219, 843),  # 10 s rung
        (4, 9600, 38000, 300),
    ],
)
@pytest.mark.parametrize("rule", [_RULE, {"band": 0, "force_first_block": False, "dense_prefix_queries": False}])
def test_route_factors_compose_to_the_route_constants(shards, rows, logical_n, sink_tokens, rule):
    geo = SolGeometry(shards=shards, rows=rows, logical_n=logical_n)
    f = route_factors(geo, sink_tokens=sink_tokens, **rule)
    const_or = f["base"] + f["sink_cols"] + f["prefix_rows"]
    valid_blocks = f["q_full"] * f["full_cols"]
    masks, n_valid_blocks = _reference_masks(geo, sink_tokens, rule)
    assert f["n_valid_blocks"] == n_valid_blocks
    for hit, expected in zip((0.0, 1.0), masks):
        assert torch.equal(_mask(hit, const_or, valid_blocks), expected)


@pytest.mark.parametrize(("rows", "logical_n"), [(9600, 73419), (14400, 110219)])  # the 6 s and 10 s rungs
def test_no_score_drops_a_pair_with_a_prefix_token(rows, logical_n):
    """The text, condition and audio rows are the sink prefix: only video-to-video pairs can go sparse."""
    geo, sink_tokens = SolGeometry(shards=8, rows=rows, logical_n=logical_n), 843
    c = build_route_constants(geo, sink_tokens=sink_tokens, scale=0.125, **_RULE)
    miss, valid = _mask(0.0, c["const_or"], c["valid_blocks"]), c["valid_blocks"][0, 0]
    prefix = [(s, b) for s in range(geo.shards) for b in range(geo.nb) if s * geo.rows + b * geo.block < sink_tokens]
    assert len(prefix) == -(-sink_tokens // geo.block)
    for s, b in prefix:
        column = s * geo.nb_pad + b
        assert valid[: geo.nb, column].all()  # a full block: computed exactly, not pooled
        assert torch.equal(miss[s, 0, b], valid[b])  # as a query: every key block
        assert (miss[:, 0, :, column] == valid[:, column]).all()  # as a key: for every query block
