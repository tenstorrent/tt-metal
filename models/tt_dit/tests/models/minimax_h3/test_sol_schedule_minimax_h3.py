# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn schedule (which denoise steps and blocks stay dense) and the per-request route constants. Host only,
no device."""

from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from ....models.transformers.minimax_h3.sol_prepass import SolGeometry, build_route_constants, route_factors
from ....models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from ....pipelines.minimax_h3.packing import video_latent_num_frames
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from ....pipelines.minimax_h3.policy import (
    EROS_MAX_V1_TURBO,
    EROS_MAX_V1_TURBO_MYSTIC,
    EROS_MAX_V1_TURBO_MYSTIC_025,
    SOL_DENSE_BLOCKS_ENV,
    SOL_DENSE_JOB_ENV,
    SOL_DENSE_STEPS_JOB_ENV,
    SOL_SINKS_ENV,
    SOL_SPARSE_STEPS_ENV,
    SOL_SPARSE_STEPS_JOB_ENV,
    SolSchedule,
    sol_ref_job_kind,
)

_SOL_ENV = (
    "H3_SOL_ATTN",
    "H3_SOL_TAU",
    "H3_SOL_DENSE_STEPS",
    "H3_SOL_DENSE_LAYERS",
    "H3_SOL_POOLED",
    SOL_DENSE_BLOCKS_ENV,
    SOL_DENSE_JOB_ENV,
    SOL_DENSE_STEPS_JOB_ENV,
    SOL_SINKS_ENV,
    SOL_SPARSE_STEPS_ENV,
    SOL_SPARSE_STEPS_JOB_ENV,
)


_EROS = SolSchedule(tau=1.13, dense_steps=3, dense_layers=0, sinks=True)  # the 10Eros-Max card and a third dense step
_EROS_DEFAULT = replace(_EROS, max_frames=243)  # with no switch set: clips up to 10 s
_HF = SolSchedule(tau=1.0, dense_steps=3, dense_layers=2, sinks=False)  # NVIDIA's recipe and a third dense step


@pytest.mark.parametrize(
    ("file", "task", "env", "expected"),
    [
        ("/models/v1/v1t.safetensors", "t2va", {}, None),  # Turbo itself: no weights of its stem are judged
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_TAU": "1.2"}, None),
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_ATTN": "1"}, _EROS),  # the on switch, its preset
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_ATTN": "0"}, None),  # the off switch
        ("/models/v1/v1tm.safetensors", "t2va", {}, _EROS_DEFAULT),  # Mystic
        ("/models/v1/v1tm.safetensors", "t2va", {"H3_SOL_TAU": "1.2"}, replace(_EROS_DEFAULT, tau=1.2)),
        ("/models/v1/v1tm.safetensors", "t2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/v1/v1t.safetensors", "ref2va", {}, None),  # and on a ref2va pipeline: no job of it is listed
        ("/models/v1/v1tm.safetensors", "ref2va", {}, _EROS_DEFAULT),  # for its listed jobs only, see below
        ("/models/v1/v1tm.safetensors", "ref2va", {"H3_SOL_ATTN": "0"}, None),  # the off switch
        ("/models/v1/v1t.safetensors", "ref2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/v1/v1tm.safetensors", "ref2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/refused/v1tm.safetensors", "t2va", {}, None),  # Mystic fused at another strength: not judged
        ("/models/refused/v1tm.safetensors", "ref2va", {}, None),
        ("/models/refused/v1tm.safetensors", "ref2va", {"H3_SOL_ATTN": "1"}, _EROS),  # the on switch, its preset
        ("/models/v1/v1tm025.safetensors", "t2va", {}, _EROS_DEFAULT),  # Mystic fused at 0.25
        ("/models/v1/v1tm025.safetensors", "ref2va", {}, _EROS_DEFAULT),
        ("/models/v1/v1tm025.safetensors", "t2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/renamed/v1tm.safetensors", "t2va", {}, _EROS_DEFAULT),  # the 0.25 fuse under Mystic's name
        ("/models/renamed/v1tm.safetensors", "ref2va", {}, _EROS_DEFAULT),
        ("/models/refused/v1tm025.safetensors", "t2va", {}, None),  # other weights under its name: not judged
        ("/models/v1/v1n.safetensors", "t2va", {}, None),  # the non-Turbo build
        (None, "t2va", {}, None),
    ],
)
def test_the_mystic_fuses_run_sol_attn_by_default_and_turbo_only_on_request(monkeypatch, file, task, env, expected):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.task, pipeline.transformer_file = task, file and Path(file)
    assert pipeline._requested_sol_schedule() == expected


@pytest.mark.parametrize(
    ("hyperflow", "task", "env", "expected"),
    [
        (object(), "t2va", {}, None),  # its card has Sol-Attn off by default
        (object(), "t2va", {"H3_SOL_ATTN": "0"}, None),
        (object(), "t2va", {"H3_SOL_ATTN": "1"}, _HF),  # the on switch, its preset
        (object(), "t2va", {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.2"}, replace(_HF, tau=1.2)),
        (object(), "ref2va", {}, None),
        (object(), "ref2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),
        (None, "t2va", {}, None),  # a Turbo build without the HyperFlow LoRA
        (None, "t2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),
    ],
)
def test_hyperflow_runs_sol_attn_only_on_request(monkeypatch, hyperflow, task, env, expected):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.task, pipeline.lora_path = hyperflow, task, Path("/adapters/other.safetensors")
    assert pipeline._requested_sol_schedule() == expected


_LIGHTX2V = "/adapters/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
_LIGHTX2V_REF = "/adapters/minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors"


@pytest.mark.parametrize(
    ("lora", "task", "env", "expected"),
    [
        (_LIGHTX2V, "t2va", {}, None),  # not in `policy.SOL_DEFAULT_ON`
        (_LIGHTX2V, "t2va", {"H3_SOL_ATTN": "0"}, None),
        (_LIGHTX2V, "t2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),  # the on switch, its preset
        (_LIGHTX2V, "t2va", {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "1"}, SolSchedule(dense_steps=1)),
        (_LIGHTX2V, "ref2va", {}, None),
        (_LIGHTX2V_REF, "ref2va", {}, None),
        (_LIGHTX2V_REF, "ref2va", {"H3_SOL_ATTN": "0"}, None),
        (_LIGHTX2V_REF, "ref2va", {"H3_SOL_ATTN": "1"}, SolSchedule()),
        (_LIGHTX2V_REF, "t2va", {}, None),
        ("/adapters/other.safetensors", "t2va", {}, None),
    ],
)
def test_the_lightx2v_adapters_run_sol_attn_only_on_request(monkeypatch, lora, task, env, expected):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path, pipeline.task = None, Path(lora), task
    assert pipeline._requested_sol_schedule() == expected


@pytest.mark.parametrize("num_frames", [158, 243])  # 6 s, 10 s
@pytest.mark.parametrize(
    ("lora", "task", "kind"),
    [
        (_LIGHTX2V, "t2va", "text"),
        (_LIGHTX2V, "t2va", "image"),  # a start-frame job
        (_LIGHTX2V, "t2va", "last-frame"),  # a last frame, alone or beside a first one
        (_LIGHTX2V_REF, "ref2va", "reference"),
        (_LIGHTX2V_REF, "ref2va", "text"),
    ],
)
@pytest.mark.parametrize(
    ("env", "sparse_from"),
    [
        ({}, None),  # no request setting: full attention on all 4 forwards
        ({"H3_SOL_ATTN": "1"}, 2),  # the preset: 2 dense forwards, then sparse
        ({"H3_SOL_ATTN": "1", SOL_DENSE_STEPS_JOB_ENV: "1"}, 1),
        ({"H3_SOL_ATTN": "1", SOL_DENSE_JOB_ENV: "1"}, None),
    ],
)
def test_lightx2v_runs_full_attention_unless_the_request_asks_for_sol_attn(
    monkeypatch, env, sparse_from, lora, task, kind, num_frames
):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path, pipeline.task = None, Path(lora), task
    assert _sparse_steps(pipeline, kind, num_frames, 4) == [
        sparse_from is not None and step >= sparse_from for step in range(4)
    ]


@pytest.mark.parametrize("num_frames", [158, 243])  # 6 s, 10 s
@pytest.mark.parametrize("kind", ["text", "image"])  # a text job, a start-frame job
@pytest.mark.parametrize(
    ("env", "sparse_from"),
    [
        ({}, None),  # no request setting: full attention on all 8 forwards
        ({"H3_SOL_ATTN": "1"}, 3),  # the preset: 3 dense forwards, then sparse
        ({"H3_SOL_ATTN": "1", SOL_DENSE_STEPS_JOB_ENV: "1"}, 1),
        ({"H3_SOL_ATTN": "1", SOL_DENSE_JOB_ENV: "1"}, None),
        ({SOL_DENSE_STEPS_JOB_ENV: "1"}, None),  # the per-job settings act on a schedule, they do not turn one on
    ],
)
def test_hyperflow_runs_full_attention_unless_the_request_asks_for_sol_attn(
    monkeypatch, env, sparse_from, kind, num_frames
):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow = object()
    assert _sparse_steps(pipeline, kind, num_frames, 8) == [
        sparse_from is not None and step >= sparse_from for step in range(8)
    ]


@pytest.mark.parametrize(
    ("stem", "env", "kind", "steps", "num_frames", "sol"),
    [
        ("v1tm", {}, "reference", 4, 243, True),
        ("v1tm", {}, "reference", 4, 158, True),
        ("v1tm", {}, "reference", 4, 107, True),
        ("v1tm", {}, "reference", 4, 362, False),  # 15 s
        ("v1tm", {}, "reference", 8, 243, True),
        ("v1tm", {}, "reference", 8, 362, False),  # 15 s
        ("v1tm", {}, "media-reference", 4, 243, False),  # a video or audio reference: not judged
        ("v1tm", {}, "text", 4, 243, True),
        ("v1tm", {}, "text", 4, 362, False),  # 15 s
        ("v1tm", {}, "text", 8, 243, True),
        ("v1tm", {}, "text", 8, 362, False),  # 15 s
        ("v1tm", {}, "image", 4, 243, True),
        ("v1tm", {}, "image", 4, 362, False),  # 15 s
        ("v1tm", {}, "image", 8, 243, True),
        ("v1tm", {}, "image", 8, 362, False),  # 15 s
        ("v1tm", {}, "last-frame", 4, 243, False),  # a last frame, alone or beside a first one: not judged
        ("v1tm", {"H3_SOL_ATTN": "1"}, "last-frame", 4, 243, True),
        ("v1tm", {"H3_SOL_ATTN": "1"}, "image", 8, 362, True),  # the on switch: every job and length
        ("v1tm025", {}, "reference", 4, 243, True),  # Mystic fused at 0.25: the same jobs
        ("v1tm025", {}, "reference", 4, 362, True),  # and its reference jobs up to 15 s
        ("v1tm025", {}, "reference", 8, 243, True),
        ("v1tm025", {}, "reference", 8, 362, True),
        ("v1tm025", {}, "text", 4, 243, True),
        ("v1tm025", {}, "text", 4, 362, False),  # 15 s text
        ("v1tm025", {}, "text", 8, 158, True),
        ("v1tm025", {}, "text", 8, 243, False),  # 10 s text at 8 steps: fails its 20-seed look
        ("v1tm025", {"H3_SOL_ATTN": "1"}, "text", 8, 243, True),
        ("v1tm025", {}, "image", 4, 243, True),
        ("v1tm025", {}, "image", 4, 362, False),  # 15 s start frame: judged on a t2va pipeline only
        ("v1tm025", {}, "image", 8, 243, False),  # a start frame at 8 steps: fails its 20-seed look at 6 s and 10 s
        ("v1tm025", {}, "image", 8, 158, False),
        ("v1tm025", {"H3_SOL_ATTN": "1"}, "image", 8, 243, True),
        ("v1tm025", {}, "last-frame", 4, 243, False),
        ("v1t", {}, "reference", 4, 243, False),  # Turbo: no listed job, its reference jobs at 4 steps run dddd
        ("v1t", {"H3_SOL_ATTN": "1"}, "reference", 4, 243, True),
    ],
)
def test_a_ref2va_pipeline_runs_sol_attn_by_default_only_for_its_listed_jobs(
    monkeypatch, stem, env, kind, steps, num_frames, sol
):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.task, pipeline.transformer_file = "ref2va", Path(f"/models/v1/{stem}.safetensors")
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    sparse = [
        pipeline._sol_schedule is not None
        and not pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, job=(kind, steps))
        for step in range(steps)
    ]
    assert sparse == ([False] * 3 + [True] * (steps - 3) if sol else [False] * steps)


@pytest.mark.parametrize(
    ("file", "env", "kind", "steps", "num_frames", "sol"),
    [
        ("/models/v1/v1tm025.safetensors", {}, "text", 4, 158, True),  # Mystic fused at 0.25: text at 4 steps, 6 s
        ("/models/v1/v1tm025.safetensors", {}, "text", 4, 243, False),  # 10 s at 4 steps: fails its look
        ("/models/renamed/v1tm.safetensors", {}, "text", 4, 243, False),  # the same weights under Mystic's name
        ("/models/v1/v1tm025.safetensors", {}, "text", 4, 362, False),
        ("/models/v1/v1tm025.safetensors", {"H3_SOL_ATTN": "0"}, "text", 4, 158, False),  # the off switch
        ("/models/v1/v1tm025.safetensors", {}, "text", 8, 243, True),
        ("/models/v1/v1tm025.safetensors", {}, "text", 8, 362, False),  # 8 steps: not judged at 15 s
        ("/models/v1/v1tm025.safetensors", {}, "image", 4, 243, True),
        ("/models/v1/v1tm025.safetensors", {}, "image", 4, 362, True),  # and a start frame at 4 steps, 15 s
        ("/models/v1/v1tm025.safetensors", {}, "image", 4, 379, False),
        ("/models/v1/v1tm025.safetensors", {"H3_SOL_ATTN": "0"}, "image", 4, 362, False),
        ("/models/v1/v1tm025.safetensors", {}, "image", 8, 158, False),  # 8 steps: fails its look at 6 s and 10 s
        ("/models/v1/v1tm025.safetensors", {}, "image", 8, 243, False),
        ("/models/v1/v1tm025.safetensors", {"H3_SOL_ATTN": "1"}, "image", 8, 243, True),  # the on switch
        ("/models/v1/v1tm025.safetensors", {}, "image", 8, 362, False),
        ("/models/v1/v1tm025.safetensors", {}, "last-frame", 4, 362, False),  # a last frame: not judged at 15 s
        ("/models/v1/v1tm.safetensors", {}, "text", 4, 243, True),  # the 0.75 fuse: the preset's 10 s
        ("/models/v1/v1tm.safetensors", {}, "text", 4, 362, False),  # not judged at 15 s
        ("/models/v1/v1tm.safetensors", {}, "image", 4, 362, False),
        ("/models/v1/v1tm.safetensors", {}, "image", 8, 243, True),  # and keeps the preset's 10 s at 8 steps
        ("/models/v1/v1t.safetensors", {}, "text", 4, 243, False),  # Turbo itself: dense at every length
        ("/models/v1/v1t.safetensors", {}, "image", 6, 243, False),
        ("/models/v1/v1t.safetensors", {}, "image", 8, 243, False),
        ("/models/v1/v1t.safetensors", {"H3_SOL_ATTN": "1"}, "image", 8, 243, True),  # the on switch
    ],
)
def test_a_t2va_pipeline_runs_its_listed_jobs_sparse_up_to_their_own_length(
    monkeypatch, file, env, kind, steps, num_frames, sol
):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.transformer_file = Path(file)
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    sparse = [
        pipeline._sol_schedule is not None
        and not pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, job=(kind, steps))
        for step in range(steps)
    ]
    assert sparse == ([False] * 3 + [True] * (steps - 3) if sol else [False] * steps)


@pytest.mark.parametrize("kind", ["text", "image"])
@pytest.mark.parametrize(("num_frames", "dense"), [(362, [True] * 4), (243, [True] * 3 + [False])])
def test_the_steps_a_lowres_stage_leaves_are_not_a_listed_t2va_job(monkeypatch, kind, num_frames, dense):
    """Four full-resolution steps left of an 8-step job are not the listed 4-step job: they keep the preset's 10 s."""
    pipeline = _pipeline(monkeypatch, {})
    pipeline.transformer_file = Path("/models/v1/v1tm025.safetensors")
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    assert [
        pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, job=(kind, 4), after_lowres=True)
        for step in range(4)
    ] == dense


@pytest.mark.parametrize(
    ("reference_kinds", "keyframe_anchors", "kind"),
    [
        (None, (), "text"),
        (None, ("first",), "image"),
        (None, ("last",), "last-frame"),
        (None, ("first", "last"), "last-frame"),
        (["image"], (), "reference"),
        (["image", "image"], (), "reference"),
        (["image", "video"], (), "media-reference"),
        (["video"], (), "media-reference"),
        (["audio"], (), "media-reference"),
    ],
)
def test_the_sol_default_is_keyed_by_the_job_kinds_that_were_judged(reference_kinds, keyframe_anchors, kind):
    assert sol_ref_job_kind(reference_kinds, keyframe_anchors) == kind


@pytest.mark.parametrize(
    ("file", "expected"),
    [
        ("/models/v1/v1t.safetensors", False),  # Turbo itself: a full checkpoint's pins and matmul fidelities
        ("/models/v1/v1tm.safetensors", True),
        ("/models/v1/v1tm025.safetensors", True),
        # The 50-step builds, the full-steps baseline: built as Turbo is.
        ("/models/v1/v1n.safetensors", False),
        ("/models/v1/v1nm.safetensors", False),
        ("/models/v1/v1nm025.safetensors", False),
        (None, True),
    ],
)
def test_the_turbo_file_and_the_50_step_builds_are_built_without_the_pruned_speed_defaults(monkeypatch, file, expected):
    pipeline = MagicMock(transformer_file=file and Path(file), _adaln_t_table=None)
    pipeline._read_config.return_value = {"patch_size": [1, 2, 2], "num_layers": 1}
    monkeypatch.setattr(pm, "MiniMaxH3Transformer3DModel", lambda **kwargs: kwargs)
    assert MiniMaxH3Pipeline._build_transformer(pipeline)["pruned_speed_defaults"] is expected


def _sparse_steps(pipeline, kind, num_frames, steps):
    """Which of the `steps` forwards of a job run sparse under the schedule the pipeline's settings ask for."""
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    return [
        pipeline._sol_schedule is not None
        and not pipeline._is_sol_dense_step(
            step, num_latent_frames=latent_frames, job=(kind, steps), dense_steps=pipeline._sol_job_dense_steps()
        )
        for step in range(steps)
    ]


def _pipeline(monkeypatch, env, cls=MiniMaxH3Pipeline):
    """A pipeline without `__init__`, holding only what the Sol-Attn hookup reads, under `env`. The files it names
    do not exist: the served Mystic file has the weights the defaults were judged on, every other file has others."""
    for name in _SOL_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    digests = {
        "/models/v1/v1t.safetensors": EROS_MAX_V1_TURBO,
        "/models/v1/v1tm.safetensors": EROS_MAX_V1_TURBO_MYSTIC,
        "/models/v1/v1tm025.safetensors": EROS_MAX_V1_TURBO_MYSTIC_025,
        "/models/renamed/v1tm.safetensors": EROS_MAX_V1_TURBO_MYSTIC_025,
    }
    monkeypatch.setattr(pm, "safetensors_header_digest", lambda path: digests.get(str(path), "other weights"))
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
    pipeline.transformer_file, pipeline._warming = Path("/models/v1/v1tm.safetensors"), warming
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    assert [pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames) for step in range(8)] == dense


def test_a_new_prompt_length_keeps_the_denoise_traces(monkeypatch):
    pipeline = _pipeline(monkeypatch, {"H3_SOL_ATTN": "1"})
    pipeline.sp_factor, pipeline._buckets, pipeline._request_state = 1, {}, SimpleNamespace(warm=True)
    pipeline._sol_key, pipeline._log, releases = None, lambda message: None, []
    pipeline._release_denoise_traces = lambda: releases.append(1)
    transformer = SimpleNamespace(set_sol_request=lambda sol, **schedule: None)
    pipeline._set_sol_attention(transformer, 8, 4096, 512)  # the first request brings the schedule: one release
    pipeline._set_sol_attention(transformer, 8, 4128, 544)  # a longer prompt under it: the traces stay
    assert len(releases) == 1


@pytest.mark.parametrize("task", ["t2va", "ref2va"])
@pytest.mark.parametrize(("kind", "num_frames"), [("text", 243), ("image", 158), ("text", 158), ("image", 243)])
@pytest.mark.parametrize("env", [{"H3_SOL_ATTN": "1"}, {}])
def test_a_dense_job_runs_every_step_dense_under_the_schedule_in_force(monkeypatch, task, kind, num_frames, env):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.task, pipeline.transformer_file = task, Path("/models/v1/v1tm025.safetensors")
    schedule = pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)

    def dense():
        return [pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, job=(kind, 8)) for step in range(8)]

    if env:  # the on switch runs this job sparse after its dense steps
        assert dense() == [True] * 3 + [False] * 5
    monkeypatch.setenv(SOL_DENSE_JOB_ENV, "1")
    assert schedule is not None and pipeline._requested_sol_schedule() == schedule
    assert dense() == [True] * 8


@pytest.mark.parametrize("value", ["0", "", "true", "yes"])
@pytest.mark.parametrize("task", ["t2va", "ref2va"])
@pytest.mark.parametrize(("kind", "num_frames"), [("text", 158), ("text", 243), ("image", 243), ("reference", 362)])
def test_a_dense_job_flag_other_than_1_changes_nothing(monkeypatch, value, task, kind, num_frames):
    pipeline = _pipeline(monkeypatch, {})
    pipeline.task, pipeline.transformer_file = task, Path("/models/v1/v1tm025.safetensors")
    latent_frames = video_latent_num_frames(num_frames)

    def steps():
        pipeline._sol_schedule = pipeline._requested_sol_schedule()
        dense = [pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, job=(kind, 8)) for step in range(8)]
        return pipeline._sol_schedule, dense

    unset = steps()
    monkeypatch.setenv(SOL_DENSE_JOB_ENV, value)
    assert steps() == unset


@pytest.mark.parametrize(
    ("file", "env", "request_kwargs", "dense"),
    [
        ("v1tm025", {"H3_SOL_ATTN": "1"}, {}, [True] + [False] * 7),
        ("v1tm025", {"H3_SOL_ATTN": "1", SOL_DENSE_JOB_ENV: "1"}, {}, [True] * 8),  # a dense job
        ("v1tm025", {"H3_SOL_ATTN": "1"}, {"first_stage": True}, [True] * 8),  # a low-res first stage
        ("v1tm025", {}, {"job": ("image", 8)}, [True] * 8),  # a job the default runs dense at every length
        ("v1tm", {}, {"num_latent_frames": video_latent_num_frames(362)}, [True] * 8),  # a clip over its length
        ("v1t", {"H3_SOL_ATTN": "0"}, {}, [False] * 8),  # dense ring attention: no schedule to count in
        ("v1t", {}, {}, [False] * 8),  # Turbo itself with no switch set: the same
    ],
)
def test_a_jobs_dense_step_count_adds_no_sparse_step_to_a_job_that_runs_dense(
    monkeypatch, file, env, request_kwargs, dense
):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.transformer_file = Path(f"/models/v1/{file}.safetensors")
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    request = {"num_latent_frames": video_latent_num_frames(243), **request_kwargs}
    assert [pipeline._is_sol_dense_step(step, dense_steps=1, **request) for step in range(8)] == dense


def test_a_dense_job_keeps_the_warm_up_schedule(monkeypatch):
    """Warm-up captures the sparse trace and the dense one whatever the request's flag says."""
    pipeline = _pipeline(monkeypatch, {"H3_SOL_ATTN": "1", SOL_DENSE_JOB_ENV: "1"})
    pipeline.transformer_file, pipeline._warming = Path("/models/v1/v1tm025.safetensors"), True
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(243)
    assert [pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames) for step in range(8)] == [True] + [
        False
    ] * 7


def test_a_dense_job_between_sol_jobs_keeps_the_schedule_and_the_denoise_traces(monkeypatch):
    pipeline = _pipeline(monkeypatch, {"H3_SOL_ATTN": "1"})
    pipeline.transformer_file = Path("/models/v1/v1tm025.safetensors")
    buckets = {8: SimpleNamespace(warm=True)}
    pipeline.sp_factor, pipeline._buckets, pipeline._request_state = 1, buckets, SimpleNamespace(warm=True)
    pipeline._sol_key, pipeline._log, releases, requests = None, lambda message: None, [], []
    pipeline._release_denoise_traces = lambda: releases.append(1)
    transformer = SimpleNamespace(set_sol_request=lambda sol, **schedule: requests.append((sol, schedule)))
    pipeline._set_sol_attention(transformer, 8, 4096, 512)  # the warm worker's schedule: one release
    schedule = pipeline._sol_schedule
    buckets[8].warm = pipeline._request_state.warm = True  # as its warm-up leaves them
    for flag in ("1", None, "1", None):
        if flag is None:
            monkeypatch.delenv(SOL_DENSE_JOB_ENV, raising=False)
        else:
            monkeypatch.setenv(SOL_DENSE_JOB_ENV, flag)
        pipeline._set_sol_attention(transformer, 8, 4096, 512)
        assert pipeline._sol_schedule == schedule
        assert buckets[8].warm and pipeline._request_state.warm
    assert len(releases) == 1
    assert {sol for sol, _ in requests} == {(8, 4096, 512)}  # each request kept the rung's Sol request


# HyperFlow Flash's measured arms: one dense forward, then Sol-Attn on every block.
_FLASH_ARM = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.25", "H3_SOL_DENSE_STEPS": "1", "H3_SOL_DENSE_LAYERS": "0"}


@pytest.mark.parametrize(
    ("env", "sparse"),
    [
        ({}, [False, True, True, True, True, True]),  # neither key: every forward after the schedule's dense one
        ({SOL_SPARSE_STEPS_JOB_ENV: "2-4"}, [False, True, True, True, False, False]),  # forwards 5 and 6 dense again
        ({SOL_SPARSE_STEPS_ENV: "2-3"}, [False, True, True, False, False, False]),  # the worker's key: 4 to 6 dense
        ({SOL_SPARSE_STEPS_ENV: "2-3", SOL_SPARSE_STEPS_JOB_ENV: "2-4"}, [False, True, True, True, False, False]),
        ({SOL_SPARSE_STEPS_JOB_ENV: "1-9"}, [False, True, True, True, True, True]),  # no dense forward turns sparse
        # an empty value is an unset key
        ({SOL_SPARSE_STEPS_ENV: "2-3", SOL_SPARSE_STEPS_JOB_ENV: ""}, [False, True, True, False, False, False]),
        ({SOL_SPARSE_STEPS_ENV: ""}, [False, True, True, True, True, True]),
    ],
)
def test_only_the_named_forwards_run_sparse(monkeypatch, env, sparse):
    pipeline = _pipeline(monkeypatch, {**_FLASH_ARM, **env})
    assert _sparse_steps(pipeline, "text", 243, 6) == sparse
    assert pipeline._sol_schedule == SolSchedule(tau=1.25, dense_steps=1, dense_layers=0)  # the keys are not in it


@pytest.mark.parametrize("name", [SOL_SPARSE_STEPS_ENV, SOL_SPARSE_STEPS_JOB_ENV])
@pytest.mark.parametrize("value", ["3", "4-2", "0-3", "2-", "-4", "2-4-6", "two-four"])
def test_a_bad_sparse_forwards_value_is_refused(monkeypatch, expect_error, name, value):
    pipeline = _pipeline(monkeypatch, {**_FLASH_ARM, name: value})
    with expect_error(ValueError, f"{name}=.*expected <first>-<last>"):
        _sparse_steps(pipeline, "text", 243, 6)


def _dense_blocks(monkeypatch, value, blocks=49):
    """The blocks of a `blocks`-block transformer that a Flash arm under `H3_SOL_DENSE_BLOCKS=value` leaves dense."""
    pipeline = _pipeline(monkeypatch, _FLASH_ARM if value is None else {**_FLASH_ARM, SOL_DENSE_BLOCKS_ENV: value})
    pipeline.sp_factor, pipeline._buckets, pipeline._request_state = 1, {}, SimpleNamespace(warm=False)
    pipeline._sol_key, pipeline._log, pipeline._release_denoise_traces = None, lambda message: None, lambda: None
    requests = {}
    transformer = SimpleNamespace(_sol_route_constants=lambda request: None)
    transformer.transformer_blocks = [
        SimpleNamespace(
            attn=SimpleNamespace(set_sol_request=lambda request, index=index, **_: requests.update({index: request}))
        )
        for index in range(blocks)
    ]
    transformer.set_sol_request = partial(MiniMaxH3Transformer3DModel.set_sol_request, transformer)
    pipeline._set_sol_attention(transformer, 8, 4096, 512)
    assert pipeline._sol_schedule.dense_blocks == tuple(i for i in range(blocks) if requests[i] is None)
    return pipeline._sol_schedule.dense_blocks


def test_only_the_named_blocks_stay_dense(monkeypatch, expect_error):
    assert _dense_blocks(monkeypatch, None) == _dense_blocks(monkeypatch, "") == ()  # unset or empty: none
    assert _dense_blocks(monkeypatch, "48,0,1,2,3,45,46,47") == (0, 1, 2, 3, 45, 46, 47, 48)
    with expect_error(ValueError, "dense blocks .*49.*this transformer runs 49"):
        _dense_blocks(monkeypatch, "0,49")


@pytest.mark.parametrize("value", ["0,", "1-3", "-1", "0, 1", "first"])
def test_a_bad_dense_blocks_value_is_refused(monkeypatch, expect_error, value):
    with expect_error(ValueError, f"{SOL_DENSE_BLOCKS_ENV}=.*expected block indices"):
        _dense_blocks(monkeypatch, value)


def _sink(monkeypatch, value, hyperflow):
    """The sink the route gets of a 512-row prefix under `H3_SOL_SINKS=value`, on HyperFlow's preset or (None) the
    plain schedule."""
    env = {"H3_SOL_ATTN": "1"} if value is None else {"H3_SOL_ATTN": "1", SOL_SINKS_ENV: value}
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path = hyperflow, Path("/adapters/other.safetensors")
    pipeline.sp_factor, pipeline._buckets, pipeline._request_state = 1, {}, SimpleNamespace(warm=False)
    pipeline._sol_key, pipeline._log, pipeline._release_denoise_traces = None, lambda message: None, lambda: None
    requests = []
    transformer = SimpleNamespace(set_sol_request=lambda request, **_: requests.append(request))
    pipeline._set_sol_attention(transformer, 8, 4096, 512)
    return requests[0][2]


@pytest.mark.parametrize(("hyperflow", "preset"), [(object(), 0), (None, 512)])  # HyperFlow's preset has no sinks
def test_the_sinks_key_overrides_the_presets_value(monkeypatch, expect_error, hyperflow, preset):
    assert _sink(monkeypatch, None, hyperflow) == _sink(monkeypatch, "", hyperflow) == preset  # unset or empty
    assert (_sink(monkeypatch, "0", hyperflow), _sink(monkeypatch, "1", hyperflow)) == (0, 512)
    for value in ("2", "true", " 1"):
        with expect_error(ValueError, f"{SOL_SINKS_ENV}=.*expected 0 or 1"):
            _sink(monkeypatch, value, hyperflow)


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
