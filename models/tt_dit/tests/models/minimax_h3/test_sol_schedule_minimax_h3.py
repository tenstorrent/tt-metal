# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Sol-Attn schedule (which denoise steps and blocks stay dense) and the per-request route constants. Host only,
no device."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from ....models.transformers.minimax_h3.sol_prepass import SolGeometry, build_route_constants, route_factors
from ....pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from ....pipelines.minimax_h3 import policy
from ....pipelines.minimax_h3.packing import video_latent_num_frames
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from ....pipelines.minimax_h3.policy import (
    EROS_MAX_V1_TURBO,
    EROS_MAX_V1_TURBO_MYSTIC,
    EROS_MAX_V1_TURBO_MYSTIC_025,
    SOL_DENSE_JOB_ENV,
    SOL_DENSE_STEPS_JOB_ENV,
    SolSchedule,
    sol_ref_job_kind,
)

_SOL_ENV = (
    "H3_SOL_ATTN",
    "H3_SOL_TAU",
    "H3_SOL_DENSE_STEPS",
    "H3_SOL_POOLED",
    SOL_DENSE_JOB_ENV,
    SOL_DENSE_STEPS_JOB_ENV,
)
_SDPA_FLAG = "MINIMAX_H3_SDPA_MM_FIDELITY"


_EROS = SolSchedule(tau=1.13, dense_steps=3, dense_layers=0, sinks=True)  # the 10Eros-Max card and a third dense step
_EROS_DEFAULT = replace(_EROS, max_frames=243)  # with no switch set: clips up to 10 s
_HF = SolSchedule(tau=1.0, dense_steps=3, dense_layers=2, sinks=False)  # NVIDIA's recipe and a third dense step


@pytest.mark.parametrize(
    ("file", "task", "env", "expected"),
    [
        ("/models/v1/v1t.safetensors", "t2va", {}, _EROS_DEFAULT),
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_TAU": "1.2"}, replace(_EROS_DEFAULT, tau=1.2)),
        ("/models/v1/v1t.safetensors", "t2va", {"H3_SOL_ATTN": "0"}, None),  # the off switch
        ("/models/v1/v1tm.safetensors", "t2va", {}, _EROS_DEFAULT),  # Mystic
        ("/models/v1/v1tm.safetensors", "t2va", {"H3_SOL_ATTN": "1"}, _EROS),
        ("/models/v1/v1t.safetensors", "ref2va", {}, _EROS_DEFAULT),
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
def test_the_10eros_max_turbo_file_runs_sol_attn_by_default(monkeypatch, file, task, env, expected):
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


@pytest.fixture
def lightx2v_listed(monkeypatch):
    """The fl2v adapter listed in the default tables, as it was until its still backgrounds failed against tt-metal
    main: what a preset that passes its checks gets."""
    monkeypatch.setitem(policy.SOL_DEFAULT_ON, "lightx2v", 243)
    monkeypatch.setitem(policy.SOL_ONE_DENSE_STEP_IMAGE, "lightx2v", (158, 243))
    monkeypatch.setitem(policy.RING_MATMUL_LOFI_IMAGE, "lightx2v", (158, 243))
    monkeypatch.setitem(policy.RING_MATMUL_LOFI_TEXT, "lightx2v", (243,))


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
def test_lightx2v_runs_full_attention_at_hifi2_unless_the_request_asks_for_sol_attn(
    monkeypatch, env, sparse_from, lora, task, kind, num_frames
):
    monkeypatch.delenv(_SDPA_FLAG, raising=False)
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path, pipeline.task = None, Path(lora), task
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    sparse = [
        pipeline._sol_schedule is not None
        and not pipeline._is_sol_dense_step(
            step,
            num_latent_frames=latent_frames,
            keyframes=kind in ("image", "last-frame"),
            job=(kind, 4),
            dense_steps=pipeline._sol_job_dense_steps(),
        )
        for step in range(4)
    ]
    assert sparse == [sparse_from is not None and step >= sparse_from for step in range(4)]
    # The ring matmuls stay at HiFi2 with Sol-Attn too, so the warm-up has no LoFi program to compile.
    assert not pipeline._ring_matmul_lofi(kind, latent_frames)
    assert pipeline.ring_lofi_image_requests() == []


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
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    sparse = [
        pipeline._sol_schedule is not None
        and not pipeline._is_sol_dense_step(
            step,
            num_latent_frames=latent_frames,
            keyframes=kind != "text",
            job=(kind, 8),
            dense_steps=pipeline._sol_job_dense_steps(),
        )
        for step in range(8)
    ]
    assert sparse == [sparse_from is not None and step >= sparse_from for step in range(8)]


@pytest.mark.parametrize(
    ("env", "num_frames", "keyframes", "dense_steps"),
    [
        ({}, 158, True, 1),  # a 6 s image job
        ({}, 158, False, 2),  # a 6 s text job
        ({}, 243, True, 1),  # a 10 s image job
        ({}, 243, False, 2),  # a 10 s text job
        ({}, 124, True, 2),  # a length that was not checked
        ({"H3_SOL_DENSE_STEPS": "2"}, 158, True, 2),  # the switch wins
        ({"H3_SOL_DENSE_STEPS": "0"}, 158, True, 0),
        ({"H3_SOL_ATTN": "1"}, 158, True, 2),
    ],
)
def test_image_jobs_of_a_listed_preset_keep_one_dense_step_by_default(
    monkeypatch, lightx2v_listed, env, num_frames, keyframes, dense_steps
):
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path = None, Path(_LIGHTX2V)
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    assert [
        pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=keyframes) for step in range(4)
    ] == [step < dense_steps for step in range(4)]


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
        ("v1t", {}, "reference", 4, 243, True),  # Turbo
        ("v1t", {}, "reference", 4, 362, False),
        ("v1t", {}, "reference", 8, 243, False),
        ("v1t", {}, "text", 4, 243, False),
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
        and not pipeline._is_sol_dense_step(
            step, num_latent_frames=latent_frames, keyframes=kind != "text", job=(kind, steps)
        )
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
        ("/models/v1/v1t.safetensors", {}, "text", 4, 243, True),  # Turbo
        ("/models/v1/v1t.safetensors", {}, "text", 4, 362, False),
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
        and not pipeline._is_sol_dense_step(
            step, num_latent_frames=latent_frames, keyframes=kind != "text", job=(kind, steps)
        )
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
        pipeline._is_sol_dense_step(
            step, num_latent_frames=latent_frames, keyframes=kind != "text", job=(kind, 4), after_lowres=True
        )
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
    ("env", "lora", "task", "job_kind", "num_frames", "lofi"),
    [
        ({}, _LIGHTX2V, "t2va", "image", 158, True),  # a 6 s image job
        ({}, _LIGHTX2V, "t2va", "image", 243, True),  # a 10 s start-frame job
        ({}, _LIGHTX2V, "t2va", "last-frame", 243, True),  # a 10 s first-and-last-frame job
        ({}, _LIGHTX2V, "t2va", "text", 243, True),  # a 10 s text job
        ({}, _LIGHTX2V, "t2va", "text", 158, False),  # 6 s text jobs are not settled
        ({}, _LIGHTX2V, "t2va", "reference", 243, False),
        ({}, _LIGHTX2V, "t2va", "media-reference", 243, False),
        ({}, _LIGHTX2V, "t2va", "image", 124, False),  # a length that was not checked
        ({_SDPA_FLAG: "hifi2"}, _LIGHTX2V, "t2va", "image", 243, False),  # the switch decides every job
        ({_SDPA_FLAG: "hifi2"}, _LIGHTX2V, "t2va", "text", 243, False),
        ({_SDPA_FLAG: "lofi"}, _LIGHTX2V, "t2va", "text", 243, False),  # (the attention is then built at LoFi)
        ({_SDPA_FLAG: ""}, _LIGHTX2V, "t2va", "image", 243, True),  # empty is unset, as the attention reads it
        ({"H3_SOL_ATTN": "0"}, _LIGHTX2V, "t2va", "image", 243, False),  # checked with Sol-Attn only
        ({}, _LIGHTX2V_REF, "ref2va", "image", 243, False),  # the other models keep their fidelity
        ({}, _LIGHTX2V_REF, "ref2va", "text", 243, False),
        ({}, "/adapters/other.safetensors", "t2va", "image", 243, False),
        ({}, None, "t2va", "image", 158, False),  # HyperFlow
    ],
)
def test_image_and_10s_text_jobs_of_a_listed_preset_run_the_ring_matmuls_at_lofi_by_default(
    monkeypatch, lightx2v_listed, env, lora, task, job_kind, num_frames, lofi
):
    monkeypatch.delenv(_SDPA_FLAG, raising=False)
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.task = task
    pipeline.hyperflow, pipeline.lora_path = (None, Path(lora)) if lora else (object(), Path("/adapters/other"))
    assert pipeline._ring_matmul_lofi(job_kind, video_latent_num_frames(num_frames)) == lofi


@pytest.mark.parametrize(
    ("env", "lora", "lengths"),
    [({}, _LIGHTX2V, [158, 243]), ({_SDPA_FLAG: "hifi2"}, _LIGHTX2V, []), ({}, "/adapters/other.safetensors", [])],
)
def test_the_warm_up_runs_both_image_job_kinds_of_each_lofi_length(monkeypatch, lightx2v_listed, env, lora, lengths):
    monkeypatch.delenv(_SDPA_FLAG, raising=False)
    pipeline = _pipeline(monkeypatch, env, MiniMaxH3TurboPipeline)
    pipeline.hyperflow, pipeline.lora_path = None, Path(lora)
    requests = pipeline.ring_lofi_image_requests()
    # A start-frame request, then a first-and-last-frame one, of each length.
    assert [(request["num_frames"], request["last_image"] is not None) for request in requests] == [
        (frames, last) for frames in lengths for last in (False, True)
    ]
    assert all(request["image"].size == (1344, 768) for request in requests)
    assert all(request["image"].size == (768, 768) for request in pipeline.ring_lofi_image_requests((1, 1)))


def test_a_lofi_text_length_has_a_start_frame_warm_request():
    """A text job shares its rung, and so its LoFi programs, with the start-frame job of its length."""
    for preset, lengths in pm.RING_MATMUL_LOFI_TEXT.items():
        assert set(lengths) <= set(pm.RING_MATMUL_LOFI_IMAGE[preset])


def test_10eros_max_keeps_its_own_ring_matmul_fidelity(monkeypatch):
    monkeypatch.delenv(_SDPA_FLAG, raising=False)
    pipeline = _pipeline(monkeypatch, {})
    pipeline.transformer_file = Path("/models/v1/v1t.safetensors")
    assert pipeline._requested_sol_schedule() == _EROS_DEFAULT
    assert not pipeline._ring_matmul_lofi("image", video_latent_num_frames(243))
    assert pipeline.ring_lofi_image_requests() == []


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
    pipeline.transformer_file, pipeline._warming = Path("/models/v1/v1t.safetensors"), warming
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(num_frames)
    assert [
        pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=True) for step in range(8)
    ] == dense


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
        return [
            pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=kind != "text", job=(kind, 8))
            for step in range(8)
        ]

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
        dense = [
            pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=kind != "text", job=(kind, 8))
            for step in range(8)
        ]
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
        ("v1t", {}, {"num_latent_frames": video_latent_num_frames(362)}, [True] * 8),  # a clip over its length
        ("v1t", {"H3_SOL_ATTN": "0"}, {}, [False] * 8),  # dense ring attention: no schedule to count in
    ],
)
def test_a_jobs_dense_step_count_adds_no_sparse_step_to_a_job_that_runs_dense(
    monkeypatch, file, env, request_kwargs, dense
):
    pipeline = _pipeline(monkeypatch, env)
    pipeline.transformer_file = Path(f"/models/v1/{file}.safetensors")
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    request = {"num_latent_frames": video_latent_num_frames(243), "keyframes": True, **request_kwargs}
    assert [pipeline._is_sol_dense_step(step, dense_steps=1, **request) for step in range(8)] == dense


def test_a_dense_job_keeps_the_warm_up_schedule(monkeypatch):
    """Warm-up captures the sparse trace and the dense one whatever the request's flag says."""
    pipeline = _pipeline(monkeypatch, {"H3_SOL_ATTN": "1", SOL_DENSE_JOB_ENV: "1"})
    pipeline.transformer_file, pipeline._warming = Path("/models/v1/v1tm025.safetensors"), True
    pipeline._sol_schedule = pipeline._requested_sol_schedule()
    latent_frames = video_latent_num_frames(243)
    assert [
        pipeline._is_sol_dense_step(step, num_latent_frames=latent_frames, keyframes=False) for step in range(8)
    ] == [True] + [False] * 7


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
