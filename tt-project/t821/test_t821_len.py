# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t821 device driver for task #822 (from t828's; copied into the source tree for one broker job, removed after;
never committed to the code branch). Sulphur's settings: task t2va, yuv420, 1344x768, 243 frames.

T821_MODE=len: LightX2V Turbo, image job (first and last frame), 5 schedule points, as a Sol-on worker starts:
H3_SOL_ATTN=1 at create, warm-up of the 243-frame rung alone (82688; the audio-trace and prompt-encoder warm-ups
are left out), then six gens with two prompt lengths in that rung (P1, P1, P2, P2, P1, P2), then H3_SOL_ATTN=0
and two dense gens (the second is written, for the bit-identity compare). The same file runs on the tree before
#822 (T821_EXPECT=before: record only) and after it (T821_EXPECT=after: assert what #822 claims).
T821_MODE=preset: 10Eros-Max v1.0 (H3_TRANSFORMER_FILE), text job, 9 points, H3_SOL_ATTN=1 with
H3_SOL_PRESET=10eros-max: a cold and a timed gen; the timed clip is written. T821_MODE=presethf: the same on
HyperFlow with H3_SOL_ATTN=1 alone (the adapter names the preset).
Every unit is a line of T821_OUT/results.jsonl, written as it ends.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

MODE = os.environ["T821_MODE"]
EXPECT = os.environ.get("T821_EXPECT", "before")
# Mode lentr: the len run with the denoise traced and a trace region (4x8 serving runs untraced): it sizes the two
# run_blocks traces a rung holds with Sol on.
TRACE = MODE == "lentr"
MESH = GALAXY_MESHES[0]
if TRACE:
    MESH = pytest.param(MESH.values[0], {**MESH.values[1], "trace_region_size": 640 << 20}, id=MESH.id, marks=MESH.marks)
DEADLINE = float(os.environ["T821_DEADLINE"])  # epoch: no gen starts that would run past it
OUT = Path(os.environ["T821_OUT"])
KEYS = Path("/home/smarton/fasth3/data/t772")
RUNG, FRAMES = 82688, 243
LORA = "/home/smarton/models/lightx2v-h3-turbo/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors"
P1 = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
P2 = (
    P1 + ". Snow crystals drift through the air and glitter in the low sun, the fox's ears twitch, its paws leave "
    "a line of small prints, and far behind it a thin mist rises between the dark trunks of the pines"
)
COUNT = {"captures": 0, "releases": 0}
FLAGS: list[bool] = []


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _rec(**row):
    with open(OUT / "results.jsonl", "a") as handle:
        handle.write(json.dumps(row) + "\n")
    logger.info(f"t821 {json.dumps(row)}")


def _digest(*parts) -> str:
    digest = hashlib.sha256()
    for part in parts:
        if isinstance(part, torch.Tensor):
            part = part.detach().cpu()
            part = (part.float() if part.is_floating_point() else part).numpy()
        part = np.ascontiguousarray(part)
        digest.update(f"{part.dtype}{part.shape}".encode())
        digest.update(part.tobytes())
    return digest.hexdigest()[:16]


def _count(name):
    """Count every call of ttnn.<name>: the tracer reaches both through the module attribute."""
    inner = getattr(ttnn, name)
    key = "captures" if name == "begin_trace_capture" else "releases"

    def counted(*args, **kwargs):
        COUNT[key] += 1
        return inner(*args, **kwargs)

    setattr(ttnn, name, counted)


def _record_dense_flags():
    inner = MiniMaxH3Transformer3DModel.set_sol_dense_step

    def recorded(self, dense):
        FLAGS.append(bool(dense))
        return inner(self, dense)

    MiniMaxH3Transformer3DModel.set_sol_dense_step = recorded


def _tracers(pipeline) -> dict:
    """run_blocks' tracers: {trace key: [tracer id, captured, capture count]}."""
    transformer = pipeline._transformer
    keyed = type(transformer).run_blocks._tracers_keyed.get(transformer, {})
    return {str(key): [id(t) % 100000, bool(t.trace_captured), int(t.capture_count)] for key, t in keyed.items()}


def _trace_region(mesh_device) -> dict:
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
    names = ("num_banks", "total_bytes_per_bank", "total_bytes_allocated_per_bank", "total_bytes_free_per_bank")
    return {name: int(getattr(view, name)) for name in names if hasattr(view, name)}


def _state(pipeline, mesh_device) -> dict:
    return {
        "tracers": _tracers(pipeline),
        "trace_region": _trace_region(mesh_device),
        "programs": mesh_device.num_program_cache_entries(),
        "sol_key": repr(pipeline._sol_key),
        "sol_schedule": repr(pipeline._sol_schedule),
    }


def _gen(pipeline, mesh_device, label, prompt, steps, *, keys, estimate, stem=None):
    if time.time() + estimate > DEADLINE:
        raise _OutOfTime(label)
    marks = []

    def on_event(event):
        if type(event).__name__ == "DenoiseStep":
            marks.append(time.perf_counter())

    before = dict(COUNT), mesh_device.num_program_cache_entries(), _tracers(pipeline)
    del FLAGS[:]
    t = time.perf_counter()
    out = pipeline(
        prompt, seed=0, num_frames=FRAMES, height=768, width=1344, num_inference_steps=steps, on_event=on_event, **keys
    )
    wall = time.perf_counter() - t
    tracers = _tracers(pipeline)
    row = {
        "kind": "gen",
        "label": label,
        "sol": os.environ.get("H3_SOL_ATTN"),
        "wall_s": round(wall, 3),
        "to_step1_s": round(marks[0] - t, 3) if marks else None,
        "step_ms": [round((b - a) * 1000, 1) for a, b in zip(marks, marks[1:])],
        "after_denoise_s": round(t + wall - marks[-1], 3) if marks else None,
        "dense_flags": list(FLAGS),
        "new_programs": mesh_device.num_program_cache_entries() - before[1],
        "misses": dict(pipeline.last_program_cache_misses),
        "captures": COUNT["captures"] - before[0]["captures"],
        "releases": COUNT["releases"] - before[0]["releases"],
        "tracers_changed": tracers != before[2],
        "tracers": tracers,
        "sol_key": repr(pipeline._sol_key),
        "digest": _digest(out.video, out.audio[0]),
    }
    if stem:
        export_video_audio_yuv(
            out.video, str(OUT / f"{stem}.mp4"), fps=out.fps, audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate)
        )
        np.save(OUT / f"{stem}.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
    _rec(**row)
    return row


def _create(cls, mesh_device, **extra):
    t = time.perf_counter()
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    _rec(kind="load", load_s=round(time.perf_counter() - t, 1), cls=cls.__name__)
    return pipeline


def _len(mesh_device):
    os.environ["H3_SOL_ATTN"] = "1"
    pipeline = _create(
        MiniMaxH3TurboPipeline,
        mesh_device,
        lora_path=LORA,
        lora_strength=1.0,
        video_shift=6.0,
        audio_shift=None,
        **({"trace_denoise": True} if TRACE else {}),
    )
    keys = {n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))}
    request = dict(**keys, references=None, num_frames=FRAMES, height=768, width=1344, aspect_ratio=(16, 9))

    # Warm-up as a Sol-on worker runs it, for the 243-frame rung alone.
    saved = pipeline.bucket_ladder, pipeline.trace_audio, pipeline._warm_prompt_encoder
    pipeline.bucket_ladder, pipeline.trace_audio, pipeline._warm_prompt_encoder = (RUNG,), False, lambda: None
    before = dict(COUNT)
    t = time.perf_counter()
    try:
        pipeline.warmup(**request, rung_requests={RUNG: request})
    finally:
        pipeline.bucket_ladder, pipeline.trace_audio, pipeline._warm_prompt_encoder = saved
    warm = {
        "kind": "warmup",
        "wall_s": round(time.perf_counter() - t, 1),
        "dense_flags": list(FLAGS),
        "captures": COUNT["captures"] - before["captures"],
        "releases": COUNT["releases"] - before["releases"],
        **_state(pipeline, mesh_device),
    }
    _rec(**warm)

    rows = []
    for label, prompt in (("p1_first", P1), ("p1_again", P1), ("p2_first", P2), ("p2_again", P2), ("p1_back", P1), ("p2_back", P2)):
        rows.append(_gen(pipeline, mesh_device, label, prompt, 5, keys=keys, estimate=75))
    _rec(kind="state", at="after sol gens", **_state(pipeline, mesh_device))

    os.environ["H3_SOL_ATTN"] = "0"
    _gen(pipeline, mesh_device, "dense_cold", P1, 5, keys=keys, estimate=45)
    _gen(pipeline, mesh_device, "dense", P1, 5, keys=keys, estimate=25, stem="dense_fl2v_s0")

    if EXPECT != "after":
        return
    problems = []
    if not (True in warm["dense_flags"] and False in warm["dense_flags"]):
        problems.append(f"warm-up ran no dense or no sparse step: {warm['dense_flags']}")
    captured = [key for key, t in warm["tracers"].items() if key.startswith(f"({RUNG},") and t[1]]
    if TRACE and len(captured) != 2:
        problems.append(f"warm-up left {len(captured)} captured run_blocks traces for rung {RUNG}: {warm['tracers']}")
    for row in rows:
        if row["dense_flags"] != [True, True, False, False]:
            problems.append(f"{row['label']}: dense flags {row['dense_flags']}")
        # p1_first is the worker's first request: it may still compile what this one-rung warm-up skipped.
        if row["label"] != "p1_first" and (row["misses"].get("denoising") or row["tracers_changed"]):
            problems.append(f"{row['label']}: denoise compiled or recaptured ({row['misses']}, {row['tracers']})")
        # A prompt's first gen may still compile and capture outside the denoise (decode, prompt encoder).
        if not row["label"].endswith("_first") and (row["captures"] or row["releases"] or row["new_programs"]):
            problems.append(f"{row['label']}: {row['captures']} captures, {row['releases']} releases, {row['new_programs']} programs")
    for group in ("p1", "p2"):
        digests = {row["digest"] for row in rows if row["label"].startswith(group)}
        if len(digests) != 1:
            problems.append(f"{group} gens differ: {sorted(digests)}")
    assert not problems, problems


def _preset(mesh_device):
    """One clip on the preset alone: 10Eros-Max is named by H3_SOL_PRESET, HyperFlow by its adapter."""
    os.environ["H3_SOL_ATTN"] = "1"
    if MODE == "presethf":
        hf = dict(lora_path=str(Path(LORA).parent / "minimax_h3_hyperflow_8step_v1.0.safetensors"), lora_strength=1.0)
        pipeline, want = _create(MiniMaxH3TurboPipeline, mesh_device, **hf, video_shift=12.0, audio_shift=3.0), "sinks=False"
    else:
        os.environ["H3_SOL_PRESET"] = "10eros-max"
        pipeline, want = _create(MiniMaxH3Pipeline, mesh_device), "tau=1.13"
    _gen(pipeline, mesh_device, "preset_cold", P1, 9, keys={}, estimate=70)
    row = _gen(pipeline, mesh_device, "preset", P1, 9, keys={}, estimate=30, stem="preset_t2v_s0")
    _rec(kind="state", at="after preset gens", **_state(pipeline, mesh_device))
    assert want in repr(pipeline._sol_schedule), repr(pipeline._sol_schedule)
    assert row["dense_flags"] == [True, True] + [False] * 6, row["dense_flags"]


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), [MESH], indirect=["mesh_device", "device_params"])
def test_t821(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    _count("begin_trace_capture")
    _count("release_trace")
    _record_dense_flags()
    try:
        (_len if MODE in ("len", "lentr") else _preset)(mesh_device)
    except _OutOfTime as stop:
        _rec(kind="out_of_time", at=str(stop))
        pytest.fail(f"out of time before {stop}")
