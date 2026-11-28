# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t884 device driver (from t875's; copied into the job's tree snapshot, never committed to the code branch).

One H3 model, one clip length, one model load (task t2va, yuv420, warmup off, 1344x768, dense: no Sol switch).
Three arms, each a block (fasth3_ab.plan: one untimed clip before each, two at the start of the process):
  default   neither MINIMAX_H3_LOWRES_STEPS nor MINIMAX_H3_LOWRES_SCALE set: the pipeline's table decides
  off       MINIMAX_H3_LOWRES_STEPS=0
  explicit  MINIMAX_H3_LOWRES_STEPS=2 MINIMAX_H3_LOWRES_SCALE=2/3: the setting #832 judged
Every clip is timed as the standard perf test times it (test_performance_minimax_h3.py: BenchmarkProfiler through
profiler_event_callback, then log_pipeline_perf), and its raw video and audio are hashed: default equal to
explicit on the same seed is the proof that the table runs the judged setting. Timed clips are exported.

A cell's files go to T884_ROOT/<T884_CELL>/; its `done` file ends it. A rerun resumes after the clips kept.
No clip starts that would run past T884_DEADLINE, except the first of the process.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import sys
import numpy as np
import pytest
import torch
from loguru import logger

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import ttnn
from models.perf.benchmarking_utils import BenchmarkProfiler
from models.tt_dit.pipelines.events import profiler_event_callback
from models.tt_dit.pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_SCALE_ENV, LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import log_pipeline_perf, weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T884_ROOT"])
CELL = os.environ["T884_CELL"]
MODEL = os.environ["T884_MODEL"]
FRAMES = int(os.environ["T884_FRAMES"])
FORWARDS = int(os.environ["T884_FORWARDS"])
LORA = os.environ.get("T884_LORA", "")
SEEDS = [int(s) for s in os.environ.get("T884_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T884_DEADLINE"])
JOB = os.environ.get("T884_JOB", "")
# model -> (pipeline class, create_pipeline extras); settings as in sulphur's h3.py
MODELS = {
    "eros": (MiniMaxH3Pipeline, {}),
    "hyperflow": (
        MiniMaxH3TurboPipeline,
        dict(
            lora_path=f"{LORA}/minimax_h3_hyperflow_8step_v1.0.safetensors",
            lora_strength=1.0,
            video_shift=12.0,
            audio_shift=3.0,
        ),
    ),
}
ARMS = {
    "default": dict(env={}, stage_steps=[2, FORWARDS - 2]),
    "off": dict(env={LOWRES_STEPS_ENV: "0"}, stage_steps=[FORWARDS]),
    "explicit": dict(env={LOWRES_STEPS_ENV: "2", LOWRES_SCALE_ENV: "2/3"}, stage_steps=[2, FORWARDS - 2]),
}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = (
    "denoise breakdown",
    "packed sequence",
    "program cache misses",
    "attention:",
    "low-res first stage",
    "does not apply to this request",
    "MINIMAX-H3 PERFORMANCE RESULTS",
)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _md5(value):
    return hashlib.md5(np.ascontiguousarray(torch.as_tensor(value).cpu().numpy()).tobytes()).hexdigest()


def _gen(pipeline, seed, name):
    arm = ARMS[name]
    for key in (LOWRES_STEPS_ENV, LOWRES_SCALE_ENV):
        os.environ.pop(key, None)
    os.environ.update(arm["env"])
    ev, lines = [], []
    profiler = BenchmarkProfiler()
    standard = profiler_event_callback(profiler, 0)

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))
        standard(event)

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP),
    )
    try:
        t0 = time.perf_counter()
        with profiler("run", iteration=0):  # as common_av.run_warm_generation times the clip
            out = pipeline(
                PROMPT,
                seed=seed,
                num_frames=FRAMES,
                height=768,
                width=1344,
                num_inference_steps=FORWARDS + 1,
                on_event=on_event,
            )
            ttnn.synchronize_device(pipeline.mesh_device)
        t1 = time.perf_counter()
        log_pipeline_perf(
            profiler,
            label=f"t2va {CELL} {name} seed {seed}",
            pipeline=pipeline,
            num_forwards=FORWARDS,
            width=1344,
            height=768,
            num_frames=FRAMES,
            fps=MINIMAX_H3_FPS,
            num_inference_steps=FORWARDS + 1,
        )
    finally:
        logger.remove(sink)
    open_, dur, start, steps = {}, {}, {}, []
    for kind, section, t in ev:
        if kind == "SectionStart":
            open_[section] = t
            start.setdefault(section, t)
        elif kind == "SectionEnd" and section in open_:
            dur[section] = dur.get(section, 0.0) + t - open_.pop(section)
        elif kind == "DenoiseStep":
            steps.append(t)
    den = start.get("denoising", t0)
    rec = {
        "wall_s": round(t1 - t0, 4),
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
        "video_md5": _md5(out.video),
        "audio_md5": _md5(out.audio[0]),
        "stage_steps": arm["stage_steps"],
        "env": arm["env"],
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t884(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    out_dir = ROOT / CELL
    if (out_dir / "done").exists():
        logger.info(f"t884: {CELL} is done already")
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    cls, extra = MODELS[MODEL]
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    order = [(a, s) for a in ARMS for s in SEEDS]
    kept = [(a, s) for a, s in order if (out_dir / f"{a}_s{s}.mp4").exists()]
    if kept != order[: len(kept)]:
        raise RuntimeError(f"{CELL}: kept clips are not a prefix of the plan: {kept}")
    need, first = 3.0 * FORWARDS, True  # seconds a clip, until one that compiled nothing is measured
    try:
        for clip in fasth3_ab.plan({a: v["stage_steps"] for a, v in ARMS.items()}, SEEDS, done=len(kept)):
            if not first and time.time() + need + 15 > DEADLINE:
                raise _OutOfTime(f"{clip}: {DEADLINE - time.time():.0f} s left, needs {need:.0f} s")
            first = False
            out, rec = _gen(pipeline, clip["seed"], clip["arm"])
            rec.update(clip, **fasth3_ab.host_state())
            rec.update(model=MODEL, frames=FRAMES, forwards=FORWARDS, cell=CELL, job=JOB, host=os.uname().nodename)
            rec["utc"] = time.strftime("%F %T", time.gmtime())
            if clip["kind"] == "timed":
                t0 = time.perf_counter()
                tag = f"{clip['arm']}_s{clip['seed']}"
                export_video_audio_yuv(
                    out.video,
                    str(out_dir / f"{tag}.tmp.mp4"),
                    fps=out.fps,
                    audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
                )
                np.save(out_dir / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
                os.replace(out_dir / f"{tag}.tmp.mp4", out_dir / f"{tag}.mp4")  # the mp4 marks the clip as kept
                rec["sampling_rate"] = int(out.sampling_rate)
                rec["export_s"] = round(time.perf_counter() - t0, 3)
            if not sum(rec["cache_misses"].values()):
                need = rec["wall_s"] + rec.get("export_s", 1.0) + 1.0
            with (out_dir / "results.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(
                f"t884 clip {CELL} {clip['arm']} s{clip['seed']} {clip['kind']} wall {rec['wall_s']} "
                f"sections {rec['sections_s']} misses {sum(rec['cache_misses'].values())} "
                f"video {rec['video_md5']} audio {rec['audio_md5']}"
            )
        (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {JOB}\n")
        logger.info(f"t884 cell {CELL} done")
    except _OutOfTime as e:
        logger.warning(f"t884 out of time, a rerun resumes: {e}")
