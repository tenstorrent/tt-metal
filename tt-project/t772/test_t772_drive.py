# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t772 device driver (copied into the worktree for one broker job, removed after; never committed to the code branch).

One H3 model as sulphur serves it (task t2va, yuv420, warmup off, 1344x768), one Sol-Attn arm (the H3_SOL_* env
run772.sh sets) and one clip length per job. Per task (t2v, then fl2v with a first and a last frame): a cold eager
gen, then one timed traced gen per seed, each written as <task>_s<seed>.mp4 and .npy (audio waveform). After the
last task, one "switch" gen back on the first task: what a change of request shape costs once both are warm.
Every gen is a line of results.jsonl (wall, per-step ms from the pipeline's DenoiseStep events; step_ms[i] is step
i + 2). A rerun skips the timed gens already there; `done.<tasks>.<seeds>` marks the job complete.
"""

from __future__ import annotations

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

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T772_OUT"])
MODEL = os.environ["T772_MODEL"]
ARM = os.environ["T772_ARM"]
FRAMES = int(os.environ["T772_FRAMES"])
TASKS = os.environ.get("T772_TASKS", "t2v,fl2v").split(",")
SEEDS = [int(s) for s in os.environ.get("T772_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T772_DEADLINE"])  # epoch: no gen starts that would run past it
KEYS = Path(os.environ["T772_KEYS"])
LORA = "/home/smarton/models/lightx2v-h3-turbo"
# model -> (pipeline class, create_pipeline extras, num_inference_steps = forwards + 1); settings as in sulphur's h3.py
MODELS = {
    "eros8": (MiniMaxH3Pipeline, {}, 9),
    "eros4": (MiniMaxH3Pipeline, {}, 5),
    "base": (MiniMaxH3Pipeline, {}, 50),
    "hyperflow": (
        MiniMaxH3TurboPipeline,
        dict(lora_path=f"{LORA}/minimax_h3_hyperflow_8step_v1.0.safetensors", lora_strength=1.0, video_shift=12.0, audio_shift=3.0),
        9,
    ),
    "lightx2v": (
        MiniMaxH3TurboPipeline,
        dict(lora_path=f"{LORA}/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", lora_strength=1.0, video_shift=6.0, audio_shift=None),
        5,
    ),
}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _gen(pipeline, task, seed, steps):
    marks = []

    def on_event(event):
        if type(event).__name__ == "DenoiseStep":
            marks.append(time.perf_counter())

    keys = {}
    if task == "fl2v":
        keys = {n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))}
    t = time.perf_counter()
    out = pipeline(
        PROMPT, seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=steps, on_event=on_event, **keys
    )
    wall = time.perf_counter() - t
    return out, {
        "wall_s": round(wall, 3),
        "to_step1_s": round(marks[0] - t, 3) if marks else None,
        "step_ms": [round((b - a) * 1e3, 1) for a, b in zip(marks, marks[1:])],
        "after_denoise_s": round(t + wall - marks[-1], 3) if marks else None,
    }


def _write(output, name):
    export_video_audio_yuv(
        output.video,
        str(OUT / f"{name}.mp4"),
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(OUT / f"{name}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t772(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    cls, extra, steps = MODELS[MODEL]
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    have = {(r["task"], r["seed"]) for r in recs if r["kind"] == "timed"}
    todo = {task: [s for s in SEEDS if (task, s) not in have] for task in TASKS}
    done = OUT / f"done.{'+'.join(TASKS)}.{'+'.join(map(str, SEEDS))}"
    if not any(todo.values()):
        done.write_text("resumed with nothing left\n")
        return
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    sol = {k: v for k, v in os.environ.items() if k.startswith("H3_SOL_")}
    est = {"cold": 150.0, "timed": 60.0}

    def run(task, seed, kind):
        need = est["timed" if kind == "timed" else "cold"]
        if time.time() + 1.4 * need > DEADLINE:
            raise _OutOfTime(f"{task} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
        out, rec = _gen(pipeline, task, seed, steps)
        est["timed"] = rec["wall_s"]
        if kind == "cold":
            est["cold"] = rec["wall_s"] + 30
        if kind == "timed":
            _write(out, f"{task}_s{seed}")
        rec.update(task=task, seed=seed, kind=kind, model=MODEL, arm=ARM, frames=FRAMES, steps=steps, sol=sol)
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t772 gen {json.dumps(rec)}")

    try:
        for task in TASKS:
            if todo[task]:
                run(task, todo[task][0], "cold")
                for seed in todo[task]:
                    run(task, seed, "timed")
        if len(TASKS) > 1 and todo[TASKS[0]] and todo[TASKS[-1]] and not any(r["kind"] == "switch" for r in recs):
            run(TASKS[0], SEEDS[0], "switch")
    except _OutOfTime as e:
        logger.warning(f"t772 out of time, a rerun resumes: {e}")
        return
    done.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t772 done")
