# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t772 device driver (copied into the worktree for one broker or Slurm job, removed after; never committed to the
code branch).

One H3 model as sulphur serves it (task t2va, yuv420, warmup off, 1344x768). Two ways to say what runs:
- one arm per job (blx04, run772.sh): T772_MODEL, T772_ARM, T772_FRAMES, T772_OUT, with the arm's H3_SOL_* env set
  by the caller;
- batched (exabox, exa772.sh): T772_CELLS=<model>:<frames>:<arm>+<arm>...[,<cell>...] under T772_ROOT. One model
  load runs every arm that fits the job, in the order given; the pipeline reads the H3_SOL_* schedule per request,
  so each arm sets its own (SOL below, the table of run772.sh). All models of a batch share one pipeline (eros8 and
  eros4 are the same weights).
Per arm and task (t2v, then fl2v with a first and a last frame): a cold eager gen, then one timed traced gen per
seed, each written as <task>_s<seed>.mp4 and .npy (audio waveform). One arm per job only: after the last task, one
"switch" gen back on the first task (what a change of request shape costs once both are warm).
Every gen is a line of <arm folder>/results.jsonl (wall, per-step ms from the pipeline's DenoiseStep events;
step_ms[i] is step i + 2). A rerun skips the timed gens already there; `done.<tasks>.<seeds>` marks an arm complete.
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

CELLS = os.environ.get("T772_CELLS")  # batched mode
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
# arm -> (dense steps, dense layers, tau, sinks); "dense" is Sol off; <arm>.rN repeats <arm> in its own folder
SOL = {
    "hf": (2, 2, 1.0, 0),
    "hf1": (1, 2, 1.0, 0),
    "d1": (1, 2, 1.0, 1),
    "d2": (2, 2, 1.0, 1),
    "all": (0, 0, 1.0, 1),
    "tau05": (1, 2, 0.5, 1),
    "nv10": (10, 2, 1.0, 0),
}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _plan():
    """[(model, frames, arm, arm folder)] in run order."""
    if not CELLS:
        return [(os.environ["T772_MODEL"], int(os.environ["T772_FRAMES"]), os.environ["T772_ARM"], Path(os.environ["T772_OUT"]))]
    root = Path(os.environ["T772_ROOT"])
    plan = []
    for cell in CELLS.split(","):
        model, frames, arms = cell.split(":")
        plan += [(model, int(frames), arm, root / f"{model}_f{frames}" / arm) for arm in arms.split("+")]
    return plan


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    base = arm.split(".r")[0]
    if base != "dense":
        steps, layers, tau, sinks = SOL[base]
        os.environ.update(
            H3_SOL_ATTN="1", H3_SOL_DENSE_STEPS=str(steps), H3_SOL_DENSE_LAYERS=str(layers), H3_SOL_TAU=str(tau), H3_SOL_SINKS=str(sinks)
        )


def _gen(pipeline, task, seed, steps, frames):
    marks = []

    def on_event(event):
        if type(event).__name__ == "DenoiseStep":
            marks.append(time.perf_counter())

    keys = {}
    if task == "fl2v":
        keys = {n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))}
    t = time.perf_counter()
    out = pipeline(
        PROMPT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=steps, on_event=on_event, **keys
    )
    wall = time.perf_counter() - t
    return out, {
        "wall_s": round(wall, 3),
        "to_step1_s": round(marks[0] - t, 3) if marks else None,
        "step_ms": [round((b - a) * 1e3, 1) for a, b in zip(marks, marks[1:])],
        "after_denoise_s": round(t + wall - marks[-1], 3) if marks else None,
    }


def _write(output, stem):
    export_video_audio_yuv(
        output.video,
        f"{stem}.mp4",
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t772(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    plan = _plan()
    cls, extra, _ = MODELS[plan[0][0]]
    for model, _, arm, _ in plan:
        assert MODELS[model][:2] == (cls, extra), f"{model} needs its own model load: not in one batch with {plan[0][0]}"
        assert not CELLS or arm.split(".r")[0] in ("dense", *SOL), f"unknown arm {arm}"
    mark = f"done.{'+'.join(TASKS)}.{'+'.join(map(str, SEEDS))}"
    pipeline = None
    est = {"cold": 150.0, "timed": 60.0}
    last_frames = None
    for model, frames, arm, out in plan:
        steps = MODELS[model][2]
        out.mkdir(parents=True, exist_ok=True)
        log = out / "results.jsonl"
        recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
        have = {(r["task"], r["seed"]) for r in recs if r["kind"] == "timed"}
        todo = {task: [s for s in SEEDS if (task, s) not in have] for task in TASKS}
        if not any(todo.values()):
            if not (out / mark).exists():
                (out / mark).write_text("resumed with nothing left\n")
            continue
        if pipeline is None:
            pipeline = cls.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                vae_output_type="yuv420",
                warmup=False,
                **extra,
            )
        if CELLS:
            _set_arm(arm)
            with (out / "box").open("a") as f:
                f.write(f"{os.environ.get('T772_BOX', '')} {time.strftime('%F %T', time.gmtime())} UTC\n")
        if frames != last_frames:  # the estimates of another clip length say nothing here
            est.update(cold=150.0, timed=60.0)
            last_frames = frames
        sol = {k: v for k, v in os.environ.items() if k.startswith("H3_SOL_")}

        def run(task, seed, kind):
            need = est["timed" if kind == "timed" else "cold"]
            if time.time() + 1.4 * need > DEADLINE:
                raise _OutOfTime(f"{model} {arm} {task} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            output, rec = _gen(pipeline, task, seed, steps, frames)
            est["timed"] = rec["wall_s"]
            if kind == "cold":
                est["cold"] = rec["wall_s"] + 30
            if kind == "timed":
                _write(output, out / f"{task}_s{seed}")
            rec.update(task=task, seed=seed, kind=kind, model=model, arm=arm, frames=frames, steps=steps, sol=sol)
            if CELLS:
                rec.update(batch=CELLS, box=os.environ.get("T772_BOX", ""))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t772 gen {json.dumps(rec)}")

        try:
            for task in TASKS:
                if todo[task]:
                    run(task, todo[task][0], "cold")
                    for seed in todo[task]:
                        run(task, seed, "timed")
            if not CELLS and len(TASKS) > 1 and todo[TASKS[0]] and todo[TASKS[-1]] and not any(r["kind"] == "switch" for r in recs):
                run(TASKS[0], SEEDS[0], "switch")
        except _OutOfTime as e:
            logger.warning(f"t772 out of time, a rerun resumes: {e}")
            return
        (out / mark).write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info(f"t772 arm done: {model} f{frames} {arm}")
    logger.info("t772 done")
