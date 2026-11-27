# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t828 device driver (from t772's and t807's; copied into the worktree for one broker job, removed after; never
committed to the code branch).

One H3 model as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 8 forwards), dense and Sol in one job:
T828_CELLS=<model>:<frames>:<arm>+<arm>...:<task>+<task>[,<cell>...] under T828_ROOT. One model load runs every arm
that fits the job, in the order given; the pipeline reads the H3_SOL_* schedule per request, so each arm sets its own
(SOL below). Models: eros8 (10Eros-Max, the file H3_TRANSFORMER_FILE names) and hyperflow (base H3 + HyperFlow LoRA).
Per arm and task (t2v = text job; fl2v = image job with a first and a last frame, T828_KEYS/key_{first,last}.png): a
cold eager gen, then one timed traced gen per seed, each written as <task>_s<seed>.mp4 and .npy (audio waveform).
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

CELLS = os.environ["T828_CELLS"]
SEEDS = [int(s) for s in os.environ.get("T828_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T828_DEADLINE"])  # epoch: no gen starts that would run past it
KEYS = Path(os.environ["T828_KEYS"])
ROOT = Path(os.environ["T828_ROOT"])
LORA = "/home/smarton/models/lightx2v-h3-turbo"
# model -> (pipeline class, create_pipeline extras, num_inference_steps = forwards + 1); settings as in sulphur's h3.py
MODELS = {
    "eros8": (MiniMaxH3Pipeline, {}, 9),
    "hyperflow": (
        MiniMaxH3TurboPipeline,
        dict(lora_path=f"{LORA}/minimax_h3_hyperflow_8step_v1.0.safetensors", lora_strength=1.0, video_shift=12.0, audio_shift=3.0),
        9,
    ),
}
# arm -> (dense steps, dense layers, tau, sinks); "dense" is Sol off; c@<tau> is card13's schedule at that tau
SOL = {
    "hf": (2, 2, 1.0, 0),  # NVIDIA's shipped recipe on HyperFlow: dense_steps 2, dense_layers (0, 1), tau 1.0, no sinks
    "d2": (2, 2, 1.0, 1),
    "card13": (2, 0, 1.13, 1),  # the 10Eros-Max card's "13% ... on all blocks with start at 0.2", as #807 ran it
}
# first guesses of (cold gen, timed gen) seconds per clip length, from tasks 772 and 807 on blx04
EST = {158: (45.0, 14.0), 243: (60.0, 24.0)}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _sol(arm):
    if arm == "dense":
        return None
    if arm.startswith("c@"):
        return (2, 0, float(arm[2:]), 1)
    return SOL[arm]


def _plan():
    """[(cell index, model, frames, arm, tasks, arm folder)] in run order."""
    plan = []
    for ci, cell in enumerate(CELLS.split(",")):
        model, frames, arms, tasks = cell.split(":")
        plan += [(ci, model, int(frames), arm, tasks.split("+"), ROOT / f"{model}_f{frames}" / arm) for arm in arms.split("+")]
    return plan


def _todo(tasks, out):
    log = out / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    have = {(r["task"], r["seed"]) for r in recs if r["kind"] == "timed"}
    return {task: [s for s in SEEDS if (task, s) not in have] for task in tasks}


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    sol = _sol(arm)
    if sol:
        steps, layers, tau, sinks = sol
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
def test_t828(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    plan = _plan()
    cls, extra, _ = MODELS[plan[0][1]]
    for _, model, _, arm, tasks, _ in plan:
        assert MODELS[model][:2] == (cls, extra), f"{model} needs its own model load: not in one batch with {plan[0][1]}"
        assert arm == "dense" or arm in SOL or arm.startswith("c@"), f"unknown arm {arm}"
        assert set(tasks) <= {"t2v", "fl2v"}, f"unknown task in {tasks}"
    pipeline = None
    est = {f: dict(cold=c, timed=t) for f, (c, t) in EST.items()}  # per clip length; a gen replaces the guess
    todos = [_todo(tasks, out) for _, _, _, _, tasks, out in plan]
    started, worked, ran_frames = set(), False, None
    for (ci, model, frames, arm, tasks, out), todo in zip(plan, todos):
        steps = MODELS[model][2]
        mark = f"done.{'+'.join(tasks)}.{'+'.join(map(str, SEEDS))}"
        out.mkdir(parents=True, exist_ok=True)
        log = out / "results.jsonl"
        if not any(todo.values()):
            if not (out / mark).exists():
                (out / mark).write_text("resumed with nothing left\n")
            continue
        e = est[frames]
        if ci not in started and worked:
            # dense and Sol of one cell belong in one job: a cell starts late in a job only if all of it fits
            need = sum(
                e["cold"] + len(seeds) * e["timed"]
                for (cj, *_), td in zip(plan, todos)
                if cj == ci
                for seeds in td.values()
                if seeds
            )
            if time.time() + need > DEADLINE:
                logger.warning(f"t828 out of time for cell {ci} ({model} f{frames}), a rerun does it: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left")
                return
        if ran_frames not in (None, frames):
            # One clip length per process: the audio decoder's trace belongs to the first length a process ran
            # (job 828: "audio CCL is not prepared for this decoder/shape" on the first 158-frame gen after 243).
            logger.warning(f"t828 {model} f{frames} needs its own job after f{ran_frames}: a rerun does it")
            return
        started.add(ci)
        ran_frames = frames
        if pipeline is None:
            pipeline = cls.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                vae_output_type="yuv420",
                warmup=False,
                **extra,
            )
        _set_arm(arm)
        with (out / "box").open("a") as f:
            f.write(f"{os.environ.get('T828_BOX', '')} job {os.environ.get('T828_JOB', '')} {time.strftime('%F %T', time.gmtime())} UTC\n")
        sol = {k: v for k, v in os.environ.items() if k.startswith("H3_SOL_")}

        def run(task, seed, kind):
            need = e["timed" if kind == "timed" else "cold"]
            if time.time() + 1.4 * need > DEADLINE:
                raise _OutOfTime(f"{model} {arm} {task} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            output, rec = _gen(pipeline, task, seed, steps, frames)
            e["timed"] = rec["wall_s"]
            if kind == "cold":
                e["cold"] = rec["wall_s"] + 30
            if kind == "timed":
                _write(output, out / f"{task}_s{seed}")
            rec.update(task=task, seed=seed, kind=kind, model=model, arm=arm, frames=frames, steps=steps, sol=sol)
            rec.update(batch=CELLS, box=os.environ.get("T828_BOX", ""), job=os.environ.get("T828_JOB", ""))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t828 gen {json.dumps(rec)}")

        try:
            for task in tasks:
                if todo[task]:
                    worked = True
                    run(task, todo[task][0], "cold")
                    for seed in todo[task]:
                        run(task, seed, "timed")
        except _OutOfTime as err:
            logger.warning(f"t828 out of time, a rerun resumes: {err}")
            return
        (out / mark).write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info(f"t828 arm done: {model} f{frames} {arm}")
    logger.info("t828 done")
