# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t789 device driver (copied into the tree for one device job, removed after; never committed to the code branch).

10Eros-Max as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, t2v). One process loads the model once
and runs every arm of one clip length: the low-res step counts T789_KS (0 = the default schedule) alternate gen
by gen through MINIMAX_H3_LOWRES_STEPS, which the pipeline reads per request, so each k and the default share
the node, the job and the traces. Fixed per process: the clip length (T789_FRAMES) and dense or Sol (the job
script's H3_SOL_ATTN), since either one changes the traces.
Gens: warm-ups at seed 0 and T789_WARM_FORWARDS forwards (4: the trace is one forward, so the short schedule
warms it at half the cost): k=0 up to T789_MAX_WARM times (the first is cold and eager, the next captures the
trace; it stops early when two walls in a row agree within 3%), the same with the largest k (the low-res rung's
eager pass and capture), one more k=0 gen (do both traces stay?), then the timed cells: for rep, forwards
(T789_FORWARDS, e.g. "8,4"), seed 0..T789_SEEDS-1, k. An arm "k@scale" (msg 1075: 2/3 = an 896x512 first pass)
sets MINIMAX_H3_LOWRES_SCALE too; these arms run after all the others (a size the mesh cannot run then costs no
other row): a warm-up of each scale at k=1, then per forwards one default gen of this job (kind "ref") and the
arm's cells. Each gen is a line of results.jsonl: wall time (the pipeline call: text encode, denoise,
decode; no export), the pipeline's sections, the end of every denoise step counted from the start of the
denoising section, and the pipeline's own "denoise breakdown" (one per resolution stage), "packed sequence" and
"VAE decode profile" lines. Timed gens of rep 0 also leave t2v_fox_f<forwards>_k<k>_s<seed>.mp4 and .audio.npy.
A rerun skips the cells already timed (it repeats the warm-ups: traces do not outlive the process); `done` marks
the plan complete. No gen starts that would run past T789_DEADLINE, except the first (a cold kernel cache makes
progress only while a gen runs).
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

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_SCALE_ENV, LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T789_OUT"])
FRAMES = int(os.environ["T789_FRAMES"])
FORWARDS = [int(x) for x in os.environ.get("T789_FORWARDS", "8").split(",")]
# An arm is "k" or "k@scale": k first forwards at low resolution (k < 0: all but the last -k forwards) at
# MINIMAX_H3_LOWRES_SCALE=scale ("" = the switch's default, 1/2). Arms with a scale run after all the others.
ARMS = [(int(a.partition("@")[0]), a.partition("@")[2]) for a in os.environ.get("T789_KS", "0,1,2").split(",")]
SEEDS = int(os.environ.get("T789_SEEDS", "5"))
REPS = int(os.environ.get("T789_REPS", "1"))
MAX_WARM = int(os.environ.get("T789_MAX_WARM", "3"))
WARM_FORWARDS = int(os.environ.get("T789_WARM_FORWARDS", "4"))
DEADLINE = float(os.environ["T789_DEADLINE"])  # epoch: no gen but the first starts that would run past it
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "VAE decode profile", "packed sequence", "program cache misses", "attention:")


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _arms(forwards, scaled):
    """The arms that apply at `forwards`, as (k, scale) with k resolved, without repeats."""
    arms = []
    for k, scale in ARMS:
        k = k if k >= 0 else forwards + k
        if 0 <= k < forwards and bool(scale) == scaled and (k, scale) not in arms:
            arms.append((k, scale))
    return arms


def _gen(pipeline, seed, forwards, k, scale):
    for key, value in ((LOWRES_STEPS_ENV, str(k) if k else ""), (LOWRES_SCALE_ENV, scale)):
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: any(key in r["message"] for key in KEEP),
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT,
            seed=seed,
            num_frames=FRAMES,
            height=768,
            width=1344,
            num_inference_steps=forwards + 1,
            on_event=on_event,
        )
        t1 = time.perf_counter()
    finally:
        logger.remove(sink)
    open_, dur, start, steps = {}, {}, {}, []
    for kind, name, t in ev:
        if kind == "SectionStart":
            open_[name] = t
            start.setdefault(name, t)
        elif kind == "SectionEnd" and name in open_:
            dur[name] = dur.get(name, 0.0) + t - open_.pop(name)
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
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t789(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    have = {(r["rep"], r["forwards"], r["seed"], r["k"], r.get("scale", "")) for r in recs if r["kind"] == "timed"}

    def cells(scaled):
        every = [
            (rep, fw, seed, *arm)
            for rep in range(REPS)
            for fw in FORWARDS
            for seed in range(SEEDS)
            for arm in _arms(fw, scaled)
        ]
        return [cell for cell in every if cell not in have]

    todo, todo_scaled = cells(False), cells(True)
    done = OUT / "done"
    if not todo and not todo_scaled:
        done.write_text("resumed with nothing left\n")
        return
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    env = {key: v for key, v in os.environ.items() if key.startswith("H3_SOL_")}
    job = os.environ.get("SLURM_JOB_ID", "")
    est = [0.0]  # the first gen always starts

    def run(kind, rep, forwards, seed, k, scale=""):
        if time.time() + est[0] + 10 > DEADLINE:
            raise _OutOfTime(
                f"{kind} f{forwards} k{k} {scale} s{seed}: {DEADLINE - time.time():.0f} s left, needs {est[0]:.0f} s"
            )
        out, rec = _gen(pipeline, seed, forwards, k, scale)
        est[0] = rec["wall_s"]
        if kind == "timed" and rep == 0:
            t0 = time.perf_counter()
            tag = f"t2v_fox_f{forwards}_k{k}{'s' + scale.replace('/', '') if scale else ''}_s{seed}"
            export_video_audio_yuv(
                out.video,
                str(OUT / f"{tag}.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(OUT / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            rec["sampling_rate"] = int(out.sampling_rate)
            rec["export_s"] = round(time.perf_counter() - t0, 3)
            est[0] += rec["export_s"]
        rec.update(kind=kind, rep=rep, forwards=forwards, seed=seed, k=k, scale=scale, frames=FRAMES, env=env, job=job)
        rec.update(host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t789 gen {json.dumps(rec)}")
        return rec["wall_s"]

    def warm(k, scale=""):
        prev = None
        for i in range(MAX_WARM):
            wall = run("cold" if k == 0 and i == 0 else "warm", 0, WARM_FORWARDS, 0, k, scale)
            if prev is not None and abs(wall - prev) <= 0.03 * prev:
                break
            prev = wall

    try:
        warm(0)
        kmax = max((cell[3] for cell in todo), default=0)
        if kmax > 0:
            warm(min(kmax, WARM_FORWARDS - 1))
            run("warm", 0, WARM_FORWARDS, 0, 0)
        for cell in todo:
            run("timed", *cell)
        # The arms with a scale: each new size is warmed first, and each forwards count gets a default gen of this
        # job ("ref") beside its rows.
        for scale in dict.fromkeys(cell[4] for cell in todo_scaled):
            warm(1, scale)
        for fw in dict.fromkeys(cell[1] for cell in todo_scaled):
            run("ref", 0, fw, 0, 0)
            for cell in todo_scaled:
                if cell[1] == fw:
                    run("timed", *cell)
    except _OutOfTime as e:
        logger.warning(f"t789 out of time, a rerun resumes: {e}")
        return
    done.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t789 done")
