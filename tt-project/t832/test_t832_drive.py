# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t832 device driver (copied into the tree for one device job, removed after; never committed to the code branch).

One H3 model as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, t2v), one clip length, one model
load. It times the low-res first steps switch of task #789 (MINIMAX_H3_LOWRES_STEPS / MINIMAX_H3_LOWRES_SCALE,
read per request) against the default in repeated-arm blocks: an arm is warmed and then timed REPS times in a
row before the next arm starts (#789 alternated arms gen by gen, which adds 0.2-1.5 s to each stage's first step).

T832_BLOCKS: groups separated by "+", each a list of "forwards:k[@scale]" in run order (k=0: the default
schedule; "4:2@2/3": 2 of 4 forwards at 2/3 size, an 896x512 first pass), e.g. "4:0,4:2@2/3+8:0,8:2@2/3".
A group's arms are compared with each other, so a group runs whole inside one job: a group cut by the job's
deadline is run again from its start by the next job (its rows carry the Slurm job id; a `group_done` record names
the job whose rows count).
Per arm: warm-ups at seed 0 (kind "cold" for the process's first gen, else "warm"), up to T832_MAX_WARM, until
two walls in a row agree within 3%, at T832_WARM_FORWARDS forwards when set (the trace is one forward, so a short
schedule warms a 49-forward model at a fraction of the cost; k is scaled to it; then one untimed gen of the
full schedule unless T832_FULL_WARM=0), then T832_REPS timed gens of
the first seed in T832_SEEDS and one timed gen of each further seed. Each gen is a line of results.jsonl: wall
time (the pipeline call: text encode, denoise, audio, decode; no export), the pipeline's sections, the end of
every denoise step counted from the start of the denoising section, and the pipeline's own "denoise breakdown",
"low-res first stage" and "VAE decode profile" lines. Rep 0 of each seed leaves
t2v_fox_f<forwards>_k<k>[s<scale>]_s<seed>.mp4 and .audio.npy.
No gen starts that would run past T832_DEADLINE, except the first.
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T832_OUT"])
MODEL = os.environ.get("T832_MODEL", "eros")
FRAMES = int(os.environ["T832_FRAMES"])
LORA = os.environ.get("T832_LORA", "")
# model -> (pipeline class, create_pipeline extras); settings as in sulphur's h3.py (task #772's driver)
MODELS = {
    "eros": (MiniMaxH3Pipeline, {}),
    "base": (MiniMaxH3Pipeline, {}),
    "hyperflow": (
        MiniMaxH3TurboPipeline,
        dict(
            lora_path=f"{LORA}/minimax_h3_hyperflow_8step_v1.0.safetensors",
            lora_strength=1.0,
            video_shift=12.0,
            audio_shift=3.0,
        ),
    ),
    "lightx2v": (
        MiniMaxH3TurboPipeline,
        dict(
            lora_path=f"{LORA}/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
            lora_strength=1.0,
            video_shift=6.0,
            audio_shift=None,
        ),
    ),
}


def _arm(text):
    forwards, _, rest = text.partition(":")
    k, _, scale = rest.partition("@")
    return int(forwards), int(k), scale


GROUPS = [[_arm(a) for a in g.split(",") if a] for g in os.environ["T832_BLOCKS"].split("+") if g]
SEEDS = [int(s) for s in os.environ.get("T832_SEEDS", "0").split(",")]
REPS = int(os.environ.get("T832_REPS", "3"))
MAX_WARM = int(os.environ.get("T832_MAX_WARM", "4"))
WARM_FORWARDS = int(os.environ.get("T832_WARM_FORWARDS", "0"))  # 0: warm at the arm's own forwards
FULL_WARM = os.environ.get("T832_FULL_WARM", "1") == "1"  # 0: no untimed full-schedule gen after short warm-ups
DEADLINE = float(os.environ["T832_DEADLINE"])  # epoch: no gen but the first starts that would run past it
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = (
    "denoise breakdown",
    "VAE decode profile",
    "packed sequence",
    "program cache misses",
    "attention:",
    "low-res first stage",
    "does not apply to this request",
)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _gen(pipeline, seed, forwards, k, scale):
    for key, value in ((LOWRES_STEPS_ENV, str(k) if k else ""), (LOWRES_SCALE_ENV, scale if k else "")):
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
def test_t832(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    finished = {r["group"] for r in recs if r["kind"] == "group_done"}
    todo = [g for g in range(len(GROUPS)) if g not in finished]
    done = OUT / "done"
    if not todo:
        done.write_text("resumed with nothing left\n")
        return
    cls, extra = MODELS[MODEL]
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    env = {key: v for key, v in os.environ.items() if key.startswith("H3_SOL_")}
    job = os.environ.get("SLURM_JOB_ID", "")
    est = [0.0, 1]  # wall of the last gen that compiled nothing and its forwards; the first gen always starts
    first = [True]

    def write(rec):
        rec.update(model=MODEL, frames=FRAMES, env=env, job=job)
        rec.update(host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def run(kind, group, rep, forwards, seed, k, scale, keep=False):
        need = est[0] * max(1.0, forwards / est[1])  # a 49-forward gen after 4-forward warm-ups: scaled up
        if time.time() + need + 10 > DEADLINE:
            raise _OutOfTime(
                f"{kind} f{forwards} k{k} {scale} s{seed}: {DEADLINE - time.time():.0f} s left, needs {need:.0f} s"
            )
        if first[0]:
            kind, first[0] = "cold", False
        out, rec = _gen(pipeline, seed, forwards, k, scale)
        # a gen that filled the program cache says nothing of the next one (job 241525: a 680 s cold gen, then
        # "575 s left, needs 680 s" with 14 minutes unused): keep the last estimate from a gen with no misses
        compiled = sum((rec["cache_misses"] or {}).values()) > 0
        if not compiled:
            est[0], est[1] = rec["wall_s"], forwards
        if keep:
            t0 = time.perf_counter()
            tag = f"t2v_fox_f{forwards}_k{k}{'s' + scale.replace('/', '') if k and scale else ''}_s{seed}"
            export_video_audio_yuv(
                out.video,
                str(OUT / f"{tag}.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(OUT / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            rec["sampling_rate"] = int(out.sampling_rate)
            rec["export_s"] = round(time.perf_counter() - t0, 3)
            est[0] += 0.0 if compiled else rec["export_s"]
        rec.update(kind=kind, group=group, rep=rep, forwards=forwards, seed=seed, k=k, scale=scale if k else "")
        write(rec)
        logger.info(f"t832 gen {json.dumps(rec)}")
        return rec["wall_s"]

    try:
        for group in todo:
            for forwards, k, scale in GROUPS[group]:
                wf = min(WARM_FORWARDS, forwards) if WARM_FORWARDS else forwards
                wk = min(k, max(1, round(k * wf / forwards)), wf - 1) if k else 0
                prev = None
                for _ in range(MAX_WARM):
                    wall = run("warm", group, 0, wf, SEEDS[0], wk, scale)
                    if prev is not None and abs(wall - prev) <= 0.03 * prev:
                        break
                    prev = wall
                if wf != forwards and FULL_WARM:  # one untimed gen of the full schedule (a new step count)
                    run("warm", group, 0, forwards, SEEDS[0], k, scale)
                for rep in range(REPS):
                    run("timed", group, rep, forwards, SEEDS[0], k, scale, keep=rep == 0)
                for seed in SEEDS[1:]:
                    run("timed", group, 0, forwards, seed, k, scale, keep=True)
            write({"kind": "group_done", "group": group, "arms": [list(a) for a in GROUPS[group]]})
            logger.info(f"t832 group {group} done")
    except _OutOfTime as e:
        logger.warning(f"t832 out of time, a rerun resumes: {e}")
        return
    done.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t832 done")
