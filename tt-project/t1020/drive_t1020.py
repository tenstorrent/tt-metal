# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1020 device job: today's default of the 10Eros-Max v1.0 Turbo 10 s text cell at 4 forwards against dense
full-resolution forwards, on 20 seeds (from t1006's drive_t1006.py). Copied into the job's tree snapshot for one
broker job, removed after; never committed to the code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run1020.sh) with warmup=False, yuv420,
1344x768, 10 s (243 frames) at 4 forwards, the bucketed path on t985's five-rung ladder, no H3_SOL_* and no
MINIMAX_H3_LOWRES_* set but where an arm says so. One clip length only.
  1. `base`: the dense full-resolution request (the `dense` arm's switches), which compiles its programs, its audio
     decoded untraced; then the audio decode warmed and captured, in the order `warmup()` has (setup.jsonl).
  2. The arms as blocks (#866), each one untimed clip and then seeds 0-19 of cases.json (one camera-move prompt a
     seed), timed and exported as mp4 through the served yuv route (results.jsonl):
     `dense` H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0: every forward dense at full resolution.
     `def`   no switch: today's default, 3 low-res forwards and a sparse (Sol-Attn) full-resolution one.
     T1020_ARMS runs only those arms, in that order (the cause job: "F,L,T": `F` and `L` one default off at a time,
     `T` the first 2 forwards low-res instead of 3, MINIMAX_H3_LOWRES_STEPS=2 with MINIMAX_H3_LOWRES_SCALE=2/3).
The arms need 72 AdaLN rows together: they fit the tables' 128. The cause job's need up to 144 with the base
request (fasth3_ab.py rows): each arm is a block and its first clip untimed, as #866 has it.
Each clip records the Sol-Attn schedule in force (`sol_schedule`), which Sol-Attn step every forward counted as
(`sol_steps`) and, read from the last block's attention after every forward, whether it ran sparse (`sparse`). An arm
whose clips are all on disk leaves `arm-<name>.done`, and a seed whose mp4 exists is skipped: a job resubmitted after
a preempt or a stop resumes. A step that no longer fits the job's time stops the run (`stopped`); lines written so
far stay.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

sys.path.insert(0, os.environ["T1020_DIR"])
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import (  # noqa: E402
    EROS_MAX_V1_TURBO,
    LOWRES_SCALE_ENV,
    LOWRES_STEPS_ENV,
    MiniMaxH3Pipeline,
    audio_latent_num_frames,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1020_ROOT"])
DEADLINE = float(os.environ["T1020_DEADLINE"])
CASES = {case["seed"]: case for case in json.loads(Path(os.environ["T1020_CASES"]).read_text())}
JOB = os.environ.get("T1020_JOB", "")
SEEDS = range(20)
REQUEST = dict(num_frames=243, height=768, width=1344, num_inference_steps=5)  # 10 s, 4 forwards
LADDER = (21760, 33536, 48896, 76800, 120320)  # t985's: the low-res and full rungs of the 10 s clip among them
LINE = "low-res first stage: 3 of 4 forwards at latent 32x56"
# arm -> (forwards per stage, environment of its requests, its low-res line, the schedule's name, sparse per forward)
ARMS = {
    "dense": ([4], {"H3_SOL_ATTN": "0", LOWRES_STEPS_ENV: "0"}, None, "None", [False] * 4),
    "def": ([3, 1], {}, LINE, "SolSchedule", [False, False, False, True]),
    # the cause job (spec step 8), only with T1020_ARMS: one default off at a time
    "F": ([4], {LOWRES_STEPS_ENV: "0"}, None, "SolSchedule", [False, False, False, True]),
    "L": ([3, 1], {"H3_SOL_COUNT_LOWRES": "0"}, LINE, "SolSchedule", [False] * 4),
    # the first 2 forwards low-res (user msg 1656): setting the step count also drops the Sol count, so none is sparse
    "T": ([2, 2], {LOWRES_STEPS_ENV: "2", LOWRES_SCALE_ENV: "2/3"}, LINE.replace("3 of 4", "2 of 4"), "SolSchedule", [False] * 4),
}
ONLY = [a for a in os.environ.get("T1020_ARMS", "dense,def").split(",") if a]
KEEP = ("low-res", "attention:", "packed sequence", "adaLN tables", "program cache misses", "captur", "warmed", "VAE decode profile")
NEED, COLD = 30, 60  # seconds a warm request may take for the deadline check, and more for one that compiles
CAPTURES = [0]
SOL_STEPS = []


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _count_captures():
    """Count every trace capture of the process: tracing.py calls ttnn.begin_trace_capture once per device."""
    begin = ttnn.begin_trace_capture

    def counted(*args, **kwargs):
        CAPTURES[0] += 1
        return begin(*args, **kwargs)

    ttnn.begin_trace_capture = counted


def _spy_sol_steps(pipeline):
    """Record, for every forward, the Sol-Attn step `_denoise` asked about and whether it runs dense."""
    asked = pipeline._is_sol_dense_step

    def spied(step, *args, **kwargs):
        dense = asked(step, *args, **kwargs)
        SOL_STEPS.append((int(step), bool(dense)))
        return dense

    pipeline._is_sol_dense_step = spied


def _kept(lines):
    return logger.add(
        lambda m: lines.append(m.record["message"][:300]),
        level="INFO",
        filter=lambda r: any(k in r["message"] for k in KEEP) or fasth3_ab.keep(r["message"]),
    )


def _gen(pipeline, mesh_device, case):
    marks, steps, lines, sparse = {}, [], [], []

    def on_event(event):
        now = time.perf_counter()
        name = type(event).__name__
        if name == "DenoiseStep":
            steps.append(now)
            sol = pipeline._transformer.transformer_blocks[-1].attn._sol
            sparse.append(bool(sol["on"] and not sol["dense_step"]))  # the attention's own test for the sparse op
        elif name in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    sink = _kept(lines)
    before = (mesh_device.num_program_cache_entries(), CAPTURES[0])
    del SOL_STEPS[:]
    error = out = None
    t = time.perf_counter()
    try:
        out = pipeline(case["video_prompt"], seed=case["seed"], on_event=on_event, **REQUEST)
    except Exception as e:  # recorded, then raised by the caller
        error = e
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    start = marks.get("denoising", [t])[0]
    rec = {
        "wall_s": round(end - t, 3),
        "to_denoise_s": round(start - t, 3),  # the prompt encode before the first forward
        "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
        "step_end_s": [round(s - start, 3) for s in steps],
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "programs_added": mesh_device.num_program_cache_entries() - before[0],
        "capture_calls": CAPTURES[0] - before[1],
        "misses": dict(pipeline.last_program_cache_misses),
        "sol_steps": [list(s) for s in SOL_STEPS],
        "sparse": sparse,
        "sol_schedule": repr(pipeline._sol_schedule),
        "lowres_line": next((line for line in lines if "low-res" in line), None),
        "log": lines[:60],
    }
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:600]
    return out, rec, error


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1020(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    _count_captures()
    clips, stopped = [], []

    def write(name, rec):
        rec.update(job=JOB)
        with (ROOT / name).open("a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info(f"t1020 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")

    def fits(tag, need):
        if not stopped and time.time() + need > DEADLINE:
            stopped.append(f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s")
            logger.warning(f"t1020 {stopped[0]}")
        return not stopped

    def clip(arm, stages, kind, seed, need, **more):
        """One pipeline call as one line of results.jsonl, a timed one of an arm kept as <arm>_s<seed>.mp4; None once
        the job's time no longer holds it."""
        if not fits(f"{arm}:{kind}:{seed}", need):
            return None
        state = fasth3_ab.host_state()
        out, rec, error = _gen(pipeline, mesh_device, CASES[seed])
        rec.update(state, arm=arm, kind=kind, seed=seed, ex=CASES[seed]["ex"], stage_steps=stages, **more)
        if error is None and kind == "timed":
            tag, t = f"{arm}_s{seed}", time.perf_counter()
            export_video_audio_yuv(out.video, str(ROOT / f"{tag}.tmp.mp4"), fps=out.fps,
                                   audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
            np.save(ROOT / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            os.replace(ROOT / f"{tag}.tmp.mp4", ROOT / f"{tag}.mp4")  # the mp4 marks the clip as kept
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3))
        del out
        write("results.jsonl", rec)
        if error is not None:
            raise error
        clips.append(rec)
        return rec

    state = fasth3_ab.host_state()
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    _spy_sol_steps(pipeline)
    write("setup.jsonl", {
        "kind": "load", "load_s": round(time.perf_counter() - t0, 3), "weights": pipeline._lowres_weights(),
        "transformer_file": str(pipeline.transformer_file), "sol_preset": pipeline._sol_preset(),
        "sol_schedule": repr(pipeline._requested_sol_schedule()), "trace_denoise": pipeline.trace_denoise,
        "trace_audio": pipeline.trace_audio, "ladder": list(pipeline.bucket_ladder),
        "default_requests": pipeline.lowres_default_requests(), "programs": mesh_device.num_program_cache_entries(),
        "arms": {arm: ARMS[arm][1] for arm in ONLY}, **state,
    })
    # the file is the one the cell was judged on, and the helper names the served request of its one default cell
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    assert pipeline.lowres_default_requests() == [REQUEST], pipeline.lowres_default_requests()

    # 1. a server's own full-resolution warm request, its audio decoded untraced; then the audio decode, eager and
    # only then captured: warmup()'s order and its flags, for the one length this job serves.
    channels = pipeline.audio_config["latent_channels"]
    pipeline._audio_warm_inputs = lambda: [torch.zeros(2, channels, audio_latent_num_frames(REQUEST["num_frames"]))]
    base_env = ARMS["dense"][1]
    os.environ.update(base_env)
    assert pipeline.lowres_default_requests() == [] and pipeline._requested_sol_schedule() is None
    trace_audio, lines = pipeline.trace_audio, []
    audio = {"kind": "audio", "trace_audio": trace_audio, **fasth3_ab.host_state()}
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    sink = None
    try:
        try:
            clip("dense", [4], "base", 0, NEED + 2 * COLD, base=True, env=base_env)
        finally:
            for k in base_env:
                del os.environ[k]
        sink = _kept(lines)
        before, t = (mesh_device.num_program_cache_entries(), CAPTURES[0]), time.perf_counter()
        if trace_audio and fits("audio warm", COLD):
            pipeline._warm_audio_decode()
            audio.update(warm_s=round(time.perf_counter() - t, 3), warm_programs_added=mesh_device.num_program_cache_entries() - before[0])
    finally:
        pipeline.trace_audio, pipeline._warming_audio_trace = trace_audio, False
        if sink is not None and "warm_s" not in audio:
            logger.remove(sink)
    if "warm_s" in audio:
        try:
            t = time.perf_counter()
            pipeline._capture_audio(trace_audio)
        finally:
            logger.remove(sink)
        audio.update(capture_s=round(time.perf_counter() - t, 3), capture_calls=CAPTURES[0] - before[1],
                     programs_added=mesh_device.num_program_cache_entries() - before[0], log=lines[:20])
    write("setup.jsonl", audio)

    # 2. the arms, each a block
    for arm in ONLY:
        stages, env = ARMS[arm][:2]
        todo = [seed for seed in SEEDS if not (ROOT / f"{arm}_s{seed}.mp4").exists()]
        if not todo:
            logger.info(f"t1020 arm {arm}: its clips are on disk, skipped")
            continue
        os.environ.update(env)
        try:
            recs = [clip(arm, stages, "warm", todo[0], NEED + COLD, env=env)]
            recs += [clip(arm, stages, "timed", seed, NEED, env=env, first_timed=seed == todo[0]) for seed in todo]
        finally:
            for k in env:
                del os.environ[k]
        if all(recs):
            (ROOT / f"arm-{arm}.done").write_text(f"job {JOB}\n")

    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t1020 done")
    # the claim, after everything is on disk: each arm ran the stages, the schedule and the sparse forwards its
    # switches name, and no timed clip compiled a program or captured a trace
    for rec in clips:
        if rec["kind"] == "base":
            continue
        _, _, line, schedule, sparse = ARMS[rec["arm"]]
        where = (rec["arm"], rec["kind"], rec["seed"])
        assert rec["lowres_line"] == line, (*where, rec["lowres_line"])
        assert len(rec["step_s"]) == 4, (*where, rec["step_s"])
        assert rec["sol_schedule"].startswith(schedule), (*where, rec["sol_schedule"])
        assert rec["sparse"] == sparse, (*where, rec["sparse"])
        if rec["kind"] == "timed":
            assert (rec["programs_added"], rec["capture_calls"]) == (0, 0), (*where, rec["programs_added"])
