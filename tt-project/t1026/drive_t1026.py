# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1026 device job (a copy of t1022's drive_t1022.py: only the arm table, the case key and the clip name differ):
the user's old test cases (cases.json: 4 prompts x seeds 42-44, keyed ex<case>_s<seed>) on the same model, request and
snapshot, arms D (H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0: every forward dense at full resolution), F
(MINIMAX_H3_LOWRES_STEPS=0 only: full resolution, Sol-Attn on the last forward by default), T (no switch: t1022's arm
A) and S (H3_SOL_COUNT_LOWRES=1: t1022's arm S). Clips are kept as <arm>_ex<case>_s<seed>.mp4. The path proof of T
and S is t1022's, asserted; what D and F are expected to show is checked the same way but a mismatch is written to
proof-mismatch.jsonl and logged, not raised. The rest of this text is t1022's.

t1022 device job: the first-2 low-res default of the 10Eros-Max v1.0 Turbo 10 s text cell at 4 forwards, as the
head runs it with no switch set, and the same with the full-resolution stage counting the low-res forwards for
Sol-Attn (from t1022's drive_t1022.py). Copied into the job's tree snapshot for one broker job, removed after; never
committed to the code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run1022.sh) with warmup=False, yuv420,
1344x768, 10 s (243 frames) at 4 forwards, the bucketed path on t985's five-rung ladder, no H3_SOL_* and no
MINIMAX_H3_LOWRES_* set but where an arm says so. One clip length only.
  1. `base`: the dense full-resolution request (H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0), which compiles its
     programs, its audio decoded untraced; then the audio decode warmed and captured, in the order `warmup()` has
     (setup.jsonl).
  2. The arms as blocks (#866), each one untimed clip and then its seeds of cases.json (one camera-move prompt a
     seed), timed and exported as mp4 through the served yuv route (results.jsonl):
     `A` no switch: the head's default, 2 low-res forwards (896x512), then 2 dense full-resolution forwards. Seeds
         0, 1, 2, 3, 5, 7, 8, 16: the same request as t1022's arm T (blx04 jobs 395 and 409), which set the two
         low-res switches by hand.
     `S` H3_SOL_COUNT_LOWRES=1 only: the full-resolution stage counts the 2 low-res forwards, so forward 4 runs
         sparse (Sol-Attn) and forward 3 dense. Seeds 0-19.
The arms and the base request need at most 108 AdaLN rows together: they fit the tables' 128 (fasth3_ab.py rows).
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

sys.path.insert(0, os.environ["T1022_DIR"])
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import (  # noqa: E402
    EROS_MAX_V1_TURBO,
    LOWRES_STEPS_ENV,
    MiniMaxH3Pipeline,
    audio_latent_num_frames,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ROOT = Path(os.environ["T1022_ROOT"])
DEADLINE = float(os.environ["T1022_DEADLINE"])
CASES = {f"{case['ex']}_s{case['seed']}": case for case in json.loads(Path(os.environ["T1022_CASES"]).read_text())}
KEYS = list(CASES)  # ex<case>_s<seed>, in the file's order
JOB = os.environ.get("T1022_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344, num_inference_steps=5)  # 10 s, 4 forwards
LADDER = (21760, 33536, 48896, 76800, 120320)  # t985's: the low-res and full rungs of the 10 s clip among them
LINE = "low-res first stage: 2 of 4 forwards at latent 32x56"
BASE_ENV = {"H3_SOL_ATTN": "0", LOWRES_STEPS_ENV: "0"}  # every forward dense at full resolution
# arm -> (stage steps, environment of its requests, the low-res line expected, the Sol-Attn step and dense flag of
# each of the last two forwards (None: not checked), sparse per forward, whether a mismatch is raised)
ARMS = {
    "D": ([4], BASE_ENV, None, None, [False] * 4, False),
    "F": ([4], {LOWRES_STEPS_ENV: "0"}, None, [[2, True], [3, False]], [False, False, False, True], False),
    "T": ([2, 2], {}, LINE, [[0, True], [1, True]], [False] * 4, True),  # t1022's arm A
    "S": ([2, 2], {"H3_SOL_COUNT_LOWRES": "1"}, LINE, [[2, True], [3, False]], [False, False, False, True], True),
}
ONLY = [a for a in os.environ.get("T1022_ARMS", "D,F,T,S").split(",") if a]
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
def test_t1022(mesh_device):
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
        logger.info(f"t1022 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")

    def fits(tag, need):
        if not stopped and time.time() + need > DEADLINE:
            stopped.append(f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s")
            logger.warning(f"t1022 {stopped[0]}")
        return not stopped

    def clip(arm, stages, kind, key, need, **more):
        """One pipeline call as one line of results.jsonl, a timed one of an arm kept as <arm>_ex<case>_s<seed>.mp4;
        None once the job's time no longer holds it."""
        if not fits(f"{arm}:{kind}:{key}", need):
            return None
        state = fasth3_ab.host_state()
        out, rec, error = _gen(pipeline, mesh_device, CASES[key])
        rec.update(state, arm=arm, kind=kind, key=key, seed=CASES[key]["seed"], ex=CASES[key]["ex"], stage_steps=stages, **more)
        if error is None and kind == "timed":
            tag, t = f"{arm}_{key}", time.perf_counter()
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
    base_env = BASE_ENV
    os.environ.update(base_env)
    assert pipeline.lowres_default_requests() == [] and pipeline._requested_sol_schedule() is None
    trace_audio, lines = pipeline.trace_audio, []
    audio = {"kind": "audio", "trace_audio": trace_audio, **fasth3_ab.host_state()}
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    sink = None
    try:
        try:
            clip("dense", [4], "base", KEYS[0], NEED + 2 * COLD, base=True, env=base_env)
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
        todo = [key for key in KEYS if not (ROOT / f"{arm}_{key}.mp4").exists()]
        if not todo:
            logger.info(f"t1022 arm {arm}: its clips are on disk, skipped")
            continue
        os.environ.update(env)
        try:
            recs = [clip(arm, stages, "warm", todo[0], NEED + COLD, env=env)]
            recs += [clip(arm, stages, "timed", key, NEED, env=env, first_timed=key == todo[0]) for key in todo]
        finally:
            for k in env:
                os.environ.pop(k, None)
        if all(recs):
            (ROOT / f"arm-{arm}.done").write_text(f"job {JOB}\n")

    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t1022 done")
    # the claim, after everything is on disk: T and S ran 2 low-res forwards and 2 at full resolution, D and F 4 at
    # full resolution with no low-res line, the full-resolution ones counted and sparse as the arm's switches name,
    # and no timed clip compiled a program or captured a trace. T and S: raised (t1022's proof); D and F: recorded.
    for rec in clips:
        if rec["kind"] == "base":
            continue
        _, _, lowres, fullres, sparse, hard = ARMS[rec["arm"]]
        checks = [("lowres_line", rec["lowres_line"], lowres), ("forwards", len(rec["step_s"]), 4), ("sparse", rec["sparse"], sparse)]
        if fullres is not None:
            checks += [("sol_schedule", rec["sol_schedule"].startswith("SolSchedule"), True), ("sol_steps", rec["sol_steps"][-2:], fullres)]
        if rec["kind"] == "timed":
            checks.append(("compiled", [rec["programs_added"], rec["capture_calls"]], [0, 0]))
        for name, got, want in checks:
            if got == want:
                continue
            miss = {"arm": rec["arm"], "kind": rec["kind"], "key": rec["key"], "check": name, "got": got, "want": want,
                    "sol_schedule": rec["sol_schedule"], "sol_steps": rec["sol_steps"], "sparse": rec["sparse"]}
            assert not hard, miss
            write("proof-mismatch.jsonl", miss)
