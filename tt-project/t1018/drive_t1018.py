# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1018 device run of Sol-Attn on the full-resolution forward that follows the low-res forwards: 10Eros-Max v1.0
Turbo, 10 s text at 4 forwards (t1006's drive_t1006.py, run as its job 276 ran it: run1018.sh sets the `land` arms,
`sol` with no switch set and `def` with H3_SOL_COUNT_LOWRES=0). Copied into the job's tree snapshot for one broker
job, removed after; never committed to the code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run1018.sh) with warmup=False, yuv420,
1344x768, 10 s (243 frames) at 4 forwards, the bucketed path on t985's five-rung ladder, no H3_SOL_* and no
MINIMAX_H3_LOWRES_* set but where an arm says so. One clip length only.
  1. `base`: the full-resolution request (MINIMAX_H3_LOWRES_STEPS=0), as a server's own warm requests run it, its
     audio decoded untraced; then the audio decode warmed and captured, in the order `warmup()` has (setup.jsonl).
     Its 4th forward is past the preset's 3 dense steps: the sparse full-resolution programs compile here.
  2. The arms as blocks (#866), each one untimed clip and then seeds 0-4 of cases-cam.json (a pan on even seeds, a
     tracking shot on odd ones), timed and exported as mp4 through the served yuv route (results.jsonl):
     `def`   T1018_DEF_ENV (JSON, default {}): today's default, 3 low-res forwards and a dense full-resolution one.
     `sol`   T1018_SOL_ENV (JSON, default {"H3_SOL_COUNT_LOWRES": "1"}): the full-resolution forward counts as step
             3 of the Sol-Attn schedule and runs sparse.
     `full`  MINIMAX_H3_LOWRES_STEPS=0: every forward at full resolution (3 dense, the 4th sparse by the preset).
     T1018_ARMS (e.g. "sol,def") runs only those arms, in that order.
`def` and `sol` share their step schedules; with `full` the arms need 72 AdaLN rows: they fit the tables' 128.
Each clip records which Sol-Attn step every forward counted as and whether it ran dense (`sol_steps`). An arm whose
clips are all on disk leaves `arm-<name>.done`, and a seed whose mp4 exists is skipped: a job resubmitted after a
preempt resumes. A step that no longer fits the job's time stops the run (`stopped`); lines written so far stay.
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

sys.path.insert(0, os.environ["T1018_DIR"])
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

ROOT = Path(os.environ["T1018_ROOT"])
DEADLINE = float(os.environ["T1018_DEADLINE"])
CASES = {case["seed"]: case for case in json.loads(Path(os.environ["T1018_CASES"]).read_text())}
JOB = os.environ.get("T1018_JOB", "")
SEEDS = range(5)
REQUEST = dict(num_frames=243, height=768, width=1344, num_inference_steps=5)  # 10 s, 4 forwards
LADDER = (21760, 33536, 48896, 76800, 120320)  # t985's: the low-res and full rungs of the 10 s clip among them
LINE = "low-res first stage: 3 of 4 forwards at latent 32x56"
DENSE, SPARSE = True, False
# arm -> (forwards per stage, environment of its requests, its low-res line, (Sol-Attn step, dense) of each forward)
ARMS = {
    "def": ([3, 1], json.loads(os.environ.get("T1018_DEF_ENV", "{}")), LINE, [(0, DENSE), (1, DENSE), (2, DENSE), (0, DENSE)]),
    "sol": ([3, 1], json.loads(os.environ.get("T1018_SOL_ENV", '{"H3_SOL_COUNT_LOWRES": "1"}')), LINE, [(0, DENSE), (1, DENSE), (2, DENSE), (3, SPARSE)]),
    "full": ([4], {LOWRES_STEPS_ENV: "0"}, None, [(0, DENSE), (1, DENSE), (2, DENSE), (3, SPARSE)]),
}
ONLY = [a for a in os.environ.get("T1018_ARMS", "").split(",") if a]
KEEP = ("low-res", "packed sequence", "adaLN tables", "program cache misses", "captur", "warmed", "VAE decode profile")
NEED, COLD = 45, 60  # seconds a warm request may take for the deadline check, and more for one that compiles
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
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        name = type(event).__name__
        if name == "DenoiseStep":
            steps.append(now)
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
        "lowres_line": next((line for line in lines if "low-res" in line), None),
        "log": lines[:60],
    }
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:600]
    return out, rec, error


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1018(mesh_device):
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
        logger.info(f"t1018 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")

    def fits(tag, need):
        if not stopped and time.time() + need > DEADLINE:
            stopped.append(f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s")
            logger.warning(f"t1018 {stopped[0]}")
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
        "arms": {arm: env for arm, (_, env, _, _) in ARMS.items()}, **state,
    })
    # the file is the one the cell was judged on, and the helper names the served request of its one default cell
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    assert pipeline.lowres_default_requests() == [REQUEST], pipeline.lowres_default_requests()

    # 1. a server's own full-resolution warm request, its audio decoded untraced; then the audio decode, eager and
    # only then captured: warmup()'s order and its flags, for the one length this job serves.
    channels = pipeline.audio_config["latent_channels"]
    pipeline._audio_warm_inputs = lambda: [torch.zeros(2, channels, audio_latent_num_frames(REQUEST["num_frames"]))]
    os.environ[LOWRES_STEPS_ENV] = "0"
    assert pipeline.lowres_default_requests() == []
    trace_audio, lines = pipeline.trace_audio, []
    audio = {"kind": "audio", "trace_audio": trace_audio, **fasth3_ab.host_state()}
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    sink = None
    try:
        clip("full", [4], "base", 0, NEED + 2 * COLD, base=True)
        del os.environ[LOWRES_STEPS_ENV]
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
    for arm in ONLY or ARMS:
        stages, env, line, _ = ARMS[arm]
        todo = [seed for seed in SEEDS if not (ROOT / f"{arm}_s{seed}.mp4").exists()]
        if not todo:
            logger.info(f"t1018 arm {arm}: its clips are on disk, skipped")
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
        logger.info("t1018 done")
    # the claim, after everything is on disk: each arm ran the stages and the Sol-Attn steps its switch names, and
    # no timed clip of `def` or `sol` compiled a program or captured a trace
    for rec in clips:
        if rec["kind"] == "base":
            continue
        _, _, line, sol_steps = ARMS[rec["arm"]]
        assert rec["lowres_line"] == line, (rec["arm"], rec["kind"], rec["seed"], rec["lowres_line"])
        assert len(rec["step_s"]) == 4, (rec["arm"], rec["step_s"])
        assert [tuple(s) for s in rec["sol_steps"]] == sol_steps, (rec["arm"], rec["kind"], rec["seed"], rec["sol_steps"])
        if rec["arm"] != "full" and rec["kind"] == "timed":
            assert (rec["programs_added"], rec["capture_calls"]) == (0, 0), (rec["arm"], rec["seed"], rec["programs_added"])
