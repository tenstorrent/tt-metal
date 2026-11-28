# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t985 device check of the 10Eros-Max v1.0 Turbo 10 s 4-forward low-res default (from t985's drive_t985.py, the
first-request proof of the warm-up landing). Copied into the job's tree snapshot for one broker job, removed after;
never committed to the code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run985.sh) with warmup=False, yuv420,
1344x768, the bucketed path on the five-rung ladder of t985, no H3_SOL_* and no MINIMAX_H3_LOWRES_* set but where a
row says so. Every pipeline call is one line of results.jsonl:
  1. `base`: the full-resolution request of the default cell (MINIMAX_H3_LOWRES_STEPS=0), as a server's own warm
     requests run it. Its audio is decoded untraced, then `audio`: the audio decode of the served lengths warmed and
     captured, in the order `warmup()` has before its low-res requests.
  2. `loop`: `for r in pipeline.lowres_default_requests(): pipeline(prompt, seed=0, **r)`, twice on a traced denoise,
     as `warmup()` ends with: the warm-up seconds the new default adds.
  3. `served`, seed 1, in the order of CELLS: 10 s at 4 forwards with the variable unset (the first request after the
     warm-up: it must log the low-res line, add no program and capture no trace), the same with
     MINIMAX_H3_LOWRES_STEPS=0, 6 s at 4 forwards and 10 s at 8 forwards (no default row on this file: no low-res
     line). A cell that neither `base` nor `loop` ran is run twice first (`warm`), so its served line is a steady one.
A step that no longer fits the job's time stops the run (`stopped`); lines written so far stay.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest
import torch
from loguru import logger

sys.path.insert(0, os.environ["T985_DIR"])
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

ROOT = Path(os.environ["T985_ROOT"])
DEADLINE = float(os.environ["T985_DEADLINE"])
TEXT = json.loads(Path(os.environ["T985_PROMPTS"]).read_text())["fox"]["render"]
JOB = os.environ.get("T985_JOB", "")
F6, F10 = 158, 243  # frames of the 6 and 10 s clips
LADDER = (21760, 33536, 48896, 76800, 120320)  # low-res and full rungs of the 6 and 10 s clips, and the top rung
# served cells, in the order they run: (tag, frames, grid points, low-res by default, environment of the request)
CELLS = [
    ("eros-10s-4f-unset", F10, 5, True, {}),
    ("eros-10s-4f-off", F10, 5, False, {LOWRES_STEPS_ENV: "0"}),
    ("eros-6s-4f", F6, 5, False, {}),
    ("eros-10s-8f", F10, 9, False, {}),
]
KEEP = ("low-res", "packed sequence", "adaLN tables", "program cache misses", "captur", "warmed", "VAE decode profile")
NEED = {F6: 30, F10: 45}  # seconds a warm request may take, for the deadline check
COLD = 60  # more for a request that compiles
CAPTURES = [0]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _count_captures():
    """Count every trace capture of the process: tracing.py calls ttnn.begin_trace_capture once per device."""
    begin = ttnn.begin_trace_capture

    def counted(*args, **kwargs):
        CAPTURES[0] += 1
        return begin(*args, **kwargs)

    ttnn.begin_trace_capture = counted


def _kept(lines):
    return logger.add(
        lambda m: lines.append(m.record["message"][:300]),
        level="INFO",
        filter=lambda r: any(k in r["message"] for k in KEEP) or fasth3_ab.keep(r["message"]),
    )


def _gen(pipeline, mesh_device, request, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        name = type(event).__name__
        if name == "DenoiseStep":
            steps.append(now)
        elif name in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    sink = _kept(lines)
    before = (mesh_device.num_program_cache_entries(), sorted(pipeline._buckets), CAPTURES[0])
    error = None
    t = time.perf_counter()
    try:
        pipeline(TEXT, seed=seed, on_event=on_event, **request)
    except Exception as e:  # recorded, then raised by the caller
        error = e
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    after = (mesh_device.num_program_cache_entries(), sorted(pipeline._buckets), CAPTURES[0])
    start = marks.get("denoising", [t])[0]
    rec = {
        "wall_s": round(end - t, 3),
        "to_denoise_s": round(start - t, 3),  # the prompt encode before the first forward
        "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "programs": [before[0], after[0]],
        "programs_added": after[0] - before[0],
        "rungs": after[1],
        "rungs_added": len(after[1]) - len(before[1]),
        "capture_calls": after[2] - before[2],
        "misses": dict(pipeline.last_program_cache_misses),
        "lowres_line": next((line for line in lines if "low-res" in line), None),
        "sol_schedule": repr(pipeline._sol_schedule),  # the Sol-Attn schedule the request ended on
        "log": lines[:60],
    }
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:600]
    return rec, error


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t985(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log = ROOT / "results.jsonl"
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    _count_captures()
    cells, served, stopped = CELLS, [], []

    def write(rec):
        rec.update(job=JOB)
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        logger.info(f"t985 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")

    def fits(tag, need):
        if not stopped and time.time() + need > DEADLINE:
            stopped.append(f"out of time before {tag}: {DEADLINE - time.time():.0f} s left, needs about {need} s")
            logger.warning(f"t985 {stopped[0]}")
        return not stopped

    def run(kind, tag, request, need, seed, **more):
        """One pipeline call as one line; None once the job's time no longer holds it."""
        if not fits(tag, need):
            return None
        state = fasth3_ab.host_state()
        rec, error = _gen(pipeline, mesh_device, request, seed)
        rec.update(state, kind=kind, tag=tag, request=request, **more)
        write(rec)
        if error is not None:
            raise error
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
    runs = 2 if pipeline.trace_denoise else 1  # as warmup() runs each request
    frames_of = {frames: (tag, points) for tag, frames, points, lowres, _ in cells if lowres}
    requests = [r for r in pipeline.lowres_default_requests() if r["num_frames"] in frames_of]
    write({
        "kind": "load", "tag": "load", "load_s": round(time.perf_counter() - t0, 3),
        "weights": pipeline._lowres_weights(), "transformer_file": str(pipeline.transformer_file),
        "sol_preset": pipeline._sol_preset(), "sol_schedule": repr(pipeline._requested_sol_schedule()),
        "trace_denoise": pipeline.trace_denoise,
        "trace_audio": pipeline.trace_audio, "ladder": list(pipeline.bucket_ladder),
        "all_default_requests": pipeline.lowres_default_requests(), "requests": requests,
        "programs": mesh_device.num_program_cache_entries(), **state,
    })
    # the file is the one the cell was judged on, and the helper names the served request of its one default cell
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    assert pipeline.lowres_default_requests() == requests, pipeline.lowres_default_requests()
    assert sorted(requests, key=lambda r: r["num_frames"]) == [
        dict(num_frames=frames, height=768, width=1344, num_inference_steps=points)
        for frames, (tag, points) in sorted(frames_of.items())
    ], requests

    # 1. a server's own full-resolution warm requests of the same shapes, their audio decoded untraced; then the
    # audio decode, eager and only then captured: warmup()'s order and its flags. The audio row covers the lengths
    # this plan serves, not the 12 served lengths warmup() takes: job 095 spent 4 min of its 600 s on 10 of them.
    channels, lengths = pipeline.audio_config["latent_channels"], sorted({frames for _, frames, _, _, _ in cells})
    pipeline._audio_warm_inputs = lambda: [torch.zeros(2, channels, audio_latent_num_frames(n)) for n in lengths]
    os.environ[LOWRES_STEPS_ENV] = "0"
    assert pipeline.lowres_default_requests() == []
    trace_audio, lines = pipeline.trace_audio, []
    audio = {"kind": "audio", "tag": "audio", "trace_audio": trace_audio, "frames": lengths, **fasth3_ab.host_state()}
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    sink = None
    try:
        for i, request in enumerate(requests):
            for n in range(runs):
                run("base", f"base:{frames_of[request['num_frames']][0]}:{n}", request, NEED[request["num_frames"]] + (2 if i + n == 0 else 1) * COLD, 0)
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
    write(audio)

    warmed = [(request, "0") for request in requests]  # what `base` ran: (request, MINIMAX_H3_LOWRES_STEPS)

    # 2. the loop warmup() ends with
    for request in requests:
        for n in range(runs):
            run("loop", f"loop:{frames_of[request['num_frames']][0]}:{n}", request, NEED[request["num_frames"]] + COLD, 0)
        warmed.append((request, None))

    # 3. the served cells; the first is the first request after the warm-up
    for tag, frames, points, lowres, env in cells:
        request = dict(num_frames=frames, height=768, width=1344, num_inference_steps=points)
        os.environ.update(env)
        try:
            if (request, env.get(LOWRES_STEPS_ENV)) not in warmed:
                for n in range(runs):
                    run("warm", f"warm:{tag}:{n}", request, NEED[frames] + points * 3 + COLD, 0)
            rec = run("served", tag, request, NEED[frames] + points * 3, 1, lowres=lowres, forwards=points - 1, env=env)
        finally:
            for k in env:
                del os.environ[k]
        if rec is not None:
            served.append(rec)

    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    else:
        (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info("t985 done")
    # the claim, after everything is on disk: the warm-up request ran the default cell, so its first served request
    # compiles and captures nothing; with the off switch, and in a cell with no default row, all is full resolution
    for rec in served:
        assert (rec["lowres_line"] is not None) == rec["lowres"], rec["tag"]
        if rec["lowres"]:
            assert (rec["programs_added"], rec["capture_calls"]) == (0, 0), rec["tag"]
