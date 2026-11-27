# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t789 device driver (copied into the worktree for one broker job, removed after; never committed to the code branch).

10Eros-Max as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, t2v), one config per process: forwards
(eros8 = 9 grid points, eros4 = 5), clip length, arm (dense, or H3_SOL_ATTN=1) and MINIMAX_H3_LOWRES_STEPS=k
(unset = the default schedule); run789.sh sets the last two.
Gens: warm-ups at seed 0 until two in a row agree within 3% in wall time (at most T789_MAX_WARM: the first is cold
and eager, the next ones capture the trace of each resolution), then one timed gen per seed 0..T789_SEEDS-1.
Each gen is a line of results.jsonl: wall time (the pipeline call: text encode, denoise, decode; no export), the
pipeline's sections, the end of every denoise step counted from the start of the denoising section, and the pipeline's
own "denoise breakdown" (one per resolution stage), "packed sequence" and "VAE decode profile" lines.
Each timed gen also leaves t2v_fox_s<seed>.mp4 and t2v_fox_s<seed>.audio.npy.
A rerun skips the seeds already timed; `done.s<seeds>` marks the config complete.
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

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["T789_OUT"])
MODEL = os.environ["T789_MODEL"]
FRAMES = int(os.environ["T789_FRAMES"])
SEEDS = int(os.environ.get("T789_SEEDS", "3"))
MAX_WARM = int(os.environ.get("T789_MAX_WARM", "6"))
DEADLINE = float(os.environ["T789_DEADLINE"])  # epoch: no gen starts that would run past it
STEPS = {"eros8": 9, "eros4": 5}[MODEL]
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = ("denoise breakdown", "VAE decode profile", "packed sequence", "program cache misses")


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _gen(pipeline, seed):
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: any(k in r["message"] for k in KEEP),
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT, seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event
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
        "sections_s": {k: round(v, 4) for k, v in dur.items()},
        "section_start_s": {k: round(v - t0, 4) for k, v in start.items()},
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
    have = {r["seed"] for r in recs if r["kind"] == "timed"}
    todo = [seed for seed in range(SEEDS) if seed not in have]
    done = OUT / f"done.s{SEEDS}"
    if not todo:
        done.write_text("resumed with nothing left\n")
        return
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    env = {k: v for k, v in os.environ.items() if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES"))}
    est = [150.0]

    def run(seed, kind):
        if time.time() + 1.4 * est[0] > DEADLINE:
            raise _OutOfTime(f"seed {seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {est[0]:.0f} s")
        out, rec = _gen(pipeline, seed)
        est[0] = rec["wall_s"]
        if kind == "timed":
            tag = f"t2v_fox_s{seed}"
            export_video_audio_yuv(
                out.video,
                str(OUT / f"{tag}.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(OUT / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            rec["sampling_rate"] = int(out.sampling_rate)
        rec.update(kind=kind, seed=seed, model=MODEL, frames=FRAMES, steps=STEPS, env=env)
        rec.update(host=os.uname().nodename, utc=time.strftime("%F %T", time.gmtime()))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t789 gen {json.dumps(rec)}")
        return rec["wall_s"]

    try:
        prev = None
        for i in range(MAX_WARM):
            wall = run(0, "cold" if i == 0 else "warm")
            if prev is not None and abs(wall - prev) <= 0.03 * prev:
                break
            prev = wall
        for seed in todo:
            run(seed, "timed")
    except _OutOfTime as e:
        logger.warning(f"t789 out of time, a rerun resumes: {e}")
        return
    done.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t789 done")
