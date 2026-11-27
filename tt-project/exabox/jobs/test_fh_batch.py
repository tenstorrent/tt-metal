# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Batched exabox device driver: one model load, many cells (tt-project/exabox/jobs/h3-batch.sh copies it into the
tree for one job and removes it after; never committed to the code branch).

10Eros-Max as sulphur serves it (t2va, yuv420, warmup off, 1344x768). For every arm in FH_BATCH_ARMS (dense, sol,
sol@<tau>): one cold generation (compiles and traces), then one timed generation per seed in FH_BATCH_SEEDS and repeat
in FH_BATCH_REPS. A cell is (arm, seed, repeat). Each finished cell is one line in $FH_OUT/batch-rows.jsonl with its
stage times, read from the pipeline's own log lines:
  wall = text encode + denoise + tail (VAE decode, audio, hand-back)
  denoise = preamble + first step + steady steps x ms/step + residue
A job that reaches its deadline stops before the next generation and leaves the plan open: the job script then exits
75 and the next job of the run (submit.sh --repeat N) skips the cells already in the rows file.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pytest
from loguru import logger

import ttnn  # noqa: F401  (the mesh_device fixture needs it loaded)
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

OUT = Path(os.environ["FH_OUT"])
ROWS = OUT / "batch-rows.jsonl"
ARMS = [a for a in os.environ.get("FH_BATCH_ARMS", "dense").split(",") if a]
SEEDS = [int(s) for s in os.environ.get("FH_BATCH_SEEDS", "0").split(",") if s]
REPS = int(os.environ.get("FH_BATCH_REPS", "1"))
FRAMES = int(os.environ.get("FH_BATCH_FRAMES", "158"))
STEPS = int(os.environ.get("FH_BATCH_STEPS", "9"))
CLIPS = os.environ.get("FH_BATCH_CLIPS", "1") == "1"
DEADLINE = float(os.environ.get("FH_DEADLINE", "0"))  # epoch; the job script's pytest timeout fires 60 s before it
PROMPT = os.environ.get("FH_BATCH_PROMPT") or (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
BREAKDOWN = re.compile(r"preamble ([\d.]+)s.*first step ([\d.]+)s \| steady ([\d.]+)s over (\d+) steps \((\d+) ms/step\)")
VAE = re.compile(r"VAE decode profile: ([\d.]+) s")
LINES: list[tuple[float, str]] = []


def _done():
    if not ROWS.exists():
        return set()
    return {(r["arm"], r["seed"], r["rep"]) for r in map(json.loads, filter(None, ROWS.read_text().splitlines()))}


def _short(need_s):
    return bool(DEADLINE) and time.time() + need_s > DEADLINE - 80


def _gen(pipeline, seed, request):
    """One generation and its stage times, from the pipeline's log lines of this call."""
    del LINES[:]
    t0, p0 = time.time(), time.perf_counter()
    out = pipeline(PROMPT, seed=seed, **request)
    wall = time.perf_counter() - p0
    row = {"wall_s": round(wall, 3)}
    packed = next((t for t, m in LINES if "packed sequence" in m), None)
    brk = next(((t, BREAKDOWN.search(m)) for t, m in LINES if "denoise breakdown" in m), None)
    vae = next((VAE.search(m) for _, m in LINES if "VAE decode profile" in m), None)
    miss = next((m for _, m in LINES if "program cache misses" in m), None)
    if packed and brk and brk[1]:
        pre, first, steady = (float(brk[1].group(i)) for i in (1, 2, 3))
        n, ms = int(brk[1].group(4)), int(brk[1].group(5))
        denoise = brk[0] - packed
        row.update(
            encode_s=round(packed - t0, 3),
            denoise_s=round(denoise, 3),
            tail_s=round(t0 + wall - brk[0], 3),
            preamble_s=pre,
            first_step_s=first,
            steady_steps=n,
            ms_per_step=ms,
            steady_s=steady,
            denoise_residue_s=round(denoise - pre - first - n * ms / 1e3, 3),
        )
    if vae:
        row["vae_s"] = float(vae.group(1))
    if miss:
        row["cache_misses"] = miss.split("misses:", 1)[-1].strip()
    return out, row


def _write(output, name):
    (OUT / "mp4").mkdir(parents=True, exist_ok=True)
    mp4 = OUT / "mp4" / f"{name}.mp4"
    export_video_audio_yuv(
        output.video, str(mp4), fps=output.fps, audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate)
    )
    logger.info(f"fh-batch wrote {mp4}")


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_fh_batch(mesh_device):
    logger.add(lambda m: LINES.append((m.record["time"].timestamp(), m.record["message"])), level="INFO", format="{message}")
    cells = [(a, s, r) for a in ARMS for s in SEEDS for r in range(REPS)]
    todo = [c for c in cells if c not in _done()]
    logger.info(f"fh-batch plan: {len(cells)} cells, {len(cells) - len(todo)} done before this job")
    if todo:
        t = time.perf_counter()
        os.environ.pop("H3_SOL_ATTN", None)
        os.environ.pop("H3_SOL_TAU", None)
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va",
            vae_output_type="yuv420",
            warmup=False,
        )
        logger.info(f"fh-batch model load {time.perf_counter() - t:.1f} s")
        request = dict(num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS)
        cold, last, stop = 0.0, 15.0, False
        for arm in ARMS:
            arm_todo = [c for c in todo if c[0] == arm]
            if not arm_todo:
                continue
            if _short(1.2 * cold):
                logger.warning(f"fh-batch out of time before arm {arm} (last cold generation {cold:.0f} s)")
                break
            os.environ.pop("H3_SOL_ATTN", None)
            os.environ.pop("H3_SOL_TAU", None)
            if arm.startswith("sol"):
                os.environ["H3_SOL_ATTN"] = "1"
                if "@" in arm:
                    os.environ["H3_SOL_TAU"] = arm.split("@")[1]
            t = time.perf_counter()
            out, row = _gen(pipeline, arm_todo[0][1], request)
            cold = time.perf_counter() - t
            logger.info(f"fh-batch cold generation arm={arm} {cold:.1f} s {json.dumps(row)}")
            for _, seed, rep in arm_todo:
                if _short(1.5 * last + 5):
                    logger.warning(f"fh-batch out of time before arm={arm} seed={seed} rep={rep}")
                    stop = True
                    break
                out, row = _gen(pipeline, seed, request)
                last = row["wall_s"]
                row = dict(arm=arm, seed=seed, rep=rep, frames=FRAMES, steps=STEPS, **row)
                row.update(job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"))
                with ROWS.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    os.fsync(f.fileno())
                logger.info(f"fh-batch row {json.dumps(row)}")
                if CLIPS and rep == REPS - 1:
                    _write(out, f"{arm.replace('@', '_tau')}_f{FRAMES}_s{seed}")
            if stop:
                break
        os.environ.pop("H3_SOL_ATTN", None)
        os.environ.pop("H3_SOL_TAU", None)
    logger.info(f"fh-batch plan done: {len([c for c in cells if c in _done()])} of {len(cells)} cells")
