# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t908 device driver (from t880's and t828's; copied into the job's snapshot tree for one broker job, removed
after; never committed to the code branch).

HyperFlow as sulphur serves it (base H3 + the HyperFlow 8-step LoRA, shifts 12 and 3, task t2va, yuv420, warmup
off, 1344x768, 8 forwards), one clip length per process (T908_FRAMES: 158 = 6 s, 243 = 10 s). Blocks, in this
order: text jobs (t2v) dense, hf3, em, then image jobs (fl2v: a first and a last frame) dense, hf3, em.
  dense  Sol off
  hf3    H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=3 on the pipeline's own "hyperflow" preset (tau 1.0, no sinks)
  em     H3_SOL_ATTN=1 H3_SOL_PRESET=10eros-max (tau 1.13, 3 dense steps, sinks on)
The pipeline reads H3_SOL_* per request. Run order from fasth3_ab.plan: each block behind one untimed clip (it
runs eager and recaptures the traces), two at the start of the process. Each gen, untimed too, is a line of
results.jsonl in fasth3_ab's shape (wall_s, sections_s, step_end_s, stage_steps, log, host state); `fasth3_ab.py
table` reads it and leaves out each block's first recorded clip, the untimed one. Timed clips are written as <arm>/<task>_s<seed>.mp4 and .npy (the waveform), outside the timed call.
A rerun skips the timed gens already recorded.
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
from PIL import Image

sys.path.insert(0, os.environ["T908_DIR"])
import fasth3_ab  # noqa: E402

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

FRAMES = int(os.environ["T908_FRAMES"])
SEEDS = [int(s) for s in os.environ.get("T908_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T908_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T908_ROOT"])
KEYS = Path(os.environ["T908_KEYS"])
STEPS = 9  # 8 forwards
PROMPT = (  # the Sol sheet's (#828)
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
SOL = {
    "dense": {},
    "hf3": {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "3"},
    "em": {"H3_SOL_ATTN": "1", "H3_SOL_PRESET": "10eros-max"},
}
# block -> forwards per stage (dense steps, then sparse)
TASKS = os.environ.get("T908_TASKS", "t2v,fl2v").split(",")
ARMS = os.environ.get("T908_ARMS", "dense,hf3,em").split(",")
STAGES = {f"{task}.{arm}": [8] if arm == "dense" else [3, 5] for task in TASKS for arm in ARMS}
# first guesses in seconds (#828's HyperFlow jobs on blx04): the process's first clip, a later block's first, a
# timed clip; a gen replaces them
EST = dict(first=95.0, opens=30.0, timed=15.0) if FRAMES <= 158 else dict(first=135.0, opens=40.0, timed=24.0)


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    os.environ.update(SOL[arm])


def _gen(pipeline, task, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    keys = {}
    if task == "fl2v":
        keys = {n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))}
    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO", filter=lambda r: fasth3_ab.keep(r["message"]))
    t = time.perf_counter()
    try:
        out = pipeline(
            PROMPT, seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event, **keys
        )
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    start = marks["denoising"][0]
    rec = {
        "wall_s": round(end - t, 4),
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {name: round(sum(m[1::2]) - sum(m[0::2]), 4) for name, m in marks.items()},
        "step_end_s": [round(s - start, 4) for s in steps],
        "log": lines,
    }
    return out, rec


def _write(output, stem):
    export_video_audio_yuv(
        output.video,
        f"{stem}.mp4",
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t908(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    todo = fasth3_ab.plan(STAGES, SEEDS, done=sum(r["kind"] == "timed" for r in _records()))
    if not todo:
        mark.write_text("resumed with nothing left\n")
        return
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        lora_path=os.environ["T908_LORA"],
        lora_strength=1.0,
        video_shift=12.0,
        audio_shift=3.0,
    )
    est, ran = dict(EST), 0
    for i, clip in enumerate(todo):
        block, seed, kind = clip["arm"], clip["seed"], clip["kind"]
        task, arm = block.split(".")
        opens = kind == "warm" and (i + 1 == len(todo) or todo[i + 1]["kind"] == "timed")
        # a block's first clip starts only if a timed one fits behind it
        need = est["first"] if ran == 0 else est["opens"] + est["timed"] if opens else est["timed"] * 1.3
        if time.time() + need > DEADLINE:
            logger.warning(f"t908 out of time, a rerun resumes: {block} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        _set_arm(arm)
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        output, rec = _gen(pipeline, task, seed)
        if ran == 0:
            pass  # the process's first clip pays the first captures: no guide to the rest
        elif opens:
            est["opens"] = max(est["opens"], rec["wall_s"])
        else:
            est["timed"] = rec["wall_s"]
        ran += 1
        if kind == "timed":
            stem = ROOT / arm / f"{task}_s{seed}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            _write(output, stem)
        rec.update(clip, **state)
        rec.update(task=task, sol_arm=arm, frames=FRAMES, steps=STEPS, stage_steps=STAGES[block], sol=SOL[arm], job=os.environ.get("T908_JOB", ""))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t908 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t908 done")
