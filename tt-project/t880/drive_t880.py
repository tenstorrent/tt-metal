# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t880 device driver (from t863's; copied into the task's own worktree for one broker job, removed after; never
committed to the code branch).

10Eros-Max v1.0 Turbo as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 8 forwards), one clip length
per process (T880_FRAMES: 158 = 6 s, 243 = 10 s), one prompt, text jobs only. Three arms as blocks, in this order:
dense (Sol off), card13 (the card's setting: the preset with H3_SOL_DENSE_STEPS=2) and preset (H3_SOL_ATTN=1
H3_SOL_PRESET=10eros-max and nothing else: the shipped setting, by name). The pipeline reads H3_SOL_* per request.

Run order from fasth3_ab.plan, with every block behind two untimed clips: the first after a change of Sol schedule
runs eager and recaptures the traces, the second is the first traced one. Each gen is a line of results.jsonl in
fasth3_ab's shape (wall_s, sections_s, step_end_s, stage_steps, log, host state); `fasth3_ab.py table` reads it.
Timed clips are written as <arm>/<prompt>_s<seed>.mp4 and .npy (the waveform), outside the timed call.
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

sys.path.insert(0, os.environ["T880_DIR"])
import fasth3_ab  # noqa: E402

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

FRAMES = int(os.environ["T880_FRAMES"])
SEEDS = [int(s) for s in os.environ.get("T880_SEEDS", "0,1").split(",")]
REPS = int(os.environ.get("T880_REPS", "1"))
DEADLINE = float(os.environ["T880_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T880_ROOT"])
PROMPT = os.environ.get("T880_PROMPT", "fox")
TEXT = json.loads(Path(os.environ["T880_PROMPTS"]).read_text())[PROMPT]["render"]
STEPS = 9  # 8 forwards
PRESET = {"H3_SOL_ATTN": "1", "H3_SOL_PRESET": "10eros-max"}
SOL = {"dense": {}, "card13": dict(PRESET, H3_SOL_DENSE_STEPS="2"), "preset": PRESET}
STAGES = {"dense": [8], "card13": [2, 6], "preset": [3, 5]}  # forwards per stage: dense steps, then sparse
# first guesses in seconds (t863 on blx04 at 6 s; 10 s scaled); a gen replaces them
EST = dict(cold=50.0, timed=12.0) if FRAMES <= 158 else dict(cold=100.0, timed=20.0)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _plan(done):
    """fasth3_ab's order with two untimed clips in front of every block: "cold" (eager, recaptures), then "warm"."""
    out = []
    for clip in fasth3_ab.plan(STAGES, SEEDS, reps=REPS, done=done):
        if clip["kind"] == "warm":
            if out and out[-1]["kind"] != "timed" and out[-1]["arm"] == clip["arm"]:
                continue  # the process's second untimed clip: every block gets two below
            out += [dict(clip, kind="cold"), dict(clip)]
        else:
            out.append(clip)
    return out


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    os.environ.update(SOL[arm])


def _gen(pipeline, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO", filter=lambda r: fasth3_ab.keep(r["message"]))
    t = time.perf_counter()
    try:
        out = pipeline(TEXT, seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event)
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
def test_t880(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    todo = _plan(sum(r["kind"] == "timed" for r in _records()))
    if not todo:
        mark.write_text("resumed with nothing left\n")
        return
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    est = dict(EST)
    for clip in todo:
        arm, seed, kind = clip["arm"], clip["seed"], clip["kind"]
        need = est["cold"] + est["timed"] if kind == "cold" else est["timed"] * 1.4
        if time.time() + need > DEADLINE:
            logger.warning(f"t880 out of time, a rerun resumes: {arm} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        _set_arm(arm)
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        output, rec = _gen(pipeline, seed)
        if kind == "cold":
            est["cold"] = max(est["cold"], rec["wall_s"])  # a Sol block captures more than the dense one
        else:
            est["timed"] = rec["wall_s"]
        if kind == "timed":
            stem = ROOT / arm / f"{PROMPT}_s{seed}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            if not Path(f"{stem}.mp4").exists():  # a second rep of a seed is the same clip
                _write(output, stem)
        rec.update(clip, **state)
        rec.update(prompt=PROMPT, frames=FRAMES, steps=STEPS, stage_steps=STAGES[arm], sol=SOL[arm], job=os.environ.get("T880_JOB", ""))
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t880 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t880 done")
