# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t926 device driver for the 10 s clip A/B of the sparse ring SDPA's balance planning (from t890's drive_t890.py;
clip926.sh copies it into the t926 worktree for one broker job and removes it after; never committed).

10Eros-Max v1.0 Turbo as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 8 forwards), 10 s (243
frames), Sol-Attn on as the card sets it (H3_SOL_ATTN=1 H3_SOL_TAU=1.13: every forward sparse). One process runs
ONE arm (T926_CLIP_ARM): `serial` (TT_T926_PLAN_SERIAL=1) or `group` (no such switch; best.env's lines are set by
clip926.sh for this arm only), on the arm's own kernel cache. A block is the arm's T926_CLIPS timed clips of seeds
0, 1, ...: the same seeds in every arm. fasth3_ab.plan puts one untimed clip in front of the timed ones, two at
the process start (its first two decodes are slow). A job that ends before the block does is followed by a job that
resumes it: the timed clips recorded (arm, block, kind "timed") are not run again.

Every clip is a line of T926_ROOT/results.jsonl: arm, block, kind, seed first, then wall_s, sections_s,
step_end_s, log (fasth3_ab's shape), host state, md5 of the video and of the audio (the arms' outputs must match),
the TT_T926_* switches of the process and the job. No clip is exported.
No clip starts that would run past T926_DEADLINE, except the first of the process.
"""

from __future__ import annotations

import hashlib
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

sys.path.insert(0, os.environ["T926_DIR"])  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402,F401
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402

FRAMES = int(os.environ.get("T926_FRAMES", "243"))
DEADLINE = float(os.environ["T926_DEADLINE"])  # epoch
ROOT = Path(os.environ["T926_ROOT"])
ARM, BLOCK, CLIPS = os.environ["T926_CLIP_ARM"], int(os.environ["T926_BLOCK"]), int(os.environ["T926_CLIPS"])
TEXT = json.loads(Path(os.environ["T926_PROMPTS"]).read_text())[os.environ.get("T926_PROMPT", "fox")]["render"]
STEPS = 9  # 8 forwards
SOLENV = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13"}
EST = dict(cold=100.0, timed=20.0)  # first guesses in seconds; a clip replaces the timed one


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith("TT_T926_")}


def _gen(pipeline, seed):
    marks, steps, lines = {}, [], []

    def on_event(event):
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    def wanted(r):
        m = r["message"]
        return fasth3_ab.keep(m) or "denoise breakdown" in m or m.startswith("attention:")

    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO", filter=wanted)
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


def _md5(output):
    """md5 of the frames and of the audio waveform, taken outside the timed call."""
    rec = {"md5_video": hashlib.md5(np.ascontiguousarray(np.asarray(output.video))).hexdigest()}
    try:
        rec["md5_audio"] = hashlib.md5(torch.as_tensor(output.audio[0]).float().cpu().numpy().tobytes()).hexdigest()
    except Exception as e:  # the video hash is the check
        rec["md5_audio_err"] = repr(e)[:120]
    return rec


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t926_clip(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    # the process runs the arm it was started for: the factory reads these switches when it builds a program
    assert ARM in ("serial", "group"), ARM
    assert (os.environ.get("TT_T926_PLAN_SERIAL") == "1") == (ARM == "serial"), f"arm {ARM}: {_switches()}"
    ROOT.mkdir(parents=True, exist_ok=True)
    log = ROOT / "results.jsonl"
    kept = sum(1 for r in _records() if (r["arm"], r["block"], r["kind"]) == (ARM, BLOCK, "timed"))
    todo = fasth3_ab.plan({ARM: [STEPS - 1]}, range(CLIPS), done=kept)
    logger.info(f"t926 arm {ARM} block {BLOCK}: {kept} of {CLIPS} timed clips kept, plan {[(c['kind'], c['seed']) for c in todo]}")
    if not todo:
        return
    os.environ.update(SOLENV)
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    est = dict(EST)
    for n, clip in enumerate(todo):
        need = est["cold"] if n == 0 else est["timed"] * 1.25 + 6
        if n and time.time() + need > DEADLINE:
            logger.warning(f"t926 out of time, a rerun resumes: {clip['kind']} s{clip['seed']}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        output, rec = _gen(pipeline, clip["seed"])
        if n:
            est["timed"] = rec["wall_s"]
        t = time.perf_counter()
        digest = _md5(output)
        del output
        row = {"arm": ARM, "block": BLOCK, "kind": clip["kind"], "seed": clip["seed"], **rec, **digest, **state}
        row.update(
            frames=FRAMES,
            steps=STEPS,
            stage_steps=[STEPS - 1],
            first=n == 0,
            sol=SOLENV,
            switches=_switches(),
            job=os.environ.get("T926_JOB", ""),
            host=os.uname().nodename,
            utc=time.strftime("%F %T", time.gmtime()),
            after_s=round(time.perf_counter() - t, 2),
        )
        with log.open("a") as f:
            f.write(json.dumps(row) + "\n")
        se = row["step_end_s"]
        logger.info(
            f"t926 clip {ARM} b{BLOCK} s{clip['seed']} {clip['kind']}: wall {row['wall_s']} s, first step {se[0]:.3f} s, "
            f"ms/step {[round(1000 * (b - a)) for a, b in zip(se, se[1:])]}, md5 {row['md5_video'][:8]}, after {row['after_s']} s"
        )
    logger.info(f"t926 arm {ARM} block {BLOCK}: the plan is run")
