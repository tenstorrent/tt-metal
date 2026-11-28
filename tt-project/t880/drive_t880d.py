# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t880 device smoke of the default (copied into the task's worktree for one broker job, removed after; never
committed to the code branch).

10Eros-Max v1.0 Turbo as sulphur serves it (v1t, task t2va, yuv420, warmup off, 1344x768, 8 forwards), one process,
the fox prompt. A plan (T880_PLAN) is a list of gens in order, first with no H3_SOL_* set (arm `preset`: the default),
then with H3_SOL_ATTN=0 (arm `dense`: the off switch):
- `default`: 6 s (158 frames) cold, warm, seeds 0 and 1; 10 s (243) cold, warm, seed 0; 6 s and 10 s again (a change
  of length must recapture nothing); off: 6 s cold, warm, seeds 0 and 1.
- `short`: 5 s (124) and 4 s (107), each cold, warm, seeds 0 and 1; off: the same.
Each gen is a line of results.jsonl (wall_s, step_s, the "attention:" log lines); the seed clips are written as
f<frames>/<arm>/fox_s<seed>.mp4 and .npy (the layout task 863's audio measurement reads). The checks run after the
last gen: the default logs Sol-Attn with the preset; a clip of up to 158 frames runs 3 dense and 5 sparse forwards; a
longer one runs 8 dense ones; a clip after a change of length takes the time of the one before it; the off switch
runs the dense ring. A rerun starts over: the order is the test.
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

ROOT = Path(os.environ["T880_ROOT"])
DEADLINE = float(os.environ["T880_DEADLINE"])
TEXT = json.loads(Path(os.environ["T880_PROMPTS"]).read_text())["fox"]["render"]
STEPS = 9  # 8 forwards


def _block(arm, frames, seeds=(0, 1)):
    # (tag, arm, frames, seed, written); the cold and warm gens are seed 0, unwritten
    return [(f"{arm}{frames}.{kind}", arm, frames, seed, kind[0] == "s")
            for kind, seed in [("cold", 0), ("warm", 0), *((f"s{seed}", seed) for seed in seeds)]]


PLANS = {
    "default": [*_block("preset", 158), *_block("preset", 243, seeds=(0,)), ("preset158.back", "preset", 158, 0, False),
                ("preset243.back", "preset", 243, 0, False), *_block("dense", 158)],
    "short": [*_block("preset", 124), *_block("preset", 107), *_block("dense", 124), *_block("dense", 107)],
}
PLAN = PLANS[os.environ["T880_PLAN"]]
DEFAULT_MAX_FRAMES = 158


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _gen(pipeline, frames, seed):
    steps, lines, start = [], [], []

    def on_event(event):
        now = time.perf_counter()
        kind = type(event).__name__
        if kind == "DenoiseStep":
            steps.append(now)
        elif kind == "SectionStart" and event.name == "denoising":
            start.append(now)

    sink = logger.add(lambda m: lines.append(m.record["message"]), level="INFO", filter=lambda r: "attention:" in r["message"])
    t = time.perf_counter()
    try:
        out = pipeline(TEXT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event)
    finally:
        end = time.perf_counter()
        logger.remove(sink)
    ends = [start[0], *steps]
    return out, {"wall_s": round(end - t, 3), "step_s": [round(b - a, 3) for a, b in zip(ends, ends[1:])], "log": lines}


def _sparse_over_dense(rec):
    """Forwards 4-8 against forwards 2-3 (the first carries the stage's set-up): about 0.72 with 5 sparse, 1.0 dense."""
    s = rec["step_s"]
    return float(np.mean(s[3:]) / np.mean(s[1:3]))


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t880_default(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    assert not [k for k in os.environ if k.startswith("H3_SOL_")], "the smoke runs with no H3_SOL_* set"
    ROOT.mkdir(parents=True, exist_ok=True)
    log = ROOT / "results.jsonl"
    log.write_text("")
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    recs = {}
    for tag, arm, frames, seed, written in PLAN:
        assert time.time() + 60 < DEADLINE, f"out of time before {tag}"
        os.environ.pop("H3_SOL_ATTN", None)
        if arm == "dense":
            os.environ["H3_SOL_ATTN"] = "0"
        output, rec = _gen(pipeline, frames, seed)
        if written:
            stem = ROOT / f"f{frames}" / arm / f"fox_s{seed}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            export_video_audio_yuv(output.video, f"{stem}.mp4", fps=output.fps, audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate))
            np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())
        rec.update(tag=tag, arm=arm, frames=frames, seed=seed, file=str(pipeline.transformer_file), job=os.environ.get("T880_JOB", ""))
        recs[tag] = rec
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t880 gen {json.dumps(rec)}")
    os.environ.pop("H3_SOL_ATTN", None)
    ratio = {tag: round(_sparse_over_dense(rec), 3) for tag, rec in recs.items()}
    logger.info(f"t880 sparse over dense forward time: {json.dumps(ratio)}")
    tags = [tag for tag, *_ in PLAN]
    first = " ".join(recs[tags[0]]["log"])
    assert "attention: Sol-Attn (tau 1.13, dense steps 3, dense layers 0" in first, first
    first_off = next(tag for tag, arm, *_ in PLAN if arm == "dense")
    for tag, arm, frames, _, _ in PLAN:
        # a new length logs the Sol-Attn line again (its rows differ); only the off switch logs the dense ring
        lines = " ".join(recs[tag]["log"])
        assert ("attention: dense ring" in lines) == (tag == first_off), f"{tag}: {lines}"
        assert arm == "preset" or "Sol-Attn" not in lines, f"{tag}: {lines}"
        if tag.endswith((".cold", ".warm")):
            continue
        if arm == "preset" and frames <= DEFAULT_MAX_FRAMES:
            assert ratio[tag] < 0.9, f"{tag}: its last 5 forwards are not sparse: {recs[tag]['step_s']}"
        else:
            assert ratio[tag] > 0.95, f"{tag}: its last 5 forwards are not dense: {recs[tag]['step_s']}"
        if tag.endswith(".back"):
            was = recs[tag.replace(".back", ".s0")]["step_s"]
            assert sum(recs[tag]["step_s"]) < 1.1 * sum(was), f"{tag} recaptured: {recs[tag]['step_s']} after {was}"
    (ROOT / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t880 default smoke passed")
