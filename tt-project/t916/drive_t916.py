# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t916 device driver (from t908's; copied into the job's snapshot tree for one broker job, removed after; never
committed to the code branch).

LightX2V (base H3 + the LightX2V 4-step LoRA, video shift 6, task t2va, yuv420, warmup off, 1344x768, 4 forwards)
with one ring attention matmul fidelity per process: run916.sh leaves MINIMAX_H3_SDPA_MM_FIDELITY unset for the
hifi arm (the default, HiFi2) and sets it to LoFi for the lofi arm; the attention reads it when it is built.
Blocks, in this order: Sol d2 (task 821's LightX2V setting: 2 dense steps, then sparse) at 243 frames text, 243
image, 158 text, 158 image; then the same four with Sol off (dense), as LightX2V runs by default on ltx-rt today.
Both clip lengths share the process: the bucketed path keeps one set of traces per length.
The pipeline reads H3_SOL_* per request. Run order from fasth3_ab.plan: each block behind one untimed clip (it
runs eager and recaptures the traces), two at the start of the process. Each gen, untimed too, is a line of
results.jsonl in fasth3_ab's shape (wall_s, sections_s, step_end_s, stage_steps, log, host state). Timed clips are
written as f<frames>/<sol>/<task>_s<seed>.mp4 and .npy (the waveform), outside the timed call.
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

sys.path.insert(0, os.environ["T916_DIR"])
import fasth3_ab  # noqa: E402

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

ARM = os.environ["T916_ARM"]  # hifi or lofi: the label of this process's fidelity
SEEDS = [int(s) for s in os.environ.get("T916_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T916_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T916_ROOT"])
KEYS = Path(os.environ["T916_KEYS"])
STEPS = 5  # 4 forwards
PROMPT = (  # the Sol sheet's (#828)
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
SOL = {
    "d2": {"H3_SOL_ATTN": "1", "H3_SOL_DENSE_STEPS": "2", "H3_SOL_DENSE_LAYERS": "2", "H3_SOL_TAU": "1.0", "H3_SOL_SINKS": "1"},
    "dense": {},
}
# block -> forwards per stage (dense steps, then sparse)
STAGES = {
    f"{frames}.{task}.{sol}": [2, 2] if sol == "d2" else [4]
    for sol in SOL
    for frames in (243, 158)
    for task in ("t2v", "fl2v")
}
# first guesses in seconds (#821's LightX2V jobs on blx04): a block's first clip and a timed clip with its export;
# a gen replaces them
EST = {243: dict(opens=35.0, timed=18.0), 158: dict(opens=22.0, timed=10.0)}
FIRST = 60.0  # the process's first clip


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _set_arm(sol):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    os.environ.update(SOL[sol])


def _gen(pipeline, task, frames, seed):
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
            PROMPT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event, **keys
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
def test_t916(mesh_device):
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
        lora_path=os.environ["T916_LORA"],
        lora_strength=1.0,
        video_shift=6.0,
        audio_shift=None,
    )
    # the fidelity the built attention holds: the proof of which arm ran (None is the op's default, HiFi2)
    in_force = str(next(iter(pipeline._transformer.transformer_blocks)).attn.sdpa_matmul_fidelity)
    assert ("LoFi" in in_force) == (ARM == "lofi"), f"arm {ARM} but the attention holds {in_force}"
    est, ran = {f: dict(e) for f, e in EST.items()}, 0
    for i, clip in enumerate(todo):
        block, seed, kind = clip["arm"], clip["seed"], clip["kind"]
        frames, task, sol = block.split(".")
        frames = int(frames)
        opens = kind == "warm" and (i + 1 == len(todo) or todo[i + 1]["kind"] == "timed")
        e = est[frames]
        # a block's first clip starts only if a timed one fits behind it
        need = FIRST if ran == 0 else e["opens"] + e["timed"] if opens else e["timed"] * 1.3
        if time.time() + need > DEADLINE:
            logger.warning(f"t916 out of time, a rerun resumes: {block} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        _set_arm(sol)
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        t0 = time.time()
        output, rec = _gen(pipeline, task, frames, seed)
        if kind == "timed":
            stem = ROOT / f"f{frames}" / sol / f"{task}_s{seed}"
            stem.parent.mkdir(parents=True, exist_ok=True)
            _write(output, stem)
        took = time.time() - t0
        if ran == 0:
            pass  # the process's first clip pays the first captures: no guide to the rest
        elif opens:
            e["opens"] = max(e["opens"], took)
        elif kind == "timed":
            e["timed"] = took
        ran += 1
        rec.update(clip, **state)
        rec.update(
            task=task, sol_arm=sol, frames=frames, steps=STEPS, stage_steps=STAGES[block], sol=SOL[sol],
            fidelity=ARM, fidelity_in_force=in_force, export_s=round(took - rec["wall_s"], 3),
            job=os.environ.get("T916_JOB", ""),
        )  # fmt: skip
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t916 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t916 done")
