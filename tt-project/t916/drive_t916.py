# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t916 device driver (copied into the job's snapshot tree for one broker job, removed after; never committed to
the code branch).

LightX2V (base H3 + the LightX2V 4-step LoRA, video shift 6, task t2va, yuv420, warmup off, 1344x768, 4 forwards)
on the task's code commit: Sol runs by default (2 dense + 2 sparse steps) and the ring attention matmuls run at
LoFi by default, set per request. Both fidelities share this one process and model load: the lofi blocks leave
MINIMAX_H3_SDPA_MM_FIDELITY unset (the default under test), the hifi blocks set it to hifi2 (the off switch).
Blocks in this order, the longest clips first (they need the most DRAM): 243 image lofi, 243 text lofi, 243 text
hifi, 243 image hifi; then 158 image hifi, 158 text hifi, 158 text lofi, 158 image lofi (job 090 kept lofi 158
clips, so those two are the ones to lose when time runs out). At the change of length only the new length's audio
decode trace is left live (job 090 died there: a capture beside another length's live trace throws).
Run order from fasth3_ab.plan: each block behind one untimed clip (it runs eager and recaptures the traces), two
at the start of the process. Each gen, untimed too, is a line of results.jsonl in fasth3_ab's shape (wall_s,
sections_s, step_end_s, stage_steps, log, host state) with the fidelity the attention held after it.
Timed clips are written as ../<hifi|lofi>/f<frames>/tip/<task>_s<seed>.mp4 and .npy (the waveform), outside the
timed call. A rerun skips the timed gens already recorded.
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

from models.tt_dit.pipelines.minimax_h3.packing import audio_latent_num_frames  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

SEEDS = [int(s) for s in os.environ.get("T916_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T916_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T916_ROOT"])  # .../out/<tag>
TAG = os.environ.get("T916_TAG", "tip")  # the round: tip (job 134), tip1 (the head with #974: image jobs only)
TASKS = os.environ.get("T916_TASKS", "t2v,fl2v").split(",")
# forwards per stage of an image job: 2 dense + 2 sparse before #974, 1 + 3 with it
FL2V_STAGES = [int(n) for n in os.environ.get("T916_FL2V_STAGES", "2,2").split(",")]
# arms: lofi, hifi (Sol by default) and dense (Sol off, HiFi2: the background-stability sheet's reference)
FIDS = os.environ.get("T916_FIDS", "lofi,hifi").split(",")
KEYS = Path(os.environ["T916_KEYS"])
SWITCH = "MINIMAX_H3_SDPA_MM_FIDELITY"
STEPS = 5  # 4 forwards
PROMPT = (  # the Sol sheet's (#828)
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
ORDER = [
    ("lofi", 243, "fl2v"), ("lofi", 243, "t2v"), ("hifi", 243, "t2v"), ("hifi", 243, "fl2v"),
    ("hifi", 158, "fl2v"), ("hifi", 158, "t2v"), ("lofi", 158, "t2v"), ("lofi", 158, "fl2v"),
    ("dense", 243, "fl2v"), ("dense", 243, "t2v"), ("dense", 158, "t2v"), ("dense", 158, "fl2v"),
]  # fmt: skip
ORDER = [o for o in ORDER if o[2] in TASKS and o[0] in FIDS]
# block -> forwards per stage (LightX2V's Sol preset: dense steps, then sparse)
STAGES = {
    f"{frames}.{task}.{fid}": [4] if fid == "dense" else FL2V_STAGES if task == "fl2v" else [2, 2]
    for fid, frames, task in ORDER
}
# first guesses in seconds (#941's job 074 on this tree): a block's first clip and a timed clip with its export;
# a gen replaces them
EST = {243: dict(opens=30.0, timed=14.0), 158: dict(opens=22.0, timed=9.0)}
FIRST = 90.0  # the process's first clip: the LoFi kernels are not in the cache yet


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _set_arm(fid):
    os.environ.pop(SWITCH, None)
    os.environ.pop("H3_SOL_ATTN", None)
    if fid != "lofi":
        os.environ[SWITCH] = "hifi2"
    if fid == "dense":
        os.environ["H3_SOL_ATTN"] = "0"  # any value but 1 is the off switch, read on each request


def _audio_trace(pipeline, frames):
    """Leaves only this length's audio decode trace live (from #941's driver, job 074): release all, decode
    untraced (a capture needs its length warmed, and no eager decode may run beside a live trace), capture, replay."""
    decoder = pipeline._prepare_audio_decoder()
    decoder.release_trace()
    channels = pipeline.audio_config["latent_channels"]
    for traced in (False, True, True):
        decoder(torch.zeros(2, channels, audio_latent_num_frames(frames)), traced=traced)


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
    os.environ.pop(SWITCH, None)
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
    attn = next(iter(pipeline._transformer.transformer_blocks)).attn
    est, ran, length = {f: dict(e) for f, e in EST.items()}, 0, None
    for i, clip in enumerate(todo):
        block, seed, kind = clip["arm"], clip["seed"], clip["kind"]
        frames, task, fid = block.split(".")
        frames = int(frames)
        opens = kind == "warm" and (i + 1 == len(todo) or todo[i + 1]["kind"] == "timed")
        e = est[frames]
        # a block's first clip starts only if a timed one fits behind it
        need = FIRST if ran == 0 else e["opens"] + e["timed"] if opens else e["timed"] * 1.3
        if time.time() + need > DEADLINE:
            logger.warning(f"t916 out of time, a rerun resumes: {block} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        if length not in (None, frames):
            _audio_trace(pipeline, frames)
        length = frames
        _set_arm(fid)
        state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
        t0 = time.time()
        output, rec = _gen(pipeline, task, frames, seed)
        # the fidelity the attention ran this request with: the proof of which arm it was
        in_force = str(attn.sdpa_matmul_fidelity)
        assert ("LoFi" in in_force) == (fid == "lofi"), f"block {block} but the attention holds {in_force}"
        if kind == "timed":
            stem = ROOT.parent / fid / f"f{frames}" / TAG / f"{task}_s{seed}"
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
            task=task, sol_arm=TAG, frames=frames, steps=STEPS, stage_steps=STAGES[block],
            sol=str(pipeline._sol_schedule), fidelity=fid, fidelity_in_force=in_force,
            export_s=round(took - rec["wall_s"], 3), job=os.environ.get("T916_JOB", ""),
        )  # fmt: skip
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(f"t916 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t916 done")
