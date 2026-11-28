# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t970 device driver (from t908's; copied into the job's snapshot tree for one broker job, removed after; never
committed to the code branch): the e2e of #908's landing head.

HyperFlow as sulphur serves it (base H3 + the HyperFlow 8-step LoRA, shifts 12 and 3, task t2va, yuv420, warmup
off, 1344x768, 8 forwards), one model load. Blocks in T970_BLOCKS order, each `<frames>.<job>.<arm>`:
  on   no H3_SOL_* variable: the head's default
  off  H3_SOL_ATTN=0
Each block runs seed 0 twice: an opening clip (it captures the traces; not a time to report), then a timed one,
written as <frames>_<job>_<arm>.mp4 outside the timed call. Every clip is a line of results.jsonl (wall_s,
sections_s, step_end_s, step_s, the pipeline's attention, low-res and table log lines with the forward they came
after, host state). A rerun skips the blocks whose timed clip is recorded.
"""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import pytest
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

BLOCKS = os.environ.get("T970_BLOCKS", "243.t2v.on,243.fl2v.on,243.t2v.off").split(",")
DEADLINE = float(os.environ["T970_DEADLINE"])  # epoch: no clip starts that would run past it
ROOT = Path(os.environ["T970_ROOT"])
KEYS = Path(os.environ["T970_KEYS"])
SEED = 0
STEPS = 9  # 8 forwards
PROMPT = (  # the Sol sheet's (#828)
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
SOL = {"on": {}, "off": {"H3_SOL_ATTN": "0"}}
KEEP = ("attention:", "low-res", "adaLN tables", "program cache misses")
# first guesses in seconds per clip length (#908's HyperFlow jobs on blx04): the first clip of a length, a later
# block's opening clip, a timed clip
EST = {158: dict(first=100.0, opens=40.0, timed=13.0), 243: dict(first=120.0, opens=55.0, timed=24.0)}


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _host_state():
    mem = dict(line.split(":") for line in open("/proc/meminfo"))
    return {"load1": round(os.getloadavg()[0], 1), "mem_avail_gb": round(int(mem["MemAvailable"].split()[0]) / 2**20, 1)}


def _gen(pipeline, frames, task):
    marks, steps, lines = {}, [], []
    # what each forward was told: True is a dense step under a Sol-Attn request (always False with no request)
    dense, decide = [], pipeline._is_sol_dense_step
    pipeline._is_sol_dense_step = lambda *a, **k: (dense.append(decide(*a, **k)), dense[-1])[1]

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
    sink = logger.add(
        lambda m: lines.append(f"after forward {len(steps)}: {m.record['message']}"),
        level="INFO",
        filter=lambda r: any(k in r["message"] for k in KEEP),
    )
    t = time.perf_counter()
    try:
        out = pipeline(
            PROMPT, seed=SEED, num_frames=frames, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event, **keys
        )
    finally:
        end = time.perf_counter()
        logger.remove(sink)
        del pipeline._is_sol_dense_step
    start = marks["denoising"][0]
    ends = [s - start for s in steps]
    rec = {
        "wall_s": round(end - t, 4),
        # a section's start and end marks alternate: its time is the sum of the pairs
        "sections_s": {name: round(sum(m[1::2]) - sum(m[0::2]), 4) for name, m in marks.items()},
        "step_end_s": [round(s, 4) for s in ends],
        "step_s": [round(b - a, 3) for a, b in zip([0.0, *ends], ends)],
        "log": lines,
        "sol_request": pipeline._sol_schedule is not None,
        "dense_flags": dense,
    }
    return out, rec


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t970(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    timed = {r["block"] for r in _records() if r["kind"] == "timed"}
    todo = [b for b in BLOCKS if b not in timed]
    if not todo:
        mark.write_text("resumed with nothing left\n")
        return
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        lora_path=os.environ["T970_LORA"],
        lora_strength=1.0,
        video_shift=12.0,
        audio_shift=3.0,
    )
    seen = set()
    for block in todo:
        frames, task, arm = block.split(".")
        frames = int(frames)
        est = EST[frames]
        for kind in ("open", "timed"):
            need = (est["opens"] if frames in seen else est["first"]) if kind == "open" else est["timed"] * 1.3
            if time.time() + need > DEADLINE:
                logger.warning(f"t970 out of time, a rerun resumes: {block} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                return
            for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
                del os.environ[key]
            os.environ.update(SOL[arm])
            state = _host_state()  # before the clip: the load its decode ran under
            output, rec = _gen(pipeline, frames, task)
            seen.add(frames)
            rec.update(state, block=block, kind=kind, frames=frames, task=task, arm=arm, seed=SEED, job=os.environ.get("T970_JOB", ""))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t970 gen {json.dumps(rec)}")
            if kind == "timed":
                export_video_audio_yuv(
                    output.video,
                    str(ROOT / f"{block.replace('.', '_')}.mp4"),
                    fps=output.fps,
                    audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
                )
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t970 done")
