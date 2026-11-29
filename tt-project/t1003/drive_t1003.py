# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1003 device driver (copied into the job's snapshot tree for one broker job, removed after; never committed to
the code branch). From t916/drive_t916.py.

LightX2V (base H3 + the LightX2V 4-step LoRA, video shift 6, task t2va, yuv420, warmup off, 1344x768, 4 forwards)
on the task's landing head, one clip length a process. The default path sets nothing: jobs with a keyframe must
run the ring attention matmuls at LoFi and text jobs at HiFi2, and after the first clip of a kind a change of kind
must compile nothing (the pipeline's `program cache misses` per request; the denoise is not traced on 4x8).

T1003_PLAN lists the clips in run order, `task.arm.seed.kind` each:
  task  t2v (text), fl2v (first and last frame), sf (start frame)
  arm   def (nothing set: the default under test), hifi (MINIMAX_H3_SDPA_MM_FIDELITY=hifi2, the off switch),
        dense (Sol off and hifi2: the background sheet's reference), lofi (text only: LoFi forced by replacing the
        pipeline's rule for the request, what a text default would run; step 7)
  kind  w (untimed: the first clip of a kind or arm in the process), t (timed and kept)
and `warmreq`, which runs the pipeline's own `ring_lofi_image_requests()` of this length (the server warm route).
Each gen is a line of results.jsonl in fasth3_ab's shape plus the fidelity the attention held, the request's
program cache misses, the rung and device DRAM. Timed clips are written as clips/<task>_<arm>_s<seed>.mp4 and .npy
outside the timed call. A rerun skips the timed gens already recorded.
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

sys.path.insert(0, os.environ["T1003_DIR"])
import fasth3_ab  # noqa: E402

import ttnn  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

FRAMES = int(os.environ["T1003_FRAMES"])
PLAN = os.environ["T1003_PLAN"].split(",")
DEADLINE = float(os.environ["T1003_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T1003_ROOT"])  # .../out/<tag>
KEYS = Path(os.environ["T1003_KEYS"])
SWITCH = "MINIMAX_H3_SDPA_MM_FIDELITY"
STEPS = 5  # 4 forwards
PROMPT = (  # the Sol sheet's (#828), as task 916
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
FIRST = 90.0  # first guess for the process's first clip
EST = {243: dict(w=30.0, t=14.0), 158: dict(w=22.0, t=9.0)}[FRAMES]


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _records():
    log = ROOT / "results.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []


def _todo():
    """The plan without the timed clips already recorded, and without the untimed ones nothing timed follows."""
    done = {(r["task"], r["fid"], r["seed"]) for r in _records() if r["kind"] == "timed"}
    plan = []
    for entry in PLAN:
        if entry == "warmreq":
            plan.append(dict(task="warmreq", fid="def", seed=0, kind="warm"))
            continue
        task, fid, seed, kind = entry.split(".")
        if kind == "t" and (task, fid, int(seed)) in done:
            continue
        plan.append(dict(task=task, fid=fid, seed=int(seed), kind="timed" if kind == "t" else "warm"))
    return [
        c
        for i, c in enumerate(plan)
        if c["kind"] == "timed"
        or any(n["kind"] == "timed" and (c["task"] == "warmreq" or (n["task"], n["fid"]) == (c["task"], c["fid"])) for n in plan[i:])
    ]


def _keys(task):
    names = {"t2v": (), "sf": ("first",), "fl2v": ("first", "last")}[task]
    return {
        {"first": "image", "last": "last_image"}[n]: Image.open(KEYS / f"key_{n}.png").convert("RGB") for n in names
    }


def _gen(pipeline, seed, **request):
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
        out = pipeline(PROMPT, seed=seed, on_event=on_event, **request)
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


def _dram(mesh_device):
    out = {}
    for name in ("DRAM", "TRACE"):
        view = ttnn.get_memory_view(mesh_device, getattr(ttnn.BufferType, name))
        out[name.lower() + "_alloc_mb_per_bank"] = round(view.total_bytes_allocated_per_bank / 2**20, 1)
        out[name.lower() + "_free_mb_per_bank"] = round(view.total_bytes_free_per_bank / 2**20, 1)
    return out


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1003(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "clips").mkdir(exist_ok=True)
    log, mark = ROOT / "results.jsonl", ROOT / "done"
    todo = _todo()
    if not todo:
        mark.write_text("resumed with nothing left\n")
        return
    os.environ.pop(SWITCH, None)
    os.environ.pop("H3_SOL_ATTN", None)
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        lora_path=os.environ["T1003_LORA"],
        lora_strength=1.0,
        video_shift=6.0,
        audio_shift=None,
    )
    attn = next(iter(pipeline._transformer.transformer_blocks)).attn
    est, ran = dict(EST), 0
    for i, clip in enumerate(todo):
        task, fid, seed, kind = clip["task"], clip["fid"], clip["seed"], clip["kind"]
        need = FIRST if ran == 0 else est["w"] + est["t"] if kind == "warm" else est["t"] * 1.3
        if time.time() + need > DEADLINE:
            logger.warning(f"t1003 out of time, a rerun resumes: {clip}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            return
        os.environ.pop(SWITCH, None)
        os.environ.pop("H3_SOL_ATTN", None)
        vars(pipeline).pop("_ring_matmul_lofi", None)
        if fid in ("hifi", "dense"):
            os.environ[SWITCH] = "hifi2"
        if fid == "dense":
            os.environ["H3_SOL_ATTN"] = "0"  # any value but 1 is the off switch, read on each request
        if fid == "lofi":
            pipeline._ring_matmul_lofi = lambda job_kind, num_latent_frames: True
        if task == "warmreq":
            requests = [r for r in pipeline.ring_lofi_image_requests() if r["num_frames"] == FRAMES]
            assert len(requests) == 2, requests
        else:
            requests = [dict(num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, **_keys(task))]
        for n, request in enumerate(requests):
            name = task if task != "warmreq" else "warmreq-" + ("fl2v" if request["last_image"] is not None else "sf")
            image = name != "t2v"
            state = fasth3_ab.host_state()  # before the clip: the load its decode ran under
            programs = mesh_device.num_program_cache_entries()
            t0 = time.time()
            try:
                output, rec = _gen(pipeline, seed, **request)
            except Exception as err:  # noqa: BLE001 - a warm request that fails is a finding, not the end of the job
                if task != "warmreq":
                    raise
                logger.error(f"t1003 warmreq FAILED {name}: {err!r}")
                with log.open("a") as f:
                    f.write(json.dumps(dict(clip, task=name, error=repr(err)[:400])) + "\n")
                continue
            # the fidelity the ring attention ran this request with: the proof of which arm it was
            in_force = str(attn._ring_matmul_fidelity)
            sol_force = str(getattr(getattr(attn, "_sol_program_config", None), "matmul_math_fidelity", None))
            want_lofi = fid == "lofi" or (fid == "def" and (image or FRAMES == 243))  # 10 s text: LoFi by default too
            assert ("LoFi" in in_force) == want_lofi, f"{name} {fid}: the attention holds {in_force}"
            if kind == "timed":
                _write(output, ROOT / "clips" / f"{task}_{fid}_s{seed}")
            took = time.time() - t0
            if ran and kind == "warm":
                est["w"] = max(est["w"], took)
            elif ran:
                est["t"] = max(took, 0.8 * est["t"])
            ran += 1
            rec.update(clip, **state)
            rec.update(
                arm=f"{FRAMES}.{name}.{fid}", task=name, frames=FRAMES, steps=request["num_inference_steps"],
                stage_steps=[1, 1] if task == "warmreq" else [4] if fid == "dense" else [1, 3] if image else [2, 2],
                sol=str(pipeline._sol_schedule), fidelity_in_force=in_force, sol_config_fidelity=sol_force,
                misses=dict(pipeline.last_program_cache_misses), programs=[programs, mesh_device.num_program_cache_entries()],
                rung=pipeline.last_seq_len.padded, seq_len=pipeline.last_seq_len.logical,
                export_s=round(took - rec["wall_s"], 3), job=os.environ.get("T1003_JOB", ""), **_dram(mesh_device),
            )  # fmt: skip
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t1003 gen {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
    mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
    logger.info("t1003 done")
