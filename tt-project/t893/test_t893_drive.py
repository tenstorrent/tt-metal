# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t893 device driver (from t875's; copied into the job's tree snapshot, never committed to the code branch).

10Eros-Max v1.0 as sulphur serves it (task t2va, yuv420, warmup off, 1344x768), one clip length, one model load.
Per cell it runs 8 forwards and 4 forwards on seeds 0-4 in the order fasth3_ab.plan gives: each arm a block behind
one untimed clip, two at the start of the process. Every timed clip is exported (mp4 and audio .npy).
A cell is the standard sheet's text job (t2v) or, when its name contains "fl2v", its image job (first and last
frame T893_KEYS/key_{first,last}.png, as in t828).

T893_PLAN: cells separated by ";", each "<cell>=<arm>,<arm>..." with an arm "forwards:k[@scale][+sol]"
(k=0: the default; +sol: H3_SOL_ATTN=1 for the arm, every block on every step, as GAP.md's 7.50 s row).
A cell's files go to T893_ROOT/<cell>/; its `done` file ends it. A rerun resumes after the clips kept.
T893_LEAN=1 (the 49-forward model): no extra untimed clips; a block's first clip and a process's first two are
exported as their seed's clip but recorded as kind "warm", so the timing table leaves them out.
No clip starts that would run past T893_DEADLINE, except the first of the process.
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

from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import LOWRES_SCALE_ENV, LOWRES_STEPS_ENV, MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ["T893_ROOT"])
MODEL = os.environ["T893_MODEL"]
FRAMES = int(os.environ["T893_FRAMES"])
LORA = os.environ.get("T893_LORA", "")
LEAN = os.environ.get("T893_LEAN", "0") == "1"
FWD_S = float(os.environ.get("T893_FWD_S", "3.0"))  # seconds a full-size forward, until a clip is measured
SEEDS = [int(s) for s in os.environ.get("T893_SEEDS", "0,1,2,3,4").split(",")]
DEADLINE = float(os.environ["T893_DEADLINE"])
KEYS = Path(os.environ["T893_KEYS"])
# model -> (pipeline class, create_pipeline extras); settings as in sulphur's h3.py
MODELS = {
    "eros": (MiniMaxH3Pipeline, {}),
    "base": (MiniMaxH3Pipeline, {}),
    "hyperflow": (
        MiniMaxH3TurboPipeline,
        dict(
            lora_path=f"{LORA}/minimax_h3_hyperflow_8step_v1.0.safetensors",
            lora_strength=1.0,
            video_shift=12.0,
            audio_shift=3.0,
        ),
    ),
    "lightx2v": (
        MiniMaxH3TurboPipeline,
        dict(
            lora_path=f"{LORA}/minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
            lora_strength=1.0,
            video_shift=6.0,
            audio_shift=None,
        ),
    ),
}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = (
    "denoise breakdown",
    "packed sequence",
    "program cache misses",
    "attention:",
    "low-res first stage",
    "does not apply to this request",
)


def _arm(text):
    """ "4:2@2/3+sol" -> (name, dict)."""
    text, _, sol = text.partition("+")
    forwards, _, rest = text.partition(":")
    k, _, scale = rest.partition("@")
    forwards, k = int(forwards), int(k)
    name = f"f{forwards}_k{k}" + ("s" + scale.replace("/", "") if k and scale else "") + ("_sol" if sol else "")
    steps = [k, forwards - k] if k else [forwards]
    return name, dict(forwards=forwards, k=k, scale=scale if k else "", sol=bool(sol), stage_steps=steps)


CELLS = []
for cell in os.environ["T893_PLAN"].split(";"):
    if cell.strip():
        cname, _, arms = cell.partition("=")
        CELLS.append((cname.strip(), dict(_arm(a) for a in arms.split(",") if a)))


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _gen(pipeline, seed, arm, task):
    want = {
        LOWRES_STEPS_ENV: str(arm["k"]) if arm["k"] else "",
        LOWRES_SCALE_ENV: arm["scale"] if arm["k"] else "",
        "H3_SOL_ATTN": "1" if arm["sol"] else "",
    }
    for key, value in want.items():
        if value:
            os.environ[key] = value
        else:
            os.environ.pop(key, None)
    keys = {}
    if task == "fl2v":
        keys = {
            n: Image.open(KEYS / f"key_{f}.png").convert("RGB") for n, f in (("image", "first"), ("last_image", "last"))
        }
    ev, lines = [], []

    def on_event(event):
        ev.append((type(event).__name__, getattr(event, "name", None), time.perf_counter()))

    sink = logger.add(
        lambda m: lines.append(m.record["message"]),
        level="INFO",
        filter=lambda r: fasth3_ab.keep(r["message"]) or any(key in r["message"] for key in KEEP),
    )
    try:
        t0 = time.perf_counter()
        out = pipeline(
            PROMPT,
            seed=seed,
            num_frames=FRAMES,
            height=768,
            width=1344,
            num_inference_steps=arm["forwards"] + 1,
            on_event=on_event,
            **keys,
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
        "sections_s": {key: round(v, 4) for key, v in dur.items()},
        "section_start_s": {key: round(v - t0, 4) for key, v in start.items()},
        "step_end_s": [round(t - den, 4) for t in steps],  # from the start of the denoising section
        "log": lines,
        "cache_misses": dict(getattr(pipeline, "last_program_cache_misses", None) or {}),
    }
    return out, rec


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t893(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    todo = [(c, arms) for c, arms in CELLS if not (ROOT / c / "done").exists()]
    if not todo:
        logger.info("t893: every cell is done already")
        return
    cls, extra = MODELS[MODEL]
    pipeline = cls.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        **extra,
    )
    job = os.environ.get("T893_JOB", "")
    est = [FWD_S, 1.0]  # seconds of the last clip that compiled nothing, and its cost in full-size forwards
    first = [True]

    def run(out_dir, cell, clip, arm, export):
        cost = sum(n * (0.45 if arm["k"] and i == 0 else 1.0) for i, n in enumerate(arm["stage_steps"]))
        need = est[0] * cost / est[1]
        if not first[0] and time.time() + need + 15 > DEADLINE:
            raise _OutOfTime(f"{cell} {clip}: {DEADLINE - time.time():.0f} s left, needs {need:.0f} s")
        first[0] = False
        task = "fl2v" if "fl2v" in cell else "t2v"
        out, rec = _gen(pipeline, clip["seed"], arm, task)
        compiled = sum((rec["cache_misses"] or {}).values()) > 0
        rec.update(clip, **fasth3_ab.host_state())
        rec.update(arm, model=MODEL, frames=FRAMES, cell=cell, task=task, job=job, host=os.uname().nodename)
        rec["utc"] = time.strftime("%F %T", time.gmtime())
        if export:
            t0 = time.perf_counter()
            tag = f"{clip['arm']}_s{clip['seed']}"
            export_video_audio_yuv(
                out.video,
                str(out_dir / f"{tag}.tmp.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(out_dir / f"{tag}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            os.replace(out_dir / f"{tag}.tmp.mp4", out_dir / f"{tag}.mp4")  # the mp4 marks the clip as kept
            rec["sampling_rate"] = int(out.sampling_rate)
            rec["export_s"] = round(time.perf_counter() - t0, 3)
        if not compiled:
            est[0], est[1] = rec["wall_s"] + rec.get("export_s", 0.0), cost
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(
            f"t893 clip {cell} {clip['arm']} s{clip['seed']} {clip['kind']} wall {rec['wall_s']} "
            f"sections {rec['sections_s']} misses {sum((rec['cache_misses'] or {}).values())}"
        )

    try:
        for cell, arms in todo:
            out_dir = ROOT / cell
            out_dir.mkdir(parents=True, exist_ok=True)
            order = [(a, s) for a in arms for s in SEEDS]
            kept = [(a, s) for a, s in order if (out_dir / f"{a}_s{s}.mp4").exists()]
            if kept != order[: len(kept)]:
                raise RuntimeError(f"{cell}: kept clips are not a prefix of the plan: {kept}")
            if LEAN:
                clips, prev = [], None
                for i, (a, s) in enumerate(order[len(kept) :]):
                    opens = a != prev or (first[0] and i < 2)
                    clips.append({"arm": a, "seed": s, "kind": "warm" if opens else "timed", "export": True})
                    prev = a
            else:
                steps = {a: v["stage_steps"] for a, v in arms.items()}
                clips = [dict(c, export=c["kind"] == "timed") for c in fasth3_ab.plan(steps, SEEDS, done=len(kept))]
            for clip in clips:
                export = clip.pop("export")
                run(out_dir, cell, clip, arms[clip["arm"]], export)
            (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {job}\n")
            logger.info(f"t893 cell {cell} done")
    except _OutOfTime as e:
        logger.warning(f"t893 out of time, a rerun resumes: {e}")
