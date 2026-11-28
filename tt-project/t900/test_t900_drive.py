# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""t900 device driver (from t893's; copied into the job's tree snapshot, never committed to the code branch).

10Eros-Max v1.0 as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 8 forwards), one clip length, one
model load. Per cell it runs its arms as blocks in the order fasth3_ab.plan gives: each arm behind one untimed clip,
two at the start of the process. Every timed clip is exported (mp4 and audio .npy). An arm is a set of Sol switches:
  dense    no Sol
  sol      H3_SOL_ATTN=1 alone
  sol22    H3_SOL_ATTN=1 H3_SOL_PRESET=10eros-max (tau 1.13, 3 dense steps: Sol as #880 hands it over)
  sol10    sol22 with H3_SOL_TAU=1.97 (10% kept at 6 s, #807)
  sol10np  sol10 with H3_SOL_POOLED=0 (no pooled term)
A Sol arm's untimed clip runs eager (a new schedule recaptures the traces), so the kept share of its masks is read
back there, every 5th pre-pass call (t807's read-out), into the clip's `kept` field.
A cell is the standard sheet's text job (t2v) or, when its name contains "fl2v", its image job (first and last
frame T900_KEYS/key_{first,last}.png, as in t828).

T900_PLAN: cells separated by ";", each "<cell>=<arm>,<arm>...". A cell's files go to T900_ROOT/<cell>/; its `done`
file ends it. A rerun resumes after the clips kept. No clip starts that would run past T900_DEADLINE, except the
first of the process.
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
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.policy import sol_schedule
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # pytest.ini runs importlib mode: no test dir on the path
import fasth3_ab  # noqa: E402

ROOT = Path(os.environ["T900_ROOT"])
FRAMES = int(os.environ["T900_FRAMES"])
FORWARDS = 8
FWD_S = float(os.environ.get("T900_FWD_S", "3.0"))  # seconds a forward, until a clip is measured
SEEDS = [int(s) for s in os.environ.get("T900_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T900_DEADLINE"])
KEYS = Path(os.environ["T900_KEYS"])
SOL = {"H3_SOL_ATTN": "1", "H3_SOL_PRESET": "10eros-max"}
ARM_ENV = {
    "dense": {},
    "sol": {"H3_SOL_ATTN": "1"},
    "sol22": SOL,
    "sol10": {**SOL, "H3_SOL_TAU": "1.97"},
    "sol10np": {**SOL, "H3_SOL_TAU": "1.97", "H3_SOL_POOLED": "0"},
}
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_PRESET", "H3_SOL_TAU", "H3_SOL_POOLED", "H3_SOL_DENSE_STEPS", "H3_SOL_DENSE_LAYERS")
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
KEEP = (
    "denoise breakdown",
    "packed sequence",
    "program cache misses",
    "attention:",
    "does not apply to this request",
)
DIAG = {"on": False, "n": 0, "samples": [], "broken": None}


def _arm(name):
    """The arm's switches and its steps as fasth3_ab stages: [dense steps, sparse steps], or [8] when all are dense."""
    env = ARM_ENV[name]
    schedule = sol_schedule(env)
    dense = 0 if schedule is None else min(schedule.dense_steps, FORWARDS)
    steps = [dense, FORWARDS - dense] if 0 < dense < FORWARDS else [FORWARDS]
    return dict(env=env, stage_steps=steps, sol=schedule is not None, dense_steps=dense if schedule else FORWARDS)


CELLS = []
for cell in os.environ["T900_PLAN"].split(";"):
    if cell.strip():
        cname, _, arms = cell.partition("=")
        CELLS.append((cname.strip(), {a: _arm(a) for a in arms.split(",") if a}))


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _kept_share(prepass, mask):
    """Kept share of one layer's block mask over real (query block, key block) cells, heads included."""
    geo = prepass.geo
    mesh_shape = tuple(prepass.mesh_device.shape)
    devs = ttnn.get_device_tensors(mask)
    ranks = [devs[s * mesh_shape[1]] if prepass.sp_axis == 0 else devs[s] for s in range(geo.shards)]
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(geo.shards)])
    kept = total = 0
    for t in ranks:
        m = ttnn.to_torch(t)[0, :, : geo.nb][..., cols] != 0  # [H, nb, nb * shards]
        kept += int(m.sum())
        total += m.numel()
    return kept / total


def _install():
    orig_forward = sol_mod.SolPrepass.forward

    def forward(self, *args, **kwargs):
        out = orig_forward(self, *args, **kwargs)
        if DIAG["on"]:
            idx = DIAG["n"]
            DIAG["n"] += 1
            if idx % 5 == 0 and DIAG["broken"] is None:
                try:
                    DIAG["samples"].append((idx, _kept_share(self, out["block_mask"])))
                except Exception as e:  # the read-out must never cost the gen
                    DIAG["broken"] = repr(e)[:300]
                    logger.warning(f"t900 mask read-back failed, off for this job: {DIAG['broken']}")
        return out

    sol_mod.SolPrepass.forward = forward


def _kept():
    """What the untimed gen's mask read-backs say: the mean kept share over the sampled pre-pass calls."""
    n, vals = DIAG["n"], [d for _, d in DIAG["samples"]]
    if not vals:
        return {"calls": n, "error": DIAG["broken"]}
    return {
        "calls": n,
        "samples": len(vals),
        "mean": round(float(np.mean(vals)), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def _gen(pipeline, seed, arm, task):
    for key in SOL_KEYS:
        os.environ.pop(key, None)
    os.environ.update(arm["env"])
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
            num_inference_steps=FORWARDS + 1,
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


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t900(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    todo = [(c, arms) for c, arms in CELLS if not (ROOT / c / "done").exists()]
    if not todo:
        logger.info("t900: every cell is done already")
        return
    _install()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    job = os.environ.get("T900_JOB", "")
    est = [FWD_S * FORWARDS]  # seconds of the last clip that compiled nothing
    first = [True]

    def run(out_dir, cell, clip, arm, export):
        if not first[0] and time.time() + est[0] + 15 > DEADLINE:
            raise _OutOfTime(f"{cell} {clip}: {DEADLINE - time.time():.0f} s left, needs {est[0]:.0f} s")
        first[0] = False
        task = "fl2v" if "fl2v" in cell else "t2v"
        diag = arm["sol"] and clip["kind"] == "warm"
        DIAG.update(on=diag, n=0, samples=[])
        try:
            out, rec = _gen(pipeline, clip["seed"], arm, task)
        finally:
            DIAG["on"] = False
        compiled = sum((rec["cache_misses"] or {}).values()) > 0
        rec.update(clip, **fasth3_ab.host_state())
        rec.update(
            env=arm["env"],
            stage_steps=arm["stage_steps"],
            dense_steps=arm["dense_steps"],
            forwards=FORWARDS,
            model="eros",
            frames=FRAMES,
            cell=cell,
            task=task,
            job=job,
            host=os.uname().nodename,
            kernels=os.environ.get("T900_KERNELS", ""),
        )
        rec["utc"] = time.strftime("%F %T", time.gmtime())
        if diag:
            rec["kept"] = _kept()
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
            rec["audio_md5"] = _md5(out_dir / f"{tag}.audio.npy")
            rec["mp4_md5"] = _md5(out_dir / f"{tag}.mp4")
        if not compiled:
            est[0] = rec["wall_s"] + rec.get("export_s", 0.0)
        with (out_dir / "results.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        logger.info(
            f"t900 clip {cell} {clip['arm']} s{clip['seed']} {clip['kind']} wall {rec['wall_s']} "
            f"sections {rec['sections_s']} misses {sum((rec['cache_misses'] or {}).values())} kept {rec.get('kept')}"
        )

    try:
        for cell, arms in todo:
            out_dir = ROOT / cell
            out_dir.mkdir(parents=True, exist_ok=True)
            order = [(a, s) for a in arms for s in SEEDS]
            kept = [(a, s) for a, s in order if (out_dir / f"{a}_s{s}.mp4").exists()]
            if kept != order[: len(kept)]:
                raise RuntimeError(f"{cell}: kept clips are not a prefix of the plan: {kept}")
            steps = {a: v["stage_steps"] for a, v in arms.items()}
            for clip in fasth3_ab.plan(steps, SEEDS, done=len(kept)):
                run(out_dir, cell, clip, arms[clip["arm"]], clip["kind"] == "timed")
            (out_dir / "done").write_text(f"{time.strftime('%F %T', time.gmtime())} UTC job {job}\n")
            logger.info(f"t900 cell {cell} done")
    except _OutOfTime as e:
        logger.warning(f"t900 out of time, a rerun resumes: {e}")
