# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t807 device driver (copied into worktrees/t807 for one broker job, removed after; never committed to a code
branch). From t772's driver, batched mode only.

10Eros-Max as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, t2v only), one checkpoint per job (the run
script sets H3_TRANSFORMER_FILE). T807_CELLS=<model>:<frames>:<arm>+<arm>...[,<cell>...] under T807_ROOT; the
pipeline reads the H3_SOL_* schedule per request, so each arm sets its own. eros8 is 8 forwards, eros4 is 4.
Arms (SOL below): dense, d1 (this project's schedule), the model card's settings as close as the Sol code gets
(card13, card10: tau 1.13 and 1.28, no dense layer, the first 20% of the forwards dense), wf10 (tau 1.28, no dense
step, 2 dense layers), c@<tau> (the card schedule at another tau), p@<tau> (the card schedule at another tau, cold
gen only: it measures the share of key blocks kept and writes no clip). <arm>.rN repeats <arm> in its own folder.
Per arm: a cold eager gen, then one timed traced gen per seed, each written as t2v_s<seed>.mp4 and .npy (audio
waveform). In the cold gen of a Sol arm every 5th pre-pass call reads its block mask back (the 8 SP devices of TP
rank 0, as t764's driver did): the kept share of real (query block, key block) cells goes into that gen's line as
`density` (the timed gens are traced and read nothing back).
Every gen is a line of <arm folder>/results.jsonl (wall, per-step ms from the pipeline's DenoiseStep events;
step_ms[i] is step i + 2). A rerun skips the timed gens already there; `done.<seeds>` marks an arm complete.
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

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import sol_prepass as sol_mod
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

CELLS = os.environ["T807_CELLS"]
SEEDS = [int(s) for s in os.environ.get("T807_SEEDS", "0,1,2,3,4").split(",")]
DEADLINE = float(os.environ["T807_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T807_ROOT"])
STEPS = {"eros8": 9, "eros4": 5}  # num_inference_steps = forwards + 1, as sulphur's h3.py
# arm -> (dense steps at 8 forwards, at 4 forwards, dense layers, tau, sinks); "dense" is Sol off
SOL = {
    "d1": (1, 1, 2, 1.0, 1),
    "card13": (2, 1, 0, 1.13, 1),  # the card: 13% SLA sparsity on all blocks, start at 0.2
    "card10": (2, 1, 0, 1.28, 1),  # the card: 10% VSA sparsity on all blocks, start at 0.2
    "wf10": (0, 0, 2, 1.28, 1),
}
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
DIAG = {"on": False, "n": 0, "samples": [], "broken": None}


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _schedule(model, arm):
    """(dense steps, dense layers, tau, sinks) of an arm, or None for dense."""
    base = arm.split(".r")[0]
    if base == "dense":
        return None
    if base[:2] in ("c@", "p@"):
        s8, s4, layers, _, sinks = SOL["card13"]
        tau = float(base[2:])
    else:
        s8, s4, layers, tau, sinks = SOL[base]
    return (s8 if model == "eros8" else s4, layers, tau, sinks)


def _set_arm(model, arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    schedule = _schedule(model, arm)
    if schedule is not None:
        steps, layers, tau, sinks = schedule
        os.environ.update(
            H3_SOL_ATTN="1", H3_SOL_DENSE_STEPS=str(steps), H3_SOL_DENSE_LAYERS=str(layers), H3_SOL_TAU=str(tau), H3_SOL_SINKS=str(sinks)
        )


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

    def forward(self, q, k, v, *, scale, report_density=False):
        out = orig_forward(self, q, k, v, scale=scale, report_density=report_density)
        if DIAG["on"]:
            idx = DIAG["n"]
            DIAG["n"] += 1
            if idx % 5 == 0 and DIAG["broken"] is None:
                try:
                    DIAG["samples"].append((idx, _kept_share(self, out["block_mask"])))
                except Exception as e:  # the read-out must never cost the gen
                    DIAG["broken"] = repr(e)[:300]
                    logger.warning(f"t807 mask read-back failed, off for this job: {DIAG['broken']}")
        return out

    sol_mod.SolPrepass.forward = forward


def _density(forwards, schedule):
    """What the cold gen's mask read-backs say: the mean kept share, and one mean per sparse forward."""
    n, samples = DIAG["n"], DIAG["samples"]
    if not samples:
        return {"calls": n, "error": DIAG["broken"]}
    vals = [d for _, d in samples]
    out = {"calls": n, "samples": len(vals), "mean": round(float(np.mean(vals)), 4), "min": round(min(vals), 4), "max": round(max(vals), 4)}
    sparse = forwards - schedule[0]
    if sparse > 0 and n % sparse == 0:
        per = n // sparse  # pre-pass calls per sparse forward: the layers that are not dense
        out["layers_per_forward"] = per
        out["by_forward"] = [round(float(np.mean([d for i, d in samples if i // per == f])), 4) for f in range(sparse)]
    return out


def _gen(pipeline, seed, steps, frames):
    marks = []

    def on_event(event):
        if type(event).__name__ == "DenoiseStep":
            marks.append(time.perf_counter())

    t = time.perf_counter()
    out = pipeline(PROMPT, seed=seed, num_frames=frames, height=768, width=1344, num_inference_steps=steps, on_event=on_event)
    wall = time.perf_counter() - t
    return out, {
        "wall_s": round(wall, 3),
        "to_step1_s": round(marks[0] - t, 3) if marks else None,
        "step_ms": [round((b - a) * 1e3, 1) for a, b in zip(marks, marks[1:])],
        "after_denoise_s": round(t + wall - marks[-1], 3) if marks else None,
    }


def _write(output, stem):
    export_video_audio_yuv(
        output.video,
        f"{stem}.mp4",
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())


@pytest.mark.timeout(10800)
@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t807(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    plan = []
    for cell in CELLS.split(","):
        model, frames, arms = cell.split(":")
        assert model in STEPS, f"unknown model {model}"
        for arm in arms.split("+"):
            _schedule(model, arm)  # an unknown arm fails here, before the model loads
            plan.append((model, int(frames), arm, ROOT / f"{model}_f{frames}" / arm))
    _install()
    mark = f"done.{'+'.join(map(str, SEEDS))}"
    pipeline = None
    est = {"cold": 150.0, "timed": 60.0}
    last_shape = None
    for model, frames, arm, out in plan:
        steps = STEPS[model]
        probe = arm.startswith("p@")
        out.mkdir(parents=True, exist_ok=True)
        log = out / "results.jsonl"
        recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
        todo = [s for s in SEEDS if s not in {r["seed"] for r in recs if r["kind"] == "timed"}]
        if probe and any(r["kind"] == "cold" and "mean" in r.get("density", {}) for r in recs):
            todo = []
        if not todo:
            if not (out / mark).exists():
                (out / mark).write_text("resumed with nothing left\n")
            continue
        if pipeline is None:
            pipeline = MiniMaxH3Pipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                vae_output_type="yuv420",
                warmup=False,
            )
            logger.info(f"t807 pipeline up, transformer file {os.environ.get('H3_TRANSFORMER_FILE')}")
        _set_arm(model, arm)
        schedule = _schedule(model, arm)
        with (out / "box").open("a") as f:
            f.write(f"{os.environ.get('T807_BOX', '')} {time.strftime('%F %T', time.gmtime())} UTC\n")
        if (model, frames) != last_shape:  # the estimates of another clip length or step count say nothing here
            est.update(cold=150.0, timed=60.0)
            last_shape = (model, frames)
        sol = {k: v for k, v in os.environ.items() if k.startswith("H3_SOL_")}

        def run(seed, kind):
            need = est["timed" if kind == "timed" else "cold"]
            if time.time() + 1.4 * need > DEADLINE:
                raise _OutOfTime(f"{model} {arm} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            diag = kind == "cold" and schedule is not None
            DIAG.update(on=diag, n=0, samples=[])
            try:
                output, rec = _gen(pipeline, seed, steps, frames)
            finally:
                DIAG["on"] = False
            est["timed"] = rec["wall_s"]
            if kind == "cold":
                est["cold"] = rec["wall_s"] + 30
            if kind == "timed":
                _write(output, out / f"t2v_s{seed}")
            if diag:
                rec["density"] = _density(steps - 1, schedule)
            rec.update(task="t2v", seed=seed, kind=kind, model=model, arm=arm, frames=frames, steps=steps, sol=sol)
            rec.update(batch=CELLS, box=os.environ.get("T807_BOX", ""), ckpt=os.environ.get("T807_CKPT", ""))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t807 gen {json.dumps(rec)}")

        try:
            run(todo[0], "cold")
            if not probe:
                for seed in todo:
                    run(seed, "timed")
        except _OutOfTime as e:
            logger.warning(f"t807 out of time, a rerun resumes: {e}")
            return
        (out / mark).write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info(f"t807 arm done: {model} f{frames} {arm}")
    logger.info("t807 done")
