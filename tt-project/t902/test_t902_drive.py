# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t902 device driver (t863's, with the d4 arm, a cold gen per prompt and no mask probe; copied into t863's worktree
for one broker job, removed after; never committed to the code branch).

10Eros-Max v1.0 Turbo as sulphur serves it (task t2va, yuv420, warmup off, 1344x768, 158 frames, 8 forwards), text
jobs only. T902_PLAN=<arm>:<prompt>+<prompt>[,<arm>:...] in run order; prompts are keys of the T902_PROMPTS JSON
(prompts902.py wrote it; `render` is the text sulphur's pipeline would get). Arms (SOL below): dense, card13 (the
card's setting), d3 (card13 with 3 dense steps), d4 (4 dense steps), ns (card13 without sinks). The pipeline reads
H3_SOL_* per request.

Per plan entry: one cold gen per prompt that has clips left (the first is the arm's eager gen; the others take the
compile a new prompt length costs with Sol on, #863, out of the timed clips), then one timed traced gen per
(prompt, seed), written as <arm>/<prompt>_s<seed>.mp4, .npy (waveform) and .lat.npz. Every gen is a line of
<arm>/results.jsonl, with the host's load and free memory when it ended.

Saved without touching model code (wrappers set here):
- .lat.npz: the audio latent rows before step 1 and after every step (read from the device in the DenoiseStep
  callback; the time it takes is logged as hook_s and is not in any step's time), the final audio and video rows the
  decoders get, the audio step coefficients (velocity of step i = (after - before) / coef[i]) and sigmas.
The mask probe of t863 (probe/<arm>.npz) is kept in the code and switched off (T902_PROBE=1 turns it on): #863
answered what the mask keeps.
A rerun skips the timed gens already there.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.transformers.minimax_h3.sol_prepass import SolPrepass
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.tensor import local_device_to_torch
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

PLAN = os.environ["T902_PLAN"]
SEEDS = [int(s) for s in os.environ.get("T902_SEEDS", "0,1").split(",")]
DEADLINE = float(os.environ["T902_DEADLINE"])  # epoch: no gen starts that would run past it
ROOT = Path(os.environ["T902_ROOT"])
PROMPTS = json.loads(Path(os.environ["T902_PROMPTS"]).read_text())
FRAMES, STEPS = 158, 9  # 6 s; 8 forwards
# arm -> (dense steps, dense layers, tau, sinks); "dense" is Sol off
SOL = {"card13": (2, 0, 1.13, 1), "d3": (3, 0, 1.13, 1), "d4": (4, 0, 1.13, 1), "ns": (2, 0, 1.13, 0)}
PROBE_BUDGET_S = 60.0
EST = dict(cold=45.0, timed=14.0)  # first guesses (t828 on blx04); a gen replaces them

CAP: dict = {}
PROBE: dict = dict(on=False)


class _OutOfTime(Exception):
    pass


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


# ----------------------------------------------------------------------------- wrappers (no model code changes)

_denoise_orig = MiniMaxH3Pipeline._denoise
_denoise_sig = inspect.signature(_denoise_orig)
_set_sol_orig = MiniMaxH3Pipeline._set_sol_attention
_set_sol_sig = inspect.signature(_set_sol_orig)
_forward_orig = SolPrepass.forward


def _denoise(self, *args, **kwargs):
    a = _denoise_sig.bind(self, *args, **kwargs).arguments
    CAP["audio0"] = a["audio_rows"].detach().float().cpu().clone()
    CAP["num_cond_audio"] = int(a["layout"].num_condition_audio_rows)
    CAP["num_cond_video"] = int(a["layout"].num_condition_video_rows)
    CAP["sequence_length"] = int(a["layout"].sequence_length)
    CAP["t_denoise_in"] = time.perf_counter()
    try:
        out = _denoise_orig(self, *args, **kwargs)
    finally:
        CAP["t_denoise_out"] = time.perf_counter()
    video_rows, audio_rows = out
    CAP["audio_final"] = audio_rows.detach().float().cpu().clone()
    CAP["video_final"] = video_rows.detach().float().cpu().to(torch.float16)
    try:
        sch = a["audio_scheduler"]
        CAP["coef"] = [float(sch.step_coefficient(i)) for i in range(len(CAP["t_in"]))]
        CAP["audio_timesteps"] = [float(t) for t in sch.timesteps]
    except Exception as err:  # the latents are the record; the coefficients are a convenience
        CAP.setdefault("errors", []).append(f"coef: {err!r}")
    return out


def _set_sol(self, *args, **kwargs):
    a = _set_sol_sig.bind(self, *args, **kwargs).arguments
    CAP["sol_req"] = dict(rung=int(a["rung"]), logical_n=int(a["logical_n"]), sink_tokens=int(a["sink_tokens"]), sp=int(self.sp_factor))
    return _set_sol_orig(self, *args, **kwargs)


def _read_mask(pre, mask, step, layer):
    geo = pre.geo
    host = ttnn.to_torch(
        mask,
        mesh_composer=ttnn.ConcatMesh2dToTensor(
            pre.mesh_device, dims=[0, 1] if pre.sp_axis == 0 else [1, 0], mesh_shape=tuple(pre.mesh_device.shape)
        ),
    )
    cols = torch.cat([torch.arange(s * geo.nb_pad, s * geo.nb_pad + geo.nb) for s in range(geo.shards)])
    m = host[:, :, : geo.nb].float()[..., cols]  # [shards, heads, nb, shards * nb]
    lo, hi = float(m.min()), float(m.max())
    m = m.permute(1, 0, 2, 3).reshape(m.shape[1], geo.shards * geo.nb, geo.shards * geo.nb)  # [heads, Q block, K block]
    if "geo" not in PROBE:
        PROBE["geo"] = dict(
            shards=geo.shards, rows=geo.rows, logical_n=geo.logical_n, block=geo.block, nb=geo.nb, nb_pad=geo.nb_pad,
            host_shape=list(host.shape), sp_axis=int(pre.sp_axis), mesh=list(pre.mesh_device.shape), prepass_key=repr(pre._key),
        )
        PROBE["lengths"] = geo.block_lengths()[:, : geo.nb].reshape(-1).numpy().astype(np.int16)
    return dict(
        step=step, layer=layer, lo=lo, hi=hi, reused=bool(pre.last_mask_reused),
        mean=m.mean(0).to(torch.float16).numpy(),  # share of heads keeping each (Q block, K block) pair exact
        head_q=m.mean(2).to(torch.float16).numpy(),  # [heads, Q block]: share of K blocks (padding included) kept
    )


def _forward(self, q, k, v, **kwargs):
    out = _forward_orig(self, q, k, v, **kwargs)
    if PROBE.get("on"):
        layer, step = PROBE["layer"], PROBE["step"] + 1  # the step this forward belongs to, from 1
        PROBE["layer"] += 1
        PROBE["calls"][step] = PROBE["calls"].get(step, 0) + 1
        want = step in PROBE["steps"] and (layer % PROBE["stride"] == 0 or layer == 49)
        if want and PROBE["error"] is None and PROBE["spent"] < PROBE_BUDGET_S:
            t = time.perf_counter()
            try:
                PROBE["recs"].append(_read_mask(self, out["block_mask"], step, layer))
            except Exception as err:  # a probe fault never costs the gen
                PROBE["error"] = repr(err)
                logger.warning(f"t902 probe off: {err!r}")
            dt = time.perf_counter() - t
            if not PROBE["spent"]:  # all layers of three steps if they fit the budget, else every stride-th layer
                PROBE["stride"] = max(1, math.ceil(150 * dt / (0.8 * PROBE_BUDGET_S)))
                PROBE["first_read_s"] = dt
            PROBE["spent"] += dt
    return out


MiniMaxH3Pipeline._denoise = _denoise
MiniMaxH3Pipeline._set_sol_attention = _set_sol
SolPrepass.forward = _forward


# ----------------------------------------------------------------------------- plan and gens


def _host_state():
    mem = dict(line.split(":") for line in Path("/proc/meminfo").read_text().splitlines())
    return dict(load1=round(os.getloadavg()[0], 1), mem_free_gb=round(int(mem["MemAvailable"].split()[0]) / 2**20, 1))


def _sol(arm):
    return None if arm == "dense" else SOL[arm]


def _plan():
    """[(arm, [prompt keys], arm folder)] in run order."""
    plan = []
    for entry in PLAN.split(","):
        arm, prompts = entry.split(":")
        plan.append((arm, prompts.split("+"), ROOT / arm))
    return plan


def _todo(prompts, out):
    log = out / "results.jsonl"
    recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()] if log.exists() else []
    have = {(r["prompt"], r["seed"]) for r in recs if r["kind"] == "timed"}
    return [(p, s) for p in prompts for s in SEEDS if (p, s) not in have]


def _set_arm(arm):
    for key in [k for k in os.environ if k.startswith("H3_SOL_")]:
        del os.environ[key]
    sol = _sol(arm)
    if sol:
        steps, layers, tau, sinks = sol
        os.environ.update(
            H3_SOL_ATTN="1", H3_SOL_DENSE_STEPS=str(steps), H3_SOL_DENSE_LAYERS=str(layers), H3_SOL_TAU=str(tau), H3_SOL_SINKS=str(sinks)
        )


def _gen(pipeline, prompt, seed, probe_steps=()):
    CAP.clear()
    CAP.update(t_in=[], t_out=[], audio_steps=[], sigma=[])
    PROBE.clear()
    PROBE.update(on=bool(probe_steps), steps=tuple(probe_steps), step=0, layer=0, spent=0.0, recs=[], error=None, stride=1, calls={})

    def on_event(event):
        if type(event).__name__ != "DenoiseStep":
            return
        CAP["t_in"].append(time.perf_counter())
        try:
            rows = local_device_to_torch(pipeline._tt_audio.value)
            a0 = CAP["audio0"]  # the device tensor holds the target rows only
            n = a0.shape[0] - CAP["num_cond_audio"]
            CAP["audio_steps"].append(rows.reshape(-1, a0.shape[-1])[:n].float().cpu().clone())
        except Exception as err:  # a failed read loses the latent of this step, not the clip
            CAP.setdefault("errors", []).append(f"audio read after step {len(CAP['t_in'])}: {err!r}")
        CAP["sigma"].append(float(event.sigma))
        PROBE["step"], PROBE["layer"] = len(CAP["t_in"]), 0
        CAP["t_out"].append(time.perf_counter())

    t = time.perf_counter()
    try:
        out = pipeline(
            PROMPTS[prompt]["render"], seed=seed, num_frames=FRAMES, height=768, width=1344, num_inference_steps=STEPS, on_event=on_event
        )
    finally:
        PROBE["on"] = False
    end = time.perf_counter()
    t_in, t_out, d_in, d_out = CAP["t_in"], CAP["t_out"], CAP["t_denoise_in"], CAP["t_denoise_out"]
    hook = sum(b - a for a, b in zip(t_in, t_out))
    rec = {
        "wall_s": round(end - t, 3),
        # wall = to_denoise + sum(step_ms) + denoise_tail + decode + hook; step_ms[0] also holds the denoise set-up
        "to_denoise_s": round(d_in - t, 3),
        "step_ms": [round((b - a) * 1e3, 1) for a, b in zip([d_in] + t_out[:-1], t_in)],
        "denoise_tail_s": round(d_out - t_out[-1], 3),
        "decode_s": round(end - d_out, 3),
        "hook_s": round(hook, 3),
        "probe_s": round(PROBE["spent"], 3),  # inside the step times of a cold gen
        "errors": CAP.get("errors", []),
    }
    return out, rec


def _save_latents(stem):
    np.savez(
        f"{stem}.lat.npz",
        audio0=CAP["audio0"].numpy(),
        audio_steps=torch.stack(CAP["audio_steps"]).numpy() if CAP["audio_steps"] else np.zeros(0),
        audio_final=CAP["audio_final"].numpy(),
        video_final=CAP["video_final"].numpy(),
        coef=np.array(CAP.get("coef", [])),
        sigma=np.array(CAP["sigma"]),
        audio_timesteps=np.array(CAP.get("audio_timesteps", [])),
        meta=json.dumps({k: CAP.get(k) for k in ("num_cond_audio", "num_cond_video", "sequence_length", "sol_req")}),
    )


def _save_probe(path, arm):
    recs = PROBE["recs"]
    meta = dict(
        arm=arm, sol=_sol(arm), geo=PROBE.get("geo"), calls=PROBE["calls"], stride=PROBE["stride"], error=PROBE["error"],
        spent_s=PROBE["spent"], first_read_s=PROBE.get("first_read_s"), steps=[r["step"] for r in recs],
        layers=[r["layer"] for r in recs], lo=[r["lo"] for r in recs], hi=[r["hi"] for r in recs],
        reused=[r["reused"] for r in recs], sol_req=CAP.get("sol_req"), audio_rows=int(CAP["audio0"].shape[0]),
        num_cond_audio=CAP.get("num_cond_audio"), num_cond_video=CAP.get("num_cond_video"),
    )
    if not recs:
        logger.warning(f"t902 probe {arm}: no mask read ({meta})")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, mean=np.stack([r["mean"] for r in recs]), head_q=np.stack([r["head_q"] for r in recs]),
        lengths=PROBE["lengths"], meta=json.dumps(meta),
    )
    tmp.rename(path)
    logger.info(f"t902 probe {arm}: {len(recs)} masks, {PROBE['spent']:.1f} s, stride {PROBE['stride']}, calls {PROBE['calls']}")


def _write(output, stem):
    export_video_audio_yuv(
        output.video,
        f"{stem}.mp4",
        fps=output.fps,
        audio=Audio(waveform=output.audio[0], sampling_rate=output.sampling_rate),
    )
    np.save(f"{stem}.npy", torch.as_tensor(output.audio[0]).float().cpu().numpy())


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t902(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    plan = _plan()
    for arm, prompts, _ in plan:
        assert arm == "dense" or arm in SOL, f"unknown arm {arm}"
        assert all(p in PROMPTS for p in prompts), f"unknown prompt in {prompts}"
    pipeline = None
    est = dict(EST)
    for arm, prompts, out in plan:
        mark = out / f"done.{'+'.join(prompts)}.{'+'.join(map(str, SEEDS))}"
        out.mkdir(parents=True, exist_ok=True)
        log = out / "results.jsonl"
        todo = _todo(prompts, out)
        if not todo:
            if not mark.exists():
                mark.write_text("resumed with nothing left\n")
            continue
        sol = _sol(arm)
        probe = ROOT / "probe" / f"{arm}.npz"
        # three sparse steps: the first, a middle one and the last
        probe_steps = () if sol is None or probe.exists() or os.environ.get("T902_PROBE") != "1" else (sol[0] + 1, 6, STEPS - 1)
        if pipeline is None:
            pipeline = MiniMaxH3Pipeline.create_pipeline(
                mesh_device=mesh_device,
                weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                task="t2va",
                vae_output_type="yuv420",
                warmup=False,
            )
        _set_arm(arm)
        env = {k: v for k, v in os.environ.items() if k.startswith("H3_SOL_")}

        def run(prompt, seed, kind, probe_steps=()):
            need = est["timed"] * 1.4 if kind == "timed" else est["cold"] + (PROBE_BUDGET_S if probe_steps else 0.0) + est["timed"]
            if time.time() + need > DEADLINE:
                raise _OutOfTime(f"{arm} {prompt} s{seed} {kind}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
            output, rec = _gen(pipeline, prompt, seed, probe_steps)
            stem = out / (f"{prompt}_s{seed}" if kind == "timed" else f"cold_{prompt}_s{seed}")
            _save_latents(stem)
            if kind == "timed":
                est["timed"] = rec["wall_s"]
                _write(output, stem)
            else:
                est["cold"] = max(20.0, rec["wall_s"] - rec["probe_s"])
                if probe_steps:
                    _save_probe(probe, arm)
            rec.update(prompt=prompt, seed=seed, kind=kind, arm=arm, frames=FRAMES, steps=STEPS, sol=env, plan=PLAN)
            rec.update(_host_state())
            rec.update(box=os.environ.get("T902_BOX", ""), job=os.environ.get("T902_JOB", ""), sol_req=CAP.get("sol_req"))
            with log.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            logger.info(f"t902 gen {json.dumps(rec)}")

        try:
            for i, prompt in enumerate(dict.fromkeys(p for p, _ in todo)):
                run(prompt, next(s for p, s in todo if p == prompt), "cold", probe_steps if i == 0 else ())
            for prompt, seed in todo:
                run(prompt, seed, "timed")
        except _OutOfTime as err:
            logger.warning(f"t902 out of time, a rerun resumes: {err}")
            return
        mark.write_text(f"{time.strftime('%F %T', time.gmtime())} UTC\n")
        logger.info(f"t902 arm done: {arm} {prompts}")
    logger.info("t902 done")
