# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1030 device job (from t1026's drive_t1026.py, cut down): the dense arm D of 10Eros-Max v1.0 Turbo, 10 s
(243 frames) at 1344x768 with sound, at 4, 8 and 12 forwards on seed 6 (arm D's prompt) and on old case 4 (seed 42).
A correctness check: the times in results.jsonl are data only. Copied into the job's own tree copy for one broker
job, removed after; never committed to a code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors, run1030.sh), warmup=False, yuv420, the
bucketed path on the five-rung ladder; every clip with H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 (set after the
load, as arm D's job did), the audio decoded untraced, the mp4 exported lossless (LTX_EXPORT_LOSSLESS=1).
  label exact:  the fidelity switches of run1030.sh at their most exact
  label served: no fidelity switch (the control: arm D as served, and the same at more forwards)
  label shift:  no fidelity switch, the default export (crf 20, as arm D's clip, so the shimmer numbers compare):
                the shift table of the coordinator's update of 21:20 PST 11-29. 4 forwards at video shift 12 (as
                served), 8, 6, 4 and 3, set through pipeline.video_shift before each request; 4 forwards on the
                sigma list 1, 0.95, 0.85, 0.6, 0, set here by a wrapper around pipeline._build_schedulers that
                calls the video scheduler's set_timesteps(sigmas=...) (used verbatim, no shift); 8 forwards at
                shift 6 and at shift 12. The audio shift stays 3. Each request's sigmas and the sha256 of its
                starting noise go into results.jsonl (wrappers in this file; no pipeline edit is active).
Clips are <label>_<case>_f<forwards>[_<sampler>].mp4. Sampler None is the pipeline's own Euler step on device;
`hoststate` is the same Euler step with the latent kept in fp32 on the host; `lcm` is the card's sampler (both
through the guarded edit in this task's tree copy). The last two kinds are extras: a failure is recorded
(<name>.failed) and the job goes on. A clip on disk is skipped, so a rerun resumes.
"""
from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import EROS_MAX_V1_TURBO, MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1030_ROOT"])
DEADLINE = float(os.environ["T1030_DEADLINE"])
MAXCLIP = float(os.environ.get("T1030_MAXCLIP", "450"))  # a clip that needs more, as a job's first, fits no 600 s job
LABEL = os.environ["T1030_LABEL"]
CASES = json.loads(Path(os.environ["T1030_CASES"]).read_text())
JOB = os.environ.get("T1030_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
DENSE = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}  # arm D: every forward dense at full resolution
# (case, forwards, sampler, required)
CLIPS = {
    "exact": [
        ("s6", 4, None, True),
        ("s6", 8, None, True),
        ("s6", 12, None, True),
        ("ex4", 4, None, True),
        ("ex4", 8, None, True),
        ("ex4", 12, None, True),
        ("s6", 4, "hoststate", False),
        ("s6", 8, "lcm", False),
        ("ex4", 8, "lcm", False),
    ],
    "served": [
        ("s6", 4, None, True),
        ("s6", 8, None, True),
        ("ex4", 4, None, True),
        ("ex4", 8, None, True),
        ("s6", 12, None, True),
        ("s6", 8, "lcm", False),
    ],
    "shift": [
        (c, f, a, True)
        for c in ("s6", "ex4")
        for f, a in ((4, "sh12"), (4, "sh8"), (4, "sh6"), (4, "sh4"), (4, "sh3"), (4, "list"), (8, "sh6"), (8, "sh12"))
    ],
}[LABEL]
SIGMA_LIST = (1.0, 0.95, 0.85, 0.6, 0.0)  # the `list` arm: 4 forwards
SAMPLER = {"hoststate": "euler_host", "lcm": "lcm"}
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile")


def name_of(case, forwards, sampler):
    return f"{LABEL}_{case}_f{forwards}" + (f"_{sampler}" if sampler else "")


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s():
    """Longest steady forward seen so far in this label's jobs (progress.jsonl is written step by step, so a job
    that was stopped inside a clip still tells the next one how long a forward takes)."""
    best = 0.0
    p = ROOT / "progress.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("step", 0) > 1:
                best = max(best, float(rec.get("step_s", 0.0)))
    return best


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1030(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_"))]:
        del os.environ[k]
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline._lowres_weights() == EROS_MAX_V1_TURBO, pipeline._lowres_weights()
    os.environ.update(DENSE)
    assert pipeline.lowres_default_requests() == [] and pipeline._requested_sol_schedule() is None
    block = pipeline._transformer.transformer_blocks[0]
    seen = {}
    for label, get in {
        "sdpa": lambda: block.attn.sdpa_compute_kernel_config,
        "qkv": lambda: block.attn.qkv_compute_kernel_config,
        "ff1": lambda: block.ff1_compute_kernel_config,
        "agmm_mode": lambda: getattr(block, "agmm_mode", None) or getattr(block.attn, "agmm_mode", None),
    }.items():
        try:
            seen[label] = str(get())[:300]
        except Exception as e:  # the record is a help, not a gate
            seen[label] = f"not read: {type(e).__name__}"
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    _append("setup.jsonl", {
        "kind": "load", "load_s": round(time.perf_counter() - t0, 3), "weights": pipeline._lowres_weights(),
        "transformer_file": str(pipeline.transformer_file), "trace_denoise": pipeline.trace_denoise,
        "trace_audio_preset": trace_audio, "ladder": list(pipeline.bucket_ladder), "switches": switches,
        "dense": DENSE, "block0": seen, "fallback": os.environ.get("T1030_FALLBACK", ""),
    })
    logger.info(f"t1030 loaded in {time.perf_counter() - t0:.1f} s; block 0 configs: {json.dumps(seen)}")

    # path proof for every request, and the `list` arm's schedule (driver side: the pipeline file is not touched)
    req = {}
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        if req.get("sigma_list"):
            scheduler.set_timesteps(sigmas=torch.tensor(req["sigma_list"], dtype=torch.float32))
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["noise_sha256"] = {
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16],
        }
        return out

    pipeline._build_schedulers, pm.draw_request_latents = build, draw

    def fits(name, forwards, first):
        per = _forward_s()
        need = (150.0 if first else 45.0) + forwards * (per * 1.25 if per else 8.0)
        if per and 150.0 + forwards * per * 1.25 > MAXCLIP:
            return "never", 150.0 + forwards * per * 1.25
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                logger.warning(f"t1030 {stopped[0]}")
            return "later", need
        return "now", need

    def render(name, case, forwards, sampler):
        marks, steps, lines = {}, [], []

        def on_event(event):
            now = time.perf_counter()
            kind = type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        pipeline._t1030_sampler = SAMPLER.get(sampler)
        arm = sampler if LABEL == "shift" else None
        pipeline.video_shift = float(arm[2:]) if arm and arm.startswith("sh") else pm.VIDEO_SHIFT
        req.clear()
        if arm == "list":
            req["sigma_list"] = list(SIGMA_LIST)
        pipeline._t1030_gen = torch.Generator().manual_seed(case["seed"] + 1)
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(case["video_prompt"], seed=case["seed"], on_event=on_event, num_inference_steps=forwards + 1, **REQUEST)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            pipeline._t1030_sampler = None
            pipeline.video_shift = pm.VIDEO_SHIFT
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name, "case": case_key, "seed": case["seed"], "forwards": forwards, "arm": arm,
            "sampler": SAMPLER.get(sampler, "euler (device)"), "video_shift": None if arm == "list" else pipeline.video_shift,
            "audio_shift": pipeline.audio_shift, **req,
            "num_inference_steps": forwards + 1, "render_s": round(end - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "log": lines[:40],
        }
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        else:
            t = time.perf_counter()
            export_video_audio_yuv(out.video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps,
                                   audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
            np.save(ROOT / f"{name}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3))
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1030 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    first = True
    try:
        for case_key, forwards, sampler, required in CLIPS:
            name = name_of(case_key, forwards, sampler)
            if any((ROOT / f"{name}.{ext}").exists() for ext in ("mp4", "failed", "skip")):
                continue
            verdict, need = fits(name, forwards, first)
            if verdict == "never":
                (ROOT / f"{name}.skip").write_text(f"about {need:.0f} s: does not fit one 600 s job\n")
                _append("results.jsonl", {"name": name, "skipped": f"about {need:.0f} s: does not fit one 600 s job"})
                continue
            if verdict == "later":
                break
            error = render(name, CASES[case_key], forwards, sampler)
            first = False
            if error is not None:
                if required:
                    raise error
                (ROOT / f"{name}.failed").write_text(f"{type(error).__name__}: {error}"[:800] + "\n")
                logger.warning(f"t1030 extra clip {name} failed and is left out: {type(error).__name__}: {str(error)[:300]}")
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1030 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all(any((ROOT / f"{name_of(c, f, s)}.{ext}").exists() for ext in ("mp4", "failed", "skip")) for c, f, s, _ in CLIPS):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
