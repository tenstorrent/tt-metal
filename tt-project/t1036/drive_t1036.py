# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1036 device job (from t1030's drive_t1030.py): the single-pass sweep on 10Eros-Max v1.0 Turbo, dense, 10 s
(243 frames) at 1344x768 with sound. Seeds 6, 15 and 7 of the 20-seed study (cases.json) x 8 and 12 forwards x
video shift 12 and 6 (audio shift 3) x the pipeline's Euler step against the card's LCM step. The math (served or
exact) is the job's label: the fidelity switches are read at the model load (run1036.sh sets them). Copied into the
job's own tree copy for one broker job, removed after; never committed to a code branch.

One process, one model load of the file sulphur serves (v1/v1t.safetensors), warmup=False, yuv420, the bucketed
path on the five-rung ladder; every clip with H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 (set after the load, as
arm D's job did), the audio decoded untraced, the mp4 exported in the pipeline's own preset (x264 ultrafast crf 20).

Order: one untimed warm-up clip first (4 forwards, seed 6, not kept), then the clips in blocks of one step schedule
(forwards, shift): a schedule change rewrites the device's adaLN tables before the first forward, so the first clip
of a block carries that set-up; times.json reports it apart. Video shift: pipeline.video_shift, set before each
request; each request's sigmas (printed by the scheduler the pipeline built) and the sha256 of its starting noise
go into results.jsonl. Clips are <label>_<case>_f<forwards>_sh<shift>_<eu|lcm>.mp4. `eu` is the pipeline's own
Euler step on the device (as served); `lcm` is ComfyUI's sample_lcm on the host (the guarded edit of task 1030 in
the tree copy: x0 = x + sigma * v, then x = (1 - sigma_next) * x0 + sigma_next * fresh noise). A clip on disk is
skipped, so a rerun resumes. The two seed-6 served Euler 8-forward clips are task 1030's (job 544, same tree,
settings, noise and export preset): not rendered here.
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

ROOT = Path(os.environ["T1036_ROOT"])
DEADLINE = float(os.environ["T1036_DEADLINE"])
LABEL = os.environ["T1036_LABEL"]
CASES = json.loads(Path(os.environ["T1036_CASES"]).read_text())
JOB = os.environ.get("T1036_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
DENSE = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}  # arm D: every forward dense at full resolution
SCHEDULES = [(8, 12), (8, 6), (12, 12), (12, 6)]  # (forwards, video shift): one block each
# (case, forwards, shift, sampler)
CLIPS = [(c, f, sh, s) for f, sh in SCHEDULES for s in ("eu", "lcm") for c in ("s6", "s15", "s7")]
REUSED = {"served_s6_f8_sh12_eu", "served_s6_f8_sh6_eu"}  # task 1030's job 544 clips (post1036.py copies them)
SAMPLER = {"eu": None, "lcm": "lcm"}
FORWARD_S = {"served": 1.95, "exact": 3.7}[LABEL]  # a forward before this label's jobs have measured one
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "device (dispatch)", "blend  ")


def name_of(case, forwards, shift, sampler):
    return f"{LABEL}_{case}_f{forwards}_sh{shift}_{sampler}"


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s():
    """Longest steady forward seen so far in this label's jobs (progress.jsonl is written step by step)."""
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


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:5]:
        k, v = line.split(":")
        mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), "mem_free_gb": mem.get("MemFree"), "mem_avail_gb": mem.get("MemAvailable")}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1036(mesh_device):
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
        "dense": DENSE, "block0": seen, "default_video_shift": pm.VIDEO_SHIFT, "audio_shift": pipeline.audio_shift,
    })
    logger.info(f"t1036 loaded in {time.perf_counter() - t0:.1f} s; block 0 configs: {json.dumps(seen)}")

    # path proof for every request (driver side: the pipeline file is not touched)
    req = {}
    build0, draw0 = pipeline._build_schedulers, pm.draw_request_latents

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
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
        per = _forward_s() or FORWARD_S
        need = 10.0 + forwards * per * 1.04 + (45.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                logger.warning(f"t1036 {stopped[0]}")
            return False
        return True

    def render(name, case_key, forwards, shift, sampler, keep=True):
        case = CASES[case_key]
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
        pipeline._t1030_sampler = SAMPLER[sampler]
        pipeline.video_shift = float(shift)
        req.clear()
        pipeline._t1030_gen = torch.Generator().manual_seed(case["seed"] + 1)
        host = _host()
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
            "name": name, "case": case_key, "seed": case["seed"], "forwards": forwards, "shift_set": float(shift),
            "sampler": "lcm (host, ComfyUI sample_lcm)" if sampler == "lcm" else "euler (device, as served)",
            "math": LABEL, "audio_shift": pipeline.audio_shift, **req,
            "num_inference_steps": forwards + 1, "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host, "log": lines[:40],
        }
        if not keep:
            rec["warm_up"] = True
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            t = time.perf_counter()
            export_video_audio_yuv(out.video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps,
                                   audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate))
            np.save(ROOT / f"{name}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3))
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1036 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    todo = [c for c in CLIPS if name_of(*c) not in REUSED and not (ROOT / f"{name_of(*c)}.mp4").exists()]
    try:
        if todo and fits("the warm-up clip", 4, True):
            error = render(f"warm_j{JOB or int(time.time())}", "s6", 4, 12, "eu", keep=False)
            if error is not None:
                raise error
            for case_key, forwards, shift, sampler in todo:
                name = name_of(case_key, forwards, shift, sampler)
                if not fits(name, forwards, False):
                    break
                error = render(name, case_key, forwards, shift, sampler)
                if error is not None:
                    raise error
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1036 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all(name_of(*c) in REUSED or (ROOT / f"{name_of(*c)}.mp4").exists() for c in CLIPS):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
