# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1039 device job (from t1036's drive_t1036.py): LCM against Euler on the still-camera cases 1-4 of
/home/smarton/chat-run/fx-old/fixtures.json (cases.json holds their video_prompt strings), text jobs, 10 s (243 frames)
at 1344x768 with sound, served math, shift 12 video / 3 audio, the pipeline's own export preset. The sampler is the
pipeline's own: MINIMAX_H3_SAMPLER=euler or =lcm, set before each request (the pipeline reads it per job). Both arms of
a pair start from the same noise (same seed; the sha256 of the starting noise is in results.jsonl).

One process, one model load, warmup=False, yuv420, the bucketed path on the five-rung ladder. The job's label picks
the model file (run1039.sh sets it) and the clips:
  v1t        10Eros-Max v1.0 Turbo, every forward dense at full resolution (H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0):
             8 forwards, seeds 42-44 x cases 1-4 x Euler and LCM; then 6 forwards, seed 42 x cases 1-4 x both.
  mystic     Mystic 0.25, dense: 8 then 6 forwards, seed 42 x cases 1-4 x Euler and LCM.
             Then Euler alone at 8 forwards, seeds 43-44 x cases 1-4: RULES.txt takes a one-seed cell's S and L
             from the 8-forward Euler clips of its own model file.
  v1tsol     v1.0 Turbo with the tree's default attention (H3_SOL_ATTN unset: Sol-Attn for these jobs), LCM only:
             8 forwards, seeds 42-44 x cases 1-4; 6 forwards, seed 42 x cases 1-4. Compared with v1t's LCM clips.
  mysticsol  Mystic 0.25 with serving's Sol settings (H3_SOL_ATTN=1, tau 1.13, 3 dense steps), LCM only:
             6 forwards, seed 42 x cases 1-4 (serving runs its 8-forward text jobs over 6 s dense). Compared with
             mystic's LCM clips.
  v1tdefault v1.0 Turbo dense with MINIMAX_H3_SAMPLER unset (the tree's default table decides): case 1 seed 42 at
             8 and at 6 forwards. For the run of the default path on a landing head.
  v1tswitch  v1.0 Turbo dense, case 1 seed 42 at 8 forwards: MINIMAX_H3_SAMPLER unset, then =lcm. For the run of
             the opt-in switch on its landing head (post1039.py sets both beside the measured Euler and LCM clips).
Order: one untimed warm-up clip (4 forwards, not kept), then the clips in blocks of one step count, pairs together
(Euler then LCM): a step-count change rewrites the device's adaLN tables before the first forward, so the first clip
of a block carries that set-up. Clips are <label>_f<forwards>_<eu|lcm|auto>_ex<case>_s<seed>.mp4; a clip on disk is
skipped, so a rerun resumes. Copied into the job's tree copy for one broker job, removed after; never on a code branch.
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
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1039_ROOT"])
DEADLINE = float(os.environ["T1039_DEADLINE"])
LABEL = os.environ["T1039_LABEL"]
CASES = json.loads(Path(os.environ["T1039_CASES"]).read_text())
JOB = os.environ.get("T1039_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
DENSE = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
SERVED_SOL = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3", "MINIMAX_H3_LOWRES_STEPS": "0"}
EX = ("1", "2", "3", "4")


def _pairs(forwards, seeds, samplers):
    return [(forwards, s, c, seed) for seed in seeds for c in EX for s in samplers]


# label -> (weights, switches set after the load, clips as (forwards, sampler, case, seed))
LABELS = {
    "v1t": (policy.EROS_MAX_V1_TURBO, DENSE, _pairs(8, (42, 43, 44), ("eu", "lcm")) + _pairs(6, (42,), ("eu", "lcm"))),
    "mystic": (
        policy.EROS_MAX_V1_TURBO_MYSTIC_025,
        DENSE,
        _pairs(8, (42,), ("eu", "lcm")) + _pairs(6, (42,), ("eu", "lcm")) + _pairs(8, (43, 44), ("eu",)),
    ),
    "v1tsol": (
        policy.EROS_MAX_V1_TURBO,
        {"MINIMAX_H3_LOWRES_STEPS": "0"},
        _pairs(8, (42, 43, 44), ("lcm",)) + _pairs(6, (42,), ("lcm",)),
    ),
    "mysticsol": (policy.EROS_MAX_V1_TURBO_MYSTIC_025, SERVED_SOL, _pairs(6, (42,), ("lcm",))),
    "v1tdefault": (policy.EROS_MAX_V1_TURBO, DENSE, [(8, "auto", "1", 42), (6, "auto", "1", 42)]),
    "v1tswitch": (policy.EROS_MAX_V1_TURBO, DENSE, [(8, "auto", "1", 42), (8, "lcm", "1", 42)]),
}
WEIGHTS, SWITCHES, CLIPS = LABELS[LABEL]
SAMPLER = {"eu": "euler", "lcm": "lcm", "auto": None}
FORWARD_S = 1.95  # a dense forward before this label's jobs have measured one
KEEP = (
    "packed sequence",
    "adaLN tables",
    "program cache misses",
    "denoise breakdown",
    "VAE decode profile",
    "device (dispatch)",
    "blend  ",
    "sampler: lcm",
    "low-res",
    "Sol-Attn",
)


def name_of(forwards, sampler, case, seed):
    return f"{LABEL}_f{forwards}_{sampler}_ex{case}_s{seed}"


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
    return {
        "load1": round(os.getloadavg()[0], 1),
        "mem_free_gb": mem.get("MemFree"),
        "mem_avail_gb": mem.get("MemAvailable"),
    }


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1039(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k == policy.SAMPLER_ENV]:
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
    assert pipeline._lowres_weights() == WEIGHTS, pipeline._lowres_weights()
    os.environ.update(SWITCHES)
    assert pipeline.lowres_default_requests() == []
    if SWITCHES is DENSE:
        assert pipeline._requested_sol_schedule() is None
    else:
        assert pipeline._requested_sol_schedule() is not None
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    _append(
        "setup.jsonl",
        {
            "kind": "load",
            "load_s": round(time.perf_counter() - t0, 3),
            "weights": pipeline._lowres_weights(),
            "transformer_file": str(pipeline.transformer_file),
            "trace_denoise": pipeline.trace_denoise,
            "trace_audio_preset": trace_audio,
            "ladder": list(pipeline.bucket_ladder),
            "switches": switches,
            "after_load": dict(SWITCHES),
            "requested_sol": str(pipeline._requested_sol_schedule()),
            "video_shift": pm.VIDEO_SHIFT,
            "audio_shift": pipeline.audio_shift,
            "sampler_table": {
                k: {str(j): list(a) for j, a in v.items()} for k, v in policy.SAMPLER_LCM_DEFAULT.items()
            },
        },
    )
    logger.info(f"t1039 loaded in {time.perf_counter() - t0:.1f} s")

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
        need = 12.0 + forwards * per * 1.04 + (45.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1039 {stopped[0]}")
            return False
        return True

    def render(name, forwards, sampler, case, seed, keep=True):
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

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO",
        )
        os.environ.pop(policy.SAMPLER_ENV, None)
        if SAMPLER[sampler] is not None:
            os.environ[policy.SAMPLER_ENV] = SAMPLER[sampler]
        req.clear()
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(
                CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=forwards + 1, **REQUEST
            )
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            os.environ.pop(policy.SAMPLER_ENV, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        lcm_ran = any("sampler: lcm" in line for line in lines)
        rec = {
            "name": name,
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "sampler_set": SAMPLER[sampler],
            "sampler_ran": "lcm" if lcm_ran else "euler",
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "audio_shift": pipeline.audio_shift,
            "video_shift": pipeline.video_shift,
            **req,
            "num_inference_steps": forwards + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host,
            "log": lines[:40],
        }
        if not keep:
            rec["warm_up"] = True
        if error is None and SAMPLER[sampler] is not None and rec["sampler_ran"] != SAMPLER[sampler]:
            error = AssertionError(f"{name}: asked for {SAMPLER[sampler]}, the pipeline ran {rec['sampler_ran']}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            t = time.perf_counter()
            export_video_audio_yuv(
                out.video,
                str(ROOT / f"{name}.tmp.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            np.save(ROOT / f"{name}.audio.npy", torch.as_tensor(out.audio[0]).float().cpu().numpy())
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(
                sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3)
            )
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1039 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    todo = [c for c in CLIPS if not (ROOT / f"{name_of(*c)}.mp4").exists()]
    try:
        if todo and fits("the warm-up clip", 4, True):
            error = render(f"warm_j{JOB or int(time.time())}", 4, "eu", "1", 42, keep=False)
            if error is not None:
                raise error
            for forwards, sampler, case, seed in todo:
                name = name_of(forwards, sampler, case, seed)
                if not fits(name, forwards, False):
                    break
                error = render(name, forwards, sampler, case, seed)
                if error is not None:
                    raise error
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1039 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all((ROOT / f"{name_of(*c)}.mp4").exists() for c in CLIPS):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
