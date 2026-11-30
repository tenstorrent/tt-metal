# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1048 device job (from t1039's drive_t1039.py): the slow-camera switch table. Text jobs, 10 s (243 frames) at
1344x768 with sound, 8 forwards, shift 12 video / 3 audio, the pipeline's own export preset, on the slow-camera
wording of cases 4 and 1 (cases.json), seeds 42 and 43. Every arm of a clip starts from the same noise (same seed; the
sha256 of the starting noise is in results.jsonl).

One process, one model load, warmup=False, yuv420, the bucketed path on the five-rung ladder, no attention, low-res
or sampler switch in the environment at the load: the tree's own defaults (Sol attention for these jobs). The math
switches (exact labels) are set by run1048.sh before the load. Per request the driver sets
  MINIMAX_H3_SAMPLER=euler or =lcm   (the pipeline reads it per job; checked against its `sampler: lcm` log line)
  H3_SOL_DENSE_JOB=1                 for a dense arm (every step dense on the same traces); unset for the tree default
and records the per-step dense flags the pipeline computed (checked: dense = 8 dense steps; tree default = 3 dense
steps then 5 sparse ones).

Labels (T1048_LABEL = <file>-<part>; run1048.sh picks the model file and the math switches):
  <file>-served    served math: seed by seed, case by case: Euler and LCM on the tree default, then both dense (16 clips)
  <file>-exact     exact math, dense: Euler and LCM (8 clips)
  <file>-exactsol  exact math, tree default attention: Euler and LCM (8 clips)
  turbo6-served    the Turbo file at 6 forwards (message id 1905), loaded with sulphur's serving switches
                   (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3; run1048.sh sets them): Euler, Sol (3 dense
                   steps then 3 sparse ones) and dense (8 clips); the decoded yuv420p frames of every clip are also
                   written raw to frames/<clip>.yuv, before the export, for the pairs and the web app's encode
  <turbo|mystic>-cq_base, -cq_qkv   the QKV confirm (CONFIRM-RULE.txt): served math, and QKV hifi4 alone on it; Euler.
                   turbo: Sol, cases 4, 1, 2, 3 x seeds 42-44 at 8 forwards (12 clips), then the same 12 at 6
                   forwards (clips named sol6; an error there ends the add-on, not the job); mystic: dense, cases
                   4, 1, 2, 3 x seeds 42-45 (16 clips)
Order: one untimed warm-up clip (8 forwards, the attention of the label's first arm, seed 1, not kept), then the
clips. Clips are <file>-<euler|lcm>-<served|exact>-<sol|dense>-c<case>-s<seed>.mp4; a clip on disk is skipped, so a
rerun resumes. Copied into the job's tree copy for one broker job, removed after; never on a code branch.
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
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1048_ROOT"])
DEADLINE = float(os.environ["T1048_DEADLINE"])
LABEL = os.environ["T1048_LABEL"]
CASES = json.loads(Path(os.environ["T1048_CASES"]).read_text())
JOB = os.environ.get("T1048_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
FILE, PART = LABEL.split("-")
SIX = FILE == "turbo6"  # Turbo at its served 6 forwards, under serving's Sol switches, frames kept raw
FORWARDS = 6 if SIX else 8
WEIGHTS = {
    "turbo": policy.EROS_MAX_V1_TURBO,
    "turbo6": policy.EROS_MAX_V1_TURBO,
    "mystic": policy.EROS_MAX_V1_TURBO_MYSTIC_025,
}[FILE]
SERVING = {"H3_SOL_ATTN": "1", "H3_SOL_TAU": "1.13", "H3_SOL_DENSE_STEPS": "3"} if SIX else {}
# split_<switch>: one exactness switch alone on the served math (Euler, Sol); subset: the switches named in
# T1048_SUBSET (run1048.sh reads subset.pick), Euler, dense. SPLIT-RULE.txt.
SPLIT = {
    "agmm": "MINIMAX_H3_AGMM_MODE",
    "qkv": "MINIMAX_H3_QKV_MM_FIDELITY",
    "ffup": "MINIMAX_H3_FF_UP_MM_FIDELITY",
    "sdpa": "MINIMAX_H3_SDPA_MM_FIDELITY",
    "vae": "H3_VAE_DECODER_MM_FIDELITY",
}
ONE = PART.startswith("split_") or PART == "subset"
CQ = PART in ("cq_base", "cq_qkv")  # the QKV confirm
MATH = PART.replace("_", "") if CQ else PART if ONE else "served" if PART == "served" else "exact"
ON = [SPLIT[x] for x in ([PART[6:]] if PART.startswith("split_") else os.environ["T1048_SUBSET"].split(","))] if ONE else [SPLIT["qkv"]] if PART == "cq_qkv" else []
EXACT = {
    "MINIMAX_H3_AGMM_MODE": "accurate",
    "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4",
    "H3_VAE_DECODER_MM_FIDELITY": "HiFi4",
}
ARMS = {
    "served": (("euler", "sol"), ("lcm", "sol"), ("euler", "dense"), ("lcm", "dense")),
    "exact": (("euler", "dense"), ("lcm", "dense")),
    "exactsol": (("euler", "sol"), ("lcm", "sol")),
}.get(PART) or ((("euler", "dense"),) if PART == "subset" else (("euler", "sol"),))
assert ONE or CQ or PART in ("served", "exact", "exactsol"), PART
if SIX:
    ARMS = (("euler", "sol"), ("euler", "dense"))
# (sampler, attention, case, seed): a seed at a time, so a job that is cut short leaves whole clips of every arm
CLIPS = [(s, a, c, seed) for seed in (42, 43) for c in ("4", "1") for s, a in ARMS]
if CQ:
    ARMS = (("euler", "dense" if FILE == "mystic" else "sol"),)
    CLIPS = [("euler", ARMS[0][1], c, seed) for seed in (42, 43, 44, 45)[: 4 if FILE == "mystic" else 3] for c in "4123"]
    if FILE == "turbo":  # the add-on: the same clips at 6 forwards, after the 8-forward ones
        CLIPS += [("euler", "sol6", c, seed) for _, _, c, seed in list(CLIPS)]
FLAGS = {"dense": [True] * FORWARDS, "sol": [True] * 3 + [False] * (FORWARDS - 3), "sol6": [True] * 3 + [False] * 3}
FORWARD_S = 1.95 if MATH == "served" or CQ else 3.6  # a dense forward before this label's jobs have measured one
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
    "attention: ",
)


def forwards_of(attention):
    return 6 if attention == "sol6" else FORWARDS


def name_of(sampler, attention, case, seed):
    return f"{FILE}-{sampler}-{MATH}-{attention}-c{case}-s{seed}"


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s():
    """Longest steady forward of a kept clip seen so far in this label's jobs (progress.jsonl is written step by
    step), at most twice the first guess: one stalled step must not end every later job early."""
    best = 0.0
    p = ROOT / "progress.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("step", 0) > 1 and not str(rec.get("name", "")).startswith("warm_"):
                best = max(best, float(rec.get("step_s", 0.0)))
    return min(best, 2 * FORWARD_S)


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
def test_t1048(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k == policy.SAMPLER_ENV]:
        if k not in SERVING:
            del os.environ[k]
    assert {k: os.environ.get(k) for k in SERVING} == SERVING, {k: os.environ.get(k) for k in SERVING}
    math_env = {k: os.environ.get(k) for k in EXACT}
    assert math_env == (EXACT if MATH == "exact" else {k: EXACT[k] if k in ON else None for k in EXACT}), math_env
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
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    requested = pipeline._requested_sol_schedule()
    assert requested is not None, "the tree default for this pipeline is dense: the arm list assumes Sol attention"
    lowres_default = pipeline.lowres_default_requests()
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
            "math": MATH,
            "requested_sol": str(requested),
            "sol_preset": pipeline._sol_preset(),
            "lowres_default_requests": [str(r) for r in lowres_default],
            "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
            "sampler_table": {
                k: {str(j): list(a) for j, a in v.items()} for k, v in policy.SAMPLER_LCM_DEFAULT.items()
            },
        },
    )
    logger.info(f"t1048 loaded in {time.perf_counter() - t0:.1f} s")

    # path proof for every request (driver side: the pipeline file is not touched)
    req = {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step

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

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("dense_step_args", []).append([step, bool(first_stage), bool(kw.get("after_lowres"))])
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step

    def fits(name, first, forwards=FORWARDS):
        per = _forward_s() or FORWARD_S
        need = 12.0 + forwards * per * 1.04 + (60.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1048 {stopped[0]}")
            return False
        return True

    def render(name, sampler, attention, case, seed, keep=True):
        marks, steps, lines = {}, [], []
        forwards = forwards_of(attention)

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
        os.environ[policy.SAMPLER_ENV] = sampler
        os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
        if attention == "dense":
            os.environ[policy.SOL_DENSE_JOB_ENV] = "1"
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
            os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        lcm_ran = any("sampler: lcm" in line for line in lines)
        rec = {
            "name": name,
            "file": FILE,
            "math": MATH,
            "sampler": sampler,
            "attention": attention,
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "math_env": math_env,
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
        if error is None and rec["sampler_ran"] != sampler:
            error = AssertionError(f"{name}: asked for {sampler}, the pipeline ran {rec['sampler_ran']}")
        if error is None and len(steps) != forwards:
            error = AssertionError(f"{name}: {len(steps)} forwards ran, not {forwards}")
        if error is None and req.get("dense_steps", [])[-forwards:] != FLAGS[attention]:
            error = AssertionError(f"{name}: attention {attention}, dense flags {req.get('dense_steps')}")
        if error is None and any("low-res" in line for line in lines):
            error = AssertionError(f"{name}: a low-res line in the log: {[x for x in lines if 'low-res' in x][:2]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            video = out.video
            if SIX:  # the decoded frames, raw, before any encode
                t = time.perf_counter()
                video = video.result() if hasattr(video, "result") else video
                video = np.ascontiguousarray(video)
                (ROOT / "frames").mkdir(exist_ok=True)
                video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
                os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
                rec.update(
                    frames_shape=list(video.shape),
                    frames_dtype=str(video.dtype),
                    frames_sha256=hashlib.sha256(video.tobytes()).hexdigest()[:16],
                    frames_s=round(time.perf_counter() - t, 3),
                )
            t = time.perf_counter()
            export_video_audio_yuv(
                video,
                str(ROOT / f"{name}.tmp.mp4"),
                fps=out.fps,
                audio=Audio(waveform=out.audio[0], sampling_rate=out.sampling_rate),
            )
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(
                sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3)
            )
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1048 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    todo = [c for c in CLIPS if not (ROOT / f"{name_of(*c)}.mp4").exists()]
    try:
        if todo and fits("the warm-up clip", True):
            error = render(f"warm_j{JOB or int(time.time())}", "euler", ARMS[0][1], "4", 1, keep=False)
            if error is not None:
                raise error
            for sampler, attention, case, seed in todo:
                name = name_of(sampler, attention, case, seed)
                if not fits(name, False, forwards_of(attention)):
                    break
                error = render(name, sampler, attention, case, seed)
                if error is not None and attention == "sol6":  # the add-on must not cost the 8-forward cell its job
                    (ROOT / "addon_stopped").write_text(f"{name}: {type(error).__name__}: {error}"[:800] + "\n")
                    logger.warning(f"t1048 the 6-forward add-on ends at {name}: {error}")
                    break
                if error is not None:
                    raise error
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1048 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all((ROOT / f"{name_of(*c)}.mp4").exists() for c in CLIPS if c[1] != "sol6" or not (ROOT / "addon_stopped").exists()):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
