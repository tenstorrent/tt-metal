# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1049 device job (from t1048's drive_t1048.py): the Mystic LoRA strength rows. Text jobs, 10 s (243 frames) at
1344x768 with sound, 8 forwards, Euler, shift 12 video / 3 audio, served math (no math switch), the pipeline's own
export (x264 ultrafast crf 20, no sharpen: the /v1 path), on the slow-camera wording of cases 4 and 1 (cases.json),
seeds 42 and 43. Every strength starts a clip from the same noise (same seed; the sha256 of the starting noise is in
results.jsonl).

One process, one model load, warmup=False, yuv420, the bucketed path on the five-rung ladder, no attention, low-res
or sampler switch in the environment at the load: the tree's own defaults (Sol attention for these files). Per
request the driver sets MINIMAX_H3_SAMPLER=euler and H3_SOL_DENSE_JOB=1 (every step dense on the same traces: what
sulphur serves for a Mystic text job at 8 forwards longer than 6 s) and records the per-step dense flags.

Labels (T1049_LABEL; run1049.sh picks the model file):
  s025  the served file v1tm025.safetensors (its header hash must be policy.EROS_MAX_V1_TURBO_MYSTIC_025)
  s020  this task's fuse of the same base and LoRA at 0.20 (v1tm020.safetensors)
  s015  the same at 0.15 (v1tm015.safetensors)
The two test files' stems are added to the pipeline module's EROS_MAX_TURBO_STEMS here, before the load, so the
tree treats them as it treats v1tm025 (Sol preset 10eros-max); nothing else in the tree is keyed by the stem, and no
table keyed by the header hash touches a dense text job at 8 forwards.
Order: one untimed warm-up clip (8 forwards, dense, seed 1, not kept), then the 4 clips <label>-c<case>-s<seed>.mp4;
a clip on disk is skipped, so a rerun resumes. Copied into the job's tree copy for one broker job, removed after;
never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import pytest
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1049_ROOT"])
DEADLINE = float(os.environ["T1049_DEADLINE"])
LABEL = os.environ["T1049_LABEL"]
CASES = json.loads(Path(os.environ["T1049_CASES"]).read_text())
JOB = os.environ.get("T1049_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
FORWARDS = 8
STRENGTH, STEM = {"s025": (0.25, "v1tm025"), "s020": (0.20, "v1tm020"), "s015": (0.15, "v1tm015")}[LABEL]
TEST_STEMS = ("v1tm015", "v1tm020")
KNOWN = (policy.EROS_MAX_V1_TURBO, policy.EROS_MAX_V1_TURBO_MYSTIC, policy.EROS_MAX_V1_TURBO_MYSTIC_025)
SAMPLER, ATTENTION = "euler", "dense"
EXACT = (
    "MINIMAX_H3_AGMM_MODE",
    "MINIMAX_H3_QKV_MM_FIDELITY",
    "MINIMAX_H3_FF_UP_MM_FIDELITY",
    "MINIMAX_H3_SDPA_MM_FIDELITY",
    "H3_VAE_DECODER_MM_FIDELITY",
)
# (case, seed): a seed at a time
CLIPS = [(c, seed) for seed in (42, 43) for c in ("4", "1")]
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
    "attention: ",
)


def name_of(case, seed):
    return f"{LABEL}-c{case}-s{seed}"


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
def test_t1049(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k == policy.SAMPLER_ENV]:
        del os.environ[k]
    math_env = {k: os.environ.get(k) for k in EXACT}
    assert math_env == dict.fromkeys(EXACT), math_env  # served math: no math switch set
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}

    file = Path(os.environ["H3_TRANSFORMER_FILE"])
    assert file.stem == STEM, (file, STEM)
    digest = pm.safetensors_header_digest(file)
    if LABEL == "s025":
        assert digest == policy.EROS_MAX_V1_TURBO_MYSTIC_025, digest
    else:
        assert digest not in KNOWN, digest
    # the test files run as v1tm025 does: the stem names the Sol preset, nothing else
    pm.EROS_MAX_TURBO_STEMS = tuple(dict.fromkeys((*pm.EROS_MAX_TURBO_STEMS, *TEST_STEMS)))

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
    )
    assert pipeline.transformer_file is not None and pipeline.transformer_file.stem == STEM, pipeline.transformer_file
    assert pipeline._lowres_weights() == digest, pipeline._lowres_weights()
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    assert pipeline._sol_preset() == "10eros-max", pipeline._sol_preset()
    requested = pipeline._requested_sol_schedule()
    assert requested is not None, "the tree default for this pipeline is dense: the dense job runs on Sol's traces"
    lowres_default = pipeline.lowres_default_requests()
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    _append(
        "setup.jsonl",
        {
            "kind": "load",
            "load_s": round(time.perf_counter() - t0, 3),
            "weights": digest,
            "strength": STRENGTH,
            "transformer_file": str(pipeline.transformer_file),
            "transformer_bytes": file.stat().st_size,
            "turbo_stems": list(pm.EROS_MAX_TURBO_STEMS),
            "trace_denoise": pipeline.trace_denoise,
            "trace_audio_preset": trace_audio,
            "ladder": list(pipeline.bucket_ladder),
            "switches": switches,
            "math": "served",
            "requested_sol": str(requested),
            "sol_preset": pipeline._sol_preset(),
            "sol_default_judged": pipeline._sol_default_judged(),
            "lowres_default_requests": [str(r) for r in lowres_default],
            "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
        },
    )
    logger.info(f"t1049 loaded in {time.perf_counter() - t0:.1f} s")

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

    def fits(name, first):
        per = _forward_s() or FORWARD_S
        need = 12.0 + FORWARDS * per * 1.04 + (60.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1049 {stopped[0]}")
            return False
        return True

    def render(name, case, seed, keep=True):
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
        os.environ[policy.SAMPLER_ENV] = SAMPLER
        os.environ[policy.SOL_DENSE_JOB_ENV] = "1"
        req.clear()
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(
                CASES[case]["video_prompt"], seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, **REQUEST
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
            "file": STEM,
            "strength": STRENGTH,
            "weights": digest,
            "math": "served",
            "sampler": SAMPLER,
            "attention": ATTENTION,
            "case": case,
            "seed": seed,
            "forwards": FORWARDS,
            "sampler_ran": "lcm" if lcm_ran else "euler",
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "audio_shift": pipeline.audio_shift,
            "video_shift": pipeline.video_shift,
            **req,
            "num_inference_steps": FORWARDS + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host,
            "log": lines[:40],
        }
        if not keep:
            rec["warm_up"] = True
        if error is None and rec["sampler_ran"] != SAMPLER:
            error = AssertionError(f"{name}: asked for {SAMPLER}, the pipeline ran {rec['sampler_ran']}")
        if error is None and len(steps) != FORWARDS:
            error = AssertionError(f"{name}: {len(steps)} forwards ran, not {FORWARDS}")
        if error is None and req.get("dense_steps", [])[-FORWARDS:] != [True] * FORWARDS:
            error = AssertionError(f"{name}: attention {ATTENTION}, dense flags {req.get('dense_steps')}")
        if error is None and any("low-res" in line for line in lines):
            error = AssertionError(f"{name}: a low-res line in the log: {[x for x in lines if 'low-res' in x][:2]}")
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
            os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
            rec.update(
                sampling_rate=int(out.sampling_rate), fps=float(out.fps), export_s=round(time.perf_counter() - t, 3)
            )
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1049 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    todo = [c for c in CLIPS if not (ROOT / f"{name_of(*c)}.mp4").exists()]
    try:
        if todo and fits("the warm-up clip", True):
            error = render(f"warm_j{JOB or int(time.time())}", "4", 1, keep=False)
            if error is not None:
                raise error
            for case, seed in todo:
                name = name_of(case, seed)
                if not fits(name, False):
                    break
                error = render(name, case, seed)
                if error is not None:
                    raise error
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1049 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all((ROOT / f"{name_of(*c)}.mp4").exists() for c in CLIPS):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
