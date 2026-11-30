# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1059 device job (from t1048's drive_t1048.py): bug hunt row 1. HyperFlow (8 forwards) and LightX2V v1.3 (4 forwards)
from the tree's own Turbo pipeline, no ltx-server: text jobs with sound, 10 s (243 frames) at 1344x768, the hedgehog
slow-camera prompt (cases.json, case 4, wording s4), seeds 42 and 43.

One process, one model load, warmup=False, yuv420, the bucketed path on serving's five-rung ladder (not traced: the
4x8 preset traces no denoise and no H3 code reads LTX_TRACED). Labels
(T1059_LABEL = <model>-<part>; run1059.sh sets the math switches before the load):
  hf-default, lx-default   no attention, math, low-res, cache or sampler switch set: the tree's own defaults (arm
                           `default`, both seeds). Then, when time is left (an error there does not fail the job),
                           bisect arms at the same served math: `dense` (H3_SOL_DENSE_JOB=1, MINIMAX_H3_LOWRES_STEPS=0)
                           and, for hf, `sol` (MINIMAX_H3_LOWRES_STEPS=0 alone: Sol attention without the low-res stage).
  hf-exact, lx-exact       exact math (run1059.sh: MINIMAX_H3_AGMM_MODE=accurate, QKV, FF-up and SDPA matmuls hifi4,
                           VAE decoder matmuls HiFi4, MINIMAX_H3_STEP_CACHE=0), arm `dense` (H3_SOL_DENSE_JOB=1,
                           MINIMAX_H3_LOWRES_STEPS=0), both seeds. No refine.
The attention and low-res switches are set per request (the pipeline reads them per job); the driver records the
per-step dense flags, the low-res and attention log lines, the sigmas and the sampler the pipeline ran.

Per kept clip: the start noise (video and audio rows, float32 .npy, sha256 of the bytes) once per seed in noise/;
the decoded yuv420p frames raw in frames/<clip>.yuv; three exports of those same frames by the tree's own exporter:
lossless/<clip>.mp4 (LTX_EXPORT_LOSSLESS=1: x264 qp 0), crf17/<clip>.mp4 (veryfast crf 17, no sharpen) and
<clip>.mp4 (the default: ultrafast crf 20, the /v1 export; it marks the clip as kept, so a rerun resumes).
Order: one untimed warm-up clip (seed 1, the label's first arm, not kept), then the clips.
Copied into the job's tree copy for one broker job, removed after; never on a code branch.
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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1059_ROOT"])
DEADLINE = float(os.environ["T1059_DEADLINE"])
LABEL = os.environ["T1059_LABEL"]
CASES = json.loads(Path(os.environ["T1059_CASES"]).read_text())
JOB = os.environ.get("T1059_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
LADDER = (21760, 33536, 48896, 76800, 120320)
MODEL, PART = LABEL.split("-")
A = "/home/smarton/models/lightx2v-h3-turbo/"
# steps: what the driver passes as num_inference_steps (None: the adapter's own grid, the card's way for HyperFlow)
MODELS = {
    "hf": dict(lora=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0, forwards=8, steps=None),
    "lx": dict(lora=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=None, forwards=4, steps=5),
}
M = MODELS[MODEL]
FORWARDS = M["forwards"]
assert PART in ("default", "exact"), PART
MATH = "served" if PART == "default" else "exact"
EXACT = {
    "MINIMAX_H3_AGMM_MODE": "accurate",
    "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4",
    "H3_VAE_DECODER_MM_FIDELITY": "HiFi4",
    "MINIMAX_H3_STEP_CACHE": "0",
}
# per-request switches of an arm
ARM_ENV = {
    "default": {},
    "dense": {policy.SOL_DENSE_JOB_ENV: "1", pm.LOWRES_STEPS_ENV: "0"},
    "sol": {pm.LOWRES_STEPS_ENV: "0"},
}
SEEDS = (42, 43)
if PART == "default":
    MUST = [("default", s) for s in SEEDS]
    extra_arms = ("dense", "sol") if MODEL == "hf" else ("dense",)
    EXTRA = [(a, s) for s in SEEDS for a in extra_arms]
else:
    MUST = [("dense", s) for s in SEEDS]
    EXTRA = []
FORWARD_S = 1.95 if MATH == "served" else 3.6  # a dense forward before this label's job has measured one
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
    "step cache",
    "refine",
)


def name_of(arm, seed):
    return f"{MODEL}-{MATH}-{arm}-c4-s{seed}"


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines()[:5]:
        k, v = line.split(":")
        mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), "mem_free_gb": mem.get("MemFree"), "mem_avail_gb": mem.get("MemAvailable")}


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_"))}


def _save_noise(seed, out, kw):
    """The request's start noise, once per seed: what `draw_request_latents` returned for torch.Generator().manual_seed(seed)."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {"model": MODEL, "seed": seed, "generator": "torch.Generator().manual_seed(seed)", "request": REQUEST}
    meta["draw_kwargs"] = {k: (list(v) if isinstance(v, (tuple, list)) else v) for k, v in kw.items() if isinstance(v, (int, float, str, tuple, list))}
    sums = {}
    for part, rows in (("video", out[1]), ("audio", out[2])):
        a = np.ascontiguousarray(rows.float().numpy())
        sums[part] = hashlib.sha256(a.tobytes()).hexdigest()
        meta[part] = {"file": f"{MODEL}-s{seed}-{part}.npy", "shape": list(a.shape), "dtype": str(a.dtype), "sha256_of_bytes": sums[part]}
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
        meta[part]["sha256_of_file"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (folder / f"{MODEL}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _export(video, fps, waveform, sampling_rate, path, env):
    """One export of the frames by the tree's own exporter under `env`; seconds."""
    t = time.perf_counter()
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.mp4")
    old = {k: os.environ.get(k) for k in ("LTX_EXPORT_LOSSLESS", "LTX_EXPORT_PRESET", "LTX_EXPORT_CRF")}
    for k in old:
        os.environ.pop(k, None)
    os.environ.update(env)
    try:
        export_video_audio_yuv(video, str(tmp), fps=fps, audio=Audio(waveform=waveform, sampling_rate=sampling_rate))
    finally:
        for k, v in old.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v
    os.replace(tmp, path)
    side = Path(str(tmp) + ".audio.npy")  # the lossless export's raw waveform
    if side.exists():
        os.replace(side, Path(str(path) + ".audio.npy"))
    return round(time.perf_counter() - t, 3)


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1059(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k in (policy.SAMPLER_ENV, policy.REFINE_STEPS_ENV)]:
        del os.environ[k]
    math_env = {k: os.environ.get(k) for k in EXACT}
    assert math_env == (EXACT if MATH == "exact" else dict.fromkeys(EXACT)), math_env
    stopped = []

    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
        bucket_ladder=LADDER,
        lora_path=M["lora"],
        lora_strength=1.0,
        video_shift=M["video_shift"],
        audio_shift=M["audio_shift"],
    )
    requested = pipeline._requested_sol_schedule()
    weights = pipeline._lowres_weights()
    # the audio decode untraced for every clip, the flags of the standard job's own first clip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "lora": M["lora"],
        "lora_strength": pipeline.lora_strength,
        "hyperflow_adapter": pipeline.hyperflow is not None,
        "own_grid_points": getattr(pipeline.hyperflow, "num_grid_points", None),
        "weights_digest": weights,
        "transformer_file": str(pipeline.transformer_file),
        "trace_denoise": pipeline.trace_denoise,
        "trace_audio_preset": trace_audio,
        "ladder": list(pipeline.bucket_ladder),
        "switches": _switches(),
        "math": MATH,
        "requested_sol": str(requested),
        "sol_preset": pipeline._sol_preset(),
        "lowres_default_requests": [str(r) for r in pipeline.lowres_default_requests()],
        "lowres_defaults_of_weights": {str(k[1:]): list(v) for k, v in pm.LOWRES_DEFAULTS.items() if k[0] == weights},
        "step_cache_defaults_of_weights": str(policy.MINIMAX_H3_STEP_CACHE_DEFAULTS.get(weights)),
        "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
        "ring_matmul_lofi_text": {k: list(v) for k, v in policy.RING_MATMUL_LOFI_TEXT.items()},
        "video_shift": pipeline.video_shift,
        "audio_shift": pipeline.audio_shift,
        "sampler_table": {k: {str(j): list(a) for j, a in v.items()} for k, v in policy.SAMPLER_LCM_DEFAULT.items()},
    }
    _append("setup.jsonl", setup)
    logger.info(f"t1059 loaded in {time.perf_counter() - t0:.1f} s: {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    # path proof for every request (driver side: the pipeline file is not touched)
    req = {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["built_steps"] = num_inference_steps
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        if "noise_sha256" not in req:  # the request's own draw is the first one
            seed = req.get("seed")
            if req.get("keep") and seed is not None:
                try:
                    req["noise_sha256"] = _save_noise(seed, out, kw)
                except Exception as e:  # the hashes still go in the record
                    req["noise_save_error"] = f"{type(e).__name__}: {e}"[:300]
            if "noise_sha256" not in req:
                req["noise_sha256"] = {
                    "video": hashlib.sha256(np.ascontiguousarray(out[1].float().numpy()).tobytes()).hexdigest(),
                    "audio": hashlib.sha256(np.ascontiguousarray(out[2].float().numpy()).tobytes()).hexdigest(),
                }
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("dense_step_args", []).append([step, bool(first_stage), bool(kw.get("after_lowres"))])
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    cache0, lofi0 = pipeline._step_cache_default, pipeline._ring_matmul_lofi

    def cache_default(*a, **kw):
        out = cache0(*a, **kw)
        req["step_cache_default"] = out
        return out

    def ring_lofi(*a, **kw):
        out = lofi0(*a, **kw)
        req.setdefault("ring_matmul_lofi", []).append(bool(out))
        return out

    pipeline._step_cache_default, pipeline._ring_matmul_lofi = cache_default, ring_lofi

    def forward_s():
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

    def fits(name, first):
        per = max(forward_s(), FORWARD_S)
        need = 25.0 + FORWARDS * per * 1.04 + (70.0 if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s")
                logger.warning(f"t1059 {stopped[0]}")
            return False
        return True

    def render(name, arm, seed, keep=True):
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
        for k in (policy.SOL_DENSE_JOB_ENV, pm.LOWRES_STEPS_ENV):
            os.environ.pop(k, None)
        os.environ.update(ARM_ENV[arm])
        req.clear()
        req.update(seed=seed, keep=keep)
        host = _host()
        switches = _switches()
        error = out = None
        kwargs = {} if M["steps"] is None else {"num_inference_steps": M["steps"]}
        t = time.perf_counter()
        try:
            out = pipeline(CASES["4"]["video_prompt"], seed=seed, on_event=on_event, **kwargs, **REQUEST)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            for k in ARM_ENV[arm]:
                os.environ.pop(k, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name,
            "model": MODEL,
            "math": MATH,
            "arm": arm,
            "case": "4",
            "forwards": FORWARDS,
            "forwards_ran": len(steps),
            "steps_passed": M["steps"],
            "switches": switches,
            "sampler_ran": "lcm" if any("sampler: lcm" in line for line in lines) else "euler",
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "audio_shift": pipeline.audio_shift,
            "video_shift": pipeline.video_shift,
            **req,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host,
            "log": lines[:40],
        }
        if not keep:
            rec["warm_up"] = True
        if error is None and len(steps) != FORWARDS and arm != "default":  # the default arm may count a low-res stage its own way: recorded, judged after
            error = AssertionError(f"{name}: {len(steps)} forwards ran, not {FORWARDS}")
        if error is None and arm == "dense" and not all(req.get("dense_steps", [False])[-FORWARDS:]):
            error = AssertionError(f"{name}: a dense arm with dense flags {req.get('dense_steps')}")
        if error is None and arm != "default" and any("low-res first stage" in line for line in lines):
            error = AssertionError(f"{name}: a low-res stage ran in arm {arm}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            video = out.video
            t = time.perf_counter()
            video = video.result() if hasattr(video, "result") else video
            video = np.ascontiguousarray(video)
            (ROOT / "frames").mkdir(exist_ok=True)
            video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
            os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
            rec.update(
                frames_shape=list(video.shape),
                frames_dtype=str(video.dtype),
                frames_sha256=hashlib.sha256(video.tobytes()).hexdigest(),
                frames_s=round(time.perf_counter() - t, 3),
                sampling_rate=int(out.sampling_rate),
                fps=float(out.fps),
            )
            for kind, env in (("lossless", {"LTX_EXPORT_LOSSLESS": "1"}), ("crf17", {"LTX_EXPORT_PRESET": "veryfast", "LTX_EXPORT_CRF": "17"})):
                try:
                    rec[f"export_{kind}_s"] = _export(video, out.fps, out.audio[0], out.sampling_rate, ROOT / kind / f"{name}.mp4", env)
                except Exception as e:  # the raw frames are on disk: the encode can be made on the CPU
                    rec[f"export_{kind}_error"] = f"{type(e).__name__}: {e}"[:300]
            rec["export_s"] = _export(video, out.fps, out.audio[0], out.sampling_rate, ROOT / f"{name}.mp4", {})  # the mp4 marks the clip as kept
        del out
        _append("results.jsonl", rec)
        logger.info(f"t1059 {json.dumps({k: v for k, v in rec.items() if k not in ('log', 'switches')})}")
        return error

    must = [c for c in MUST if not (ROOT / f"{name_of(*c)}.mp4").exists()]
    extra = [c for c in EXTRA if not (ROOT / f"{name_of(*c)}.mp4").exists()]
    try:
        if (must or extra) and fits("the warm-up clip", True):
            error = render(f"warm_j{JOB or int(time.time())}", (must or extra)[0][0], 1, keep=False)
            if error is not None:
                raise error
            for arm, seed in must:
                name = name_of(arm, seed)
                if not fits(name, False):
                    break
                error = render(name, arm, seed)
                if error is not None:
                    raise error
            if all((ROOT / f"{name_of(*c)}.mp4").exists() for c in MUST):  # before the bisect arms: a kill in one of them keeps the label done
                (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
            for arm, seed in extra if not stopped else ():
                name = name_of(arm, seed)
                if not fits(name, False):
                    break
                error = render(name, arm, seed)
                if error is not None:  # a bisect arm must not cost the label its job
                    (ROOT / "extra_stopped").write_text(f"{name}: {type(error).__name__}: {error}"[:800] + "\n")
                    logger.warning(f"t1059 the bisect arms end at {name}: {error}")
                    break
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1059 stopped by SIGTERM: a rerun resumes")
    have = all((ROOT / f"{name_of(*c)}.mp4").exists() for c in MUST)
    if have:
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
