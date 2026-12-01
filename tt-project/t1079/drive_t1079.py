# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1079 device job (from task 1062's drive_t1079.py): the render sweep of the model-call inputs never varied.
Exact math (the five exactness switches, set by run1079.sh before the load), text jobs, 10 s (243 frames) with sound,
1344x768, every step dense, no refine, MINIMAX_H3_LOWRES_STEPS=0, the hedgehog slow-camera prompt (case 4, wording s4)
at seeds 42 and 43. One process, one model load, warmup=False, yuv420, the bucketed path.

Label turbo-sw: 10Eros-Max v1.0 Turbo, 8 forwards. Arms (one difference each against the control `ctl`; the pipeline
file is not touched, the driver changes a call argument, an attribute of this pipeline object or wraps a function):
  txtchat     the prompt inside the Qwen chat turn (278 tokens for 270)
  txtpad      the prompt followed by pad tokens up to 512 tokens: no mask, so the pad rows are encoded, reach the
              DiT as text rows and move the media clock origin from 270 to 512
  shift6      video shift 6 (pipeline.video_shift for the request; audio stays 3)
  shift24     video shift 24
  fs2         the video rows' rotary time spacing x 2 (packing._temporal_position_grid wrapped; the first frame stays
              at the origin; the audio clock is unchanged)
  fs05        that spacing x 0.5
  nzphilox    start noise from a CUDA-style Philox draw (arms1079.Philox), video then audio
  nzaudio1st  start noise from the CPU generator, audio drawn before video
Label base-sw: the base MiniMax-H3 transformer (no H3_TRANSFORMER_FILE), the pipeline's default 50 sigma points = 49
forwards, MINIMAX_H3_STEP_CACHE=0 (every forward computed), arm `base`, no warm-up clip.

Every kept clip leaves its decoded yuv420p frames raw in frames/<clip>.yuv (before any encode) and the pipeline's own
export as <clip>.mp4 (the sound; the mp4 marks the clip as kept, so a rerun resumes). The start noise is recorded by
sha256, mean and std in results.jsonl. One untimed warm-up clip before the first clip in a turbo process (seed 1,
case 4, not kept). Copied into the job's tree copy for one broker job, removed after; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path

import arms1079 as arms
import numpy as np
import pytest
import torch
from loguru import logger

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import packing
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1079_ROOT"])
DEADLINE = float(os.environ["T1079_DEADLINE"])
LABEL = os.environ["T1079_LABEL"]
CASES = json.loads(Path(os.environ["T1079_CASES"]).read_text())
JOB = os.environ.get("T1079_JOB", "")
LADDER = (21760, 33536, 48896, 76800, 120320)
FILE, PART = LABEL.split("-")
assert PART == "sw", PART
WEIGHTS = {"turbo": policy.EROS_MAX_V1_TURBO, "base": None}[FILE]
BASE = FILE == "base"
MATH = "exact"
EXACT = {
    "MINIMAX_H3_AGMM_MODE": "accurate",
    "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
    "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4",
    "H3_VAE_DECODER_MM_FIDELITY": "HiFi4",
}
SIZES = {"896x512": (896, 512), "1024x576": (1024, 576), "1056x608": (1056, 608), "1344x768": (1344, 768)}
# a dense forward before this label's jobs have measured one at the size (896x512: 0.58 s in t1033)
FORWARD_S = {"896x512": 0.7, "1024x576": 1.1, "1056x608": 1.15, "1344x768": 1.95 if MATH == "served" else 3.6}
TAIL_S = {"896x512": 7.0, "1024x576": 8.0, "1056x608": 8.0, "1344x768": 12.0}  # text encode, decode, frames, export
DEFAULT = {"sampler": "euler", "text": "raw", "shift": 12.0, "frame_spacing": 1.0, "noise": "cpu"}
TURBO_ARMS = {
    "ctl": {},
    "txtchat": {"text": "chat"},
    "shift6": {"shift": 6.0},
    "fs2": {"frame_spacing": 2.0},
    "nzphilox": {"noise": "philox"},
    "txtpad": {"text": "pad512"},
    "shift24": {"shift": 24.0},
    "fs05": {"frame_spacing": 0.5},
    "nzaudio1st": {"noise": "audio_first"},
}
ARMS = {name: {**DEFAULT, **d} for name, d in ({"base": {}} if BASE else TURBO_ARMS).items()}
FORWARDS = 49 if BASE else 8
CLIPS = [("1344x768", FORWARDS, "4", seed, arm) for arm in ARMS for seed in (42, 43)]
MEDIA_ROWS = 72576 + 810  # video and audio rows of a 10 s 1344x768 text job (job 743: 73656 packed with 270 text rows)
FRAME_SPAN = 5.0 / 3.0 * 239  # rotary time from the first to the last of 72 latent frames, as served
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
    "trace",
    "presentation tokens",
    "AdaLN",
    "step cache",
)


def name_of(size, forwards, case, seed, arm="ctl"):
    return f"{FILE}-exact-{forwards}f-{size}-dense-{arm}-c{case}-s{seed}"


def _term(*_):
    raise KeyboardInterrupt("SIGTERM")  # a preempt ends like Ctrl-C: fixtures close the mesh


def _append(name, rec):
    rec.update(job=JOB, label=LABEL)
    with (ROOT / name).open("a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _forward_s(size):
    """Longest steady forward of a kept clip at this size seen so far in this label's jobs, at most twice the first
    guess: one stalled step must not end every later job early."""
    best = 0.0
    p = ROOT / "progress.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("size") == size and rec.get("step", 0) > 1 and not str(rec.get("name", "")).startswith("warm_"):
                best = max(best, float(rec.get("step_s", 0.0)))
    return min(best, 2 * FORWARD_S[size])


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


def _settled(clip):
    name = name_of(*clip)
    return (
        (ROOT / f"{name}.mp4").exists()
        or (ROOT / f"failed-{name}.txt").exists()
        or (ROOT / f"size_stopped-{clip[0]}.txt").exists()
    )


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1079(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "frames").mkdir(exist_ok=True)
    for k in [k for k in os.environ if k.startswith(("H3_SOL_", "MINIMAX_H3_LOWRES_")) or k == policy.SAMPLER_ENV]:
        del os.environ[k]
    os.environ[pm.LOWRES_STEPS_ENV] = "0"
    math_env = {k: os.environ.get(k) for k in EXACT}
    assert math_env == (EXACT if MATH == "exact" else dict.fromkeys(EXACT)), math_env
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
    # The tree snaps an explicit height and width to the 768-short-edge canvas of their aspect ratio
    # (_resolve_explicit_canvas): job 703 rendered 1344x768 under every size name. The low-resolution row needs the
    # canvas as asked, so the snap is switched off on this pipeline object only (the pipeline file is not touched),
    # and every clip's video rows and frame size are checked against the size it is named by.
    pipeline._resolve_explicit_canvas = lambda height, width: (int(height), int(width))
    assert (pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), (pipeline.video_shift, pipeline.audio_shift)
    requested = pipeline._requested_sol_schedule()
    # Turbo: the tree default is Sol attention, each request is made dense by H3_SOL_DENSE_JOB=1 and proved by the
    # dense flags. Base: no Sol preset, so no schedule is requested and every step is dense by construction.
    assert (requested is None) == BASE, requested
    prompt_tokens = {
        form: len(pipeline.tokenizer(arms.prompt_of(form, CASES["4"]["video_prompt"]), add_special_tokens=False)["input_ids"])
        for form in arms.TOKENS
    }
    assert prompt_tokens == arms.TOKENS, prompt_tokens
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    try:
        step_cache_serves = bool(pipeline._step_cache_serves())
    except Exception as e:  # recorded, never a reason to lose the job
        step_cache_serves = f"{type(e).__name__}: {e}"[:200]
    _append(
        "setup.jsonl",
        {
            "kind": "load",
            "arms": ARMS,
            "prompt_tokens": prompt_tokens,
            "prompt_sha256": hashlib.sha256(CASES["4"]["video_prompt"].encode()).hexdigest()[:16],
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
            "lowres_default_requests": [str(r) for r in pipeline.lowres_default_requests()],
            "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
            "step_cache_serves": step_cache_serves,
            "video_shift": pipeline.video_shift,
            "audio_shift": pipeline.audio_shift,
            "clips": [name_of(*c) for c in CLIPS],
        },
    )
    logger.info(f"t1079 loaded in {time.perf_counter() - t0:.1f} s")

    # path proof for every request (driver side: the pipeline file is not touched)
    req, cur = {}, {}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step

    def _sha(rows):
        return hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        req["scheduler_shift"] = [float(pipeline.video_shift), float(pipeline.audio_shift)]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["noise_default_sha256"] = {"video": _sha(out[1]), "audio": _sha(out[2])}
        mode = cur["noise"]
        if mode != "cpu":
            assert not kw["condition_latent_shapes"], kw["condition_latent_shapes"]
            vshape = (1, kw["latent_channels"], kw["num_latent_frames"], kw["latent_height"], kw["latent_width"])
            ashape = tuple(out[2].shape)
            if mode == "philox":
                gen = arms.Philox(cur["seed"])
                video = torch.from_numpy(gen.randn(vshape))
                audio = torch.from_numpy(gen.randn(ashape))
            else:
                assert mode == "audio_first", mode
                gen = torch.Generator().manual_seed(cur["seed"])
                audio = torch.randn(ashape, generator=gen, dtype=torch.float32)
                video = torch.randn(vshape, generator=gen, dtype=torch.float32)
            rows = pm.patchify_video_latents(video, kw["patch_size"])
            assert rows.shape == out[1].shape and rows.dtype == out[1].dtype, (rows.shape, rows.dtype, out[1].shape)
            assert audio.shape == out[2].shape and audio.dtype == out[2].dtype, (audio.shape, audio.dtype)
            out = (out[0], rows, audio)
        req["noise"] = mode
        req["noise_sha256"] = {"video": _sha(out[1]), "audio": _sha(out[2])}
        req["noise_stats"] = [round(float(x), 5) for x in (out[1].mean(), out[1].std(), out[2].mean(), out[2].std())]
        req["noise_shape"] = list(out[1].shape)
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("dense_step_args", []).append([step, bool(first_stage), bool(kw.get("after_lowres"))])
        return out

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    rope0, grid0 = pm.build_rope_tables, packing._temporal_position_grid

    def grid(num_latent_frames, origin):
        out = grid0(num_latent_frames, origin)
        k = float(cur.get("frame_spacing", 1.0))
        req.setdefault("grid_calls", []).append([int(num_latent_frames), float(origin), k])
        return out if k == 1.0 else origin + (out - origin) * k

    def rope(position_ids, *, rope_freq_dim, rope_theta):
        try:  # recorded for the frame-spacing arms, never a reason to lose the clip
            ids = torch.as_tensor(position_ids)
            req["rope_time_max"] = round(float(ids[..., 0].max()), 3)
            req["rope_rows"] = int(ids.shape[-2])
        except Exception as e:
            req["rope_time_max"] = f"{type(e).__name__}: {e}"[:120]
        return rope0(position_ids, rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)

    packing._temporal_position_grid, pm.build_rope_tables = grid, rope

    def fits(name, size, forwards, first):
        per = _forward_s(size) or FORWARD_S[size]
        clip = TAIL_S[size] + forwards * per * 1.04
        # a size's first clip: its warm-up clip and the trace capture (base: no warm-up clip, the capture only)
        need = clip + ((60.0 if BASE else clip + 60.0) if first else 0.0)
        if time.time() + need > DEADLINE:
            if not stopped:
                stopped.append(
                    f"out of time before {name}: {DEADLINE - time.time():.0f} s left, needs about {need:.0f} s"
                )
                logger.warning(f"t1079 {stopped[0]}")
            return False
        return True

    def render(name, size, forwards, case, seed, arm="ctl", keep=True):
        marks, steps, lines = {}, [], []
        width, height = SIZES[size]

        def on_event(event):
            now = time.perf_counter()
            kind = type(event).__name__
            if kind == "DenoiseStep":
                last = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append(
                    "progress.jsonl", {"name": name, "size": size, "step": len(steps), "step_s": round(now - last, 3)}
                )
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO",
        )
        os.environ[policy.SAMPLER_ENV] = ARMS[arm]["sampler"]
        cur.clear()
        cur.update(ARMS[arm], seed=seed)
        prompt = arms.prompt_of(ARMS[arm]["text"], CASES[case]["video_prompt"])
        pipeline.video_shift = float(ARMS[arm]["shift"])
        # the packed layout and the RoPE tables are rebuilt for every request: the arm picks the frame spacing
        for state in (*pipeline._buckets.values(), pipeline._request_state):
            state.shape_key = None
        os.environ[policy.SOL_DENSE_JOB_ENV] = "1"
        req.clear()
        host = _host()
        error = out = None
        t = time.perf_counter()
        try:
            out = pipeline(
                prompt,
                seed=seed,
                on_event=on_event,
                num_inference_steps=forwards + 1,
                num_frames=243,
                height=height,
                width=width,
            )
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            pipeline.video_shift = 12.0
            os.environ.pop(policy.SAMPLER_ENV, None)
            os.environ.pop(policy.SOL_DENSE_JOB_ENV, None)
            logger.remove(sink)
        start = marks.get("denoising", [t])[0]
        rec = {
            "name": name,
            "file": FILE,
            "math": MATH,
            "sampler": ARMS[arm]["sampler"],
            "arm": arm,
            "arm_def": ARMS[arm],
            "attention": "dense",
            "size": size,
            "case": case,
            "seed": seed,
            "forwards": forwards,
            "math_env": math_env,
            "lowres_steps_env": os.environ.get(pm.LOWRES_STEPS_ENV),
            "sampler_ran": "lcm" if any("sampler: lcm" in line for line in lines) else "euler",
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "text_tokens_want": arms.TOKENS[ARMS[arm]["text"]],
            "step_cache_env": os.environ.get("MINIMAX_H3_STEP_CACHE"),
            **req,
            "num_inference_steps": forwards + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(b - a, 3) for a, b in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "host": host,
            "log": lines[:60],
        }
        if not keep:
            rec["warm_up"] = True
        if error is None and rec["sampler_ran"] != ARMS[arm]["sampler"]:
            error = AssertionError(f"{name}: asked for {ARMS[arm]['sampler']}, the pipeline ran {rec['sampler_ran']}")
        packed = [int(m.group(1)) for m in (re.search(r"packed sequence (\d+)", line) for line in lines) if m]
        rec["packed_rows"] = packed
        want_rows = arms.TOKENS[ARMS[arm]["text"]] + MEDIA_ROWS
        if error is None and packed[-1:] != [want_rows]:
            error = AssertionError(f"{name}: packed sequence {packed}, the arm's text form gives {want_rows}")

        def off(got, shift):  # float32 against float64: a tolerance, not equality (50 points on the base model)
            want = arms.shifted(shift, forwards + 1)
            return len(got) != len(want) or max(abs(g - w) for g, w in zip(got, want)) > 2e-5

        if error is None and off(req.get("video_sigmas", []), ARMS[arm]["shift"]):
            error = AssertionError(f"{name}: video sigmas {req.get('video_sigmas')} are not shift {ARMS[arm]['shift']}")
        if error is None and off(req.get("audio_sigmas", []), 3.0):
            error = AssertionError(f"{name}: audio sigmas {req.get('audio_sigmas')} are not shift 3")
        calls = req.get("grid_calls", [])
        if error is None and not (calls and all(c[2] == ARMS[arm]["frame_spacing"] for c in calls)):
            error = AssertionError(f"{name}: frame grid calls {calls}")
        rec["rope_time_max_want"] = round(arms.TOKENS[ARMS[arm]["text"]] + FRAME_SPAN * ARMS[arm]["frame_spacing"], 3)
        same = req.get("noise_sha256") == req.get("noise_default_sha256")
        if error is None and same != (ARMS[arm]["noise"] == "cpu"):
            error = AssertionError(f"{name}: noise {req.get('noise_sha256')} against the default draw, arm {arm}")
        if error is None and len(steps) != forwards:
            error = AssertionError(f"{name}: {len(steps)} forwards ran, not {forwards}")
        if error is None and not BASE and req.get("dense_steps", [])[-forwards:] != [True] * forwards:
            error = AssertionError(f"{name}: dense flags {req.get('dense_steps')}")
        rows = 72576 * width * height // (1344 * 768)  # 18 latent frames of (height / 16) x (width / 16)
        if error is None and req.get("noise_shape", [None])[0] != rows:
            error = AssertionError(f"{name}: the pipeline drew {req.get('noise_shape')} video rows, {size} has {rows}")
        if error is None and keep:
            video = out.video
            video = video.result() if hasattr(video, "result") else video
            if tuple(video.shape[1:]) != (height * 3 // 2, width):
                error = AssertionError(f"{name}: frames {tuple(video.shape)}, not {size}")
        # base: no Sol schedule means every step is dense; `_is_sol_dense_step` then answers False for each step
        # (job 835 lost both clips to a check that read those answers as sparse steps)
        if error is None and BASE and getattr(pipeline, "_sol_schedule", None) is not None:
            error = AssertionError(f"{name}: base ran with {getattr(pipeline, '_sol_schedule', None)} {req.get('dense_steps')}")
        if error is None and any("low-res first stage" in line for line in lines):
            error = AssertionError(f"{name}: a low-res stage ran: {[x for x in lines if 'low-res' in x][:2]}")
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
        elif keep:
            t = time.perf_counter()
            video = np.ascontiguousarray(video)  # the decoded frames, raw, before any encode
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
        logger.info(f"t1079 {json.dumps({k: v for k, v in rec.items() if k != 'log'})}")
        return error

    warm, misses = set(), {}
    try:
        for clip in CLIPS:
            if _settled(clip):
                continue
            size, forwards, case, seed, arm = clip
            name = name_of(*clip)
            if not fits(name, size, forwards, size not in warm):
                break
            if size not in warm and BASE:
                warm.add(size)  # no warm-up clip at 49 forwards: the first kept clip captures the trace
            if size not in warm:
                error = render(f"warm_{size}_j{JOB or int(time.time())}", size, forwards, "4", 1, keep=False)
                if error is not None:
                    (ROOT / f"size_stopped-{size}.txt").write_text(f"warm-up: {type(error).__name__}: {error}"[:800] + "\n")
                    logger.warning(f"t1079 size {size} ends at its warm-up clip: {error}")
                    continue
                warm.add(size)
            error = render(name, *clip)
            if error is None:
                misses[size] = 0
                continue
            (ROOT / f"failed-{name}.txt").write_text(f"{type(error).__name__}: {error}"[:800] + "\n")
            logger.warning(f"t1079 {name} failed: {error}")
            misses[size] = misses.get(size, 0) + 1
            if misses[size] >= 2:
                (ROOT / f"size_stopped-{size}.txt").write_text(f"two failures in a row, last {name}\n")
    except KeyboardInterrupt:
        stopped.append("preempted or stopped (SIGTERM)")
        logger.warning("t1079 stopped by SIGTERM: a rerun resumes")
    if stopped:
        (ROOT / "stopped").write_text(stopped[0] + "\n")
    elif all(_settled(c) for c in CLIPS):
        (ROOT / "done").write_text(time.strftime("%F %T %Z") + "\n")
