# READY1440
"""Task #1440: old Eros (h3-10eros, file q7a) as served today, task #790's fox text job, 1344x768, 4 forwards.

Label warm: one model load and one untimed clip of each shape, nothing kept: it only builds the program and
kernel caches. Label clips: one model load; per shape one untimed clip (seed 0, its crc only), then seeds 0-4
kept as lossless yuv420 frames, the waveform and a record. A clip whose record exists is skipped, so a second
job resumes where the first stopped.

Arm S is the request as served today: MINIMAX_H3_LOWRES_STEPS=0 and H3_SOL_ATTN=0 from the model's load env and
MINIMAX_H3_PROMPT_KEYFRAMES=1 per request (a text job). Arm L is the request as serving sent it from 11-29 to
12-03 (coordinator update of 12-07 08:07 PST): the same without the two load-env keys, which this tree reads per
request. Arm L is a look at the removed default, not a candidate.

The pipeline is built as serving builds it (ltx_server/worker.py at b35b2525b3a0): task t2va, yuv420 output, no
ladder argument, then the dense ladder. The audio decode stays untraced (sound only), as in #1424.
"""
import hashlib
import json
import os
import re
import signal
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
import torch  # noqa: F401
from loguru import logger

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1440_ROOT"])
DEADLINE = float(os.environ["T1440_DEADLINE"])
LABEL = os.environ.get("T1440_LABEL", "clips")
JOB = os.environ.get("T1440_JOB", "")
NOISE_CHECK = Path("/home/smarton/fasth3/data/t1440/noise/compare.json")
WIDTH, HEIGHT = 1344, 768
FORWARDS = 4  # serving's EROS_STEPS = 5 is the scheduler's count: 4 forwards
SEEDS = (0, 1, 2, 3, 4)
GROUPS = (("S", 243), ("S", 158), ("L", 158))
# task #790's prompt (tt-project/t790/test_t790_drive.py), unchanged
PROMPT = (
    "A red fox trots across a snowy meadow at sunrise toward the camera, breath steaming, pine forest behind, "
    "soft golden light, the camera tracks back slowly"
)
LOAD_ENV = {"MINIMAX_H3_LOWRES_STEPS": "0", "H3_SOL_ATTN": "0"}
REQUEST = {
    "S": {"set": {"MINIMAX_H3_PROMPT_KEYFRAMES": "1"}, "drop": ()},
    "L": {"set": {"MINIMAX_H3_PROMPT_KEYFRAMES": "1"}, "drop": ("MINIMAX_H3_LOWRES_STEPS", "H3_SOL_ATTN")},
}
KEEP = (
    "packed sequence",
    "adaLN tables",
    "program cache misses",
    "denoise breakdown",
    "VAE decode profile",
    "attention: ",
    "anchors=",
    "keyframe",
    "prompt encode",
    "ignored",
    "T1440",
    "low-res",
    "lowres",
    "LoFi",
    "fidelity",
    "step cache",
    "skipped",
    "sampler",
    "trace",
    "recaptur",
    "refine",
    "upscale",
    "text-only",
)


def dense_ladder(pipeline):  # ltx_server/worker.py h3_dense_ladder, with H3_BUCKET_STEP unset
    ladder, sp, step = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None), 2048
    if (not ladder or not isinstance(sp, int) or getattr(pipeline, "trace_denoise", False)
            or not getattr(pipeline, "bucket_denoise", False) or getattr(pipeline, "dynamic_length", False)
            or step % (sp * 32)):  # fmt: skip
        return False
    top = min(131072, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    if extra:
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    return True


def _applied(pipeline):
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    for name, read in (
        ("ff1_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: bool(b.use_fused_agmm)),
        ("ff1_fidelity", lambda: str(b.ff1_compute_kernel_config.math_fidelity)),
        ("qkv_fidelity", lambda: str(b.attn.qkv_compute_kernel_config.math_fidelity)),
        ("sdpa_fidelity", lambda: str(b.attn.sdpa_matmul_fidelity)),
        ("ff1_pins_text", lambda: repr(b._ff1_pins)[:400]),
        ("agmm_mode_env", lambda: os.environ.get("MINIMAX_H3_AGMM_MODE", "unset: the tree's default")),
        ("vae_decoder_fidelity_env", lambda: os.environ.get("H3_VAE_DECODER_MM_FIDELITY", "unset: the tree's default")),
    ):
        try:
            out[name] = read()
        except Exception as e:  # noqa: BLE001
            out[name] = "unread: " + repr(e)[:120]
    return out


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 2**20, 1)
    return {**mem, "load1": os.getloadavg()[0]}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _sha(t):
    if t is None:
        return None
    try:
        return hashlib.sha256(t.float().contiguous().numpy().tobytes()).hexdigest()[:16]
    except Exception as e:  # noqa: BLE001
        return "unread: " + repr(e)[:80]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {
        k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))
    }


def _try(read):
    try:
        return read()
    except Exception as e:  # noqa: BLE001
        return "unread: " + repr(e)[:120]


def _plan():
    """The clips of this label in run order. `keep` False: untimed, its frames are not written."""
    clips = []
    for arm, frames in GROUPS:
        kept = [
            {"name": f"{arm}-f{frames}-s{seed}", "arm": arm, "frames": frames, "seed": seed, "keep": True}
            for seed in SEEDS
        ]
        first = {"name": f"first-{arm}-f{frames}", "arm": arm, "frames": frames, "seed": 0, "keep": False}
        if LABEL == "warm":
            clips.append(first)
        elif any(not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists() for c in kept):
            clips += [first, *kept]
    return clips


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1440(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    assert LABEL in ("warm", "clips"), LABEL
    for k, v in LOAD_ENV.items():
        assert os.environ.get(k) == v, f"T1440 load env: {k} is {os.environ.get(k)!r}, serving loads old Eros with {v}"
    assert "MINIMAX_H3_PROMPT_KEYFRAMES" not in os.environ, "T1440 the request key is set at load"
    assert os.environ.get("LTX_TRACED") == "1" and os.environ.get("MINIMAX_H3_DYNAMIC_LENGTH") == "0"
    assert "MINIMAX_H3_LOWRES_UPSCALE" not in os.environ
    switches = {
        k: v
        for k, v in sorted(os.environ.items())
        if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1440_", "TT_DIT_"))
    }
    expected_noise = _try(lambda: json.loads(NOISE_CHECK.read_text())["new"]["noise"])

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(
                f"T1440 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1440 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        vae_output_type="yuv420",
        warmup=False,
    )
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    ladder0 = _try(lambda: tuple(pipeline.bucket_ladder))
    dense = dense_ladder(pipeline)
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    applied = _applied(pipeline)
    want = {f"{k}_fidelity": "LoFi" for k in ("ff1", "qkv", "sdpa")}
    wrong = {k: applied.get(k) for k, v in want.items() if v.lower() not in str(applied.get(k)).lower()}
    _append(
        "setup.jsonl",
        {
            "kind": "load",
            "load_s": load_s,
            "weights": weights,
            "task": "t2va",
            "ladder": _try(
                lambda: {
                    "rungs": len(pipeline.bucket_ladder),
                    "top": pipeline.bucket_ladder[-1],
                    "served_dense": dense,
                    "tree_rungs": len(ladder0),
                    "all": list(pipeline.bucket_ladder),
                }
            ),
            "commit": os.environ.get("T1440_COMMIT"),
            "transformer_file": str(getattr(pipeline, "transformer_file", None)),
            "transformer_cache": cached or None,
            "dit_weight_mode": _try(pipeline._dit_weight_mode),
            "trace_denoise": _try(lambda: pipeline.trace_denoise),
            "bucket_denoise": _try(lambda: pipeline.bucket_denoise),
            "trace_audio_of_tree": bool(trace_audio),
            "switches": switches,
            "requested_sol": _try(lambda: str(pipeline._requested_sol_schedule())),
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "sol_preset": _try(lambda: str(pipeline._sol_preset())),
            "sampler_lcm_default": _try(lambda: repr(dict(policy.SAMPLER_LCM_DEFAULT))[:400]),
            "lowres_defaults": _try(lambda: [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()]),
            "video_shift": _try(lambda: pipeline.video_shift),
            "audio_shift": _try(lambda: pipeline.audio_shift),
            "host": _host(),
            "applied": applied,
            "matmul_want": want,
            "matmul_wrong": wrong,
            "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
            "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
            "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
            "pdd": _try(
                lambda: {
                    "pdd_steps": int(pipeline._pdd["contract"]["pdd_steps"]),
                    "pdd_step_indices": [int(i) for i in pipeline._pdd["contract"].get("pdd_step_indices", [])],
                    "grid_max_t": pipeline._pdd["contract"].get("grid_max_t"),
                    "shifts": {k: float(v) for k, v in pipeline._pdd["shifts"].items()},
                }
            ),
        },
    )
    logger.info(f"T1440 loaded in {load_s} s: dense ladder {dense}, matmuls {applied}")
    if wrong:
        logger.warning(f"T1440 matmul fidelity is not LoFi everywhere as expected for old Eros as served: {wrong}")
    assert pipeline._pdd is not None, "T1440 the old-Eros file loaded without its PDD heads"
    assert weights == policy.EROS_MAX_BETA7_FIX1, f"T1440 weights id {weights}"

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append(
            {
                "video": _sha(out[1]),
                "audio": _sha(out[2]),
                "cond": _sha(out[0]),
                "video_shape": _try(lambda: list(out[1].shape)),
                "audio_shape": _try(lambda: list(out[2].shape)),
            }
        )
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, *args, **kw):
        held["rows"] = rows
        return decode0(vae_, rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture

    clips = _plan()
    stopped, errors, ran, skipped, first_crc = [], [], [], [], {}
    _append("setup.jsonl", {"kind": "plan", "clips": [c["name"] for c in clips]})

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
            return True
        return False

    def need_of(c):
        if LABEL == "warm":  # a shape whose programs are not in the kernel cache yet
            return 150.0 if not ran else 100.0
        if not c["keep"]:  # the shape's first clip of this process: programs from the cache, traces captured
            return 75.0 if not ran else 50.0
        return 30.0 if c["frames"] == 243 else 22.0

    def render(c):
        name, arm = c["name"], c["arm"]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO",
        )
        env = REQUEST[arm]
        os.environ.update(env["set"])
        for k in env["drop"]:
            os.environ.pop(k, None)
        sent = {k: os.environ.get(k) for k in ("MINIMAX_H3_PROMPT_KEYFRAMES", *LOAD_ENV)}
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(
                PROMPT,
                seed=c["seed"],
                on_event=on_event,
                num_inference_steps=FORWARDS + 1,
                num_frames=c["frames"],
                height=HEIGHT,
                width=WIDTH,
            )
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            if pipeline._pdd_active is not None:
                req["pdd_nodes_last_stage"] = _try(
                    lambda: {m: [int(x) for x in v] for m, v in pipeline._pdd_active[0].items()}
                )
            for k in env["set"]:
                os.environ.pop(k, None)
            os.environ.update(LOAD_ENV)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next(
            (
                m
                for m in (
                    re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                )
                if m
            ),
            None,
        )
        rungs = [m.group(0) for m in (re.search(r"packed sequence \d+ -> bucket \d+", x) for x in lines) if m]
        draws = req.get("noise_sha256", [])
        want_noise = expected_noise.get(f"f{c['frames']}s{c['seed']}") if isinstance(expected_noise, dict) else None
        rec = {
            "name": name,
            "seed": c["seed"],
            "forwards": FORWARDS,
            "arm": arm,
            "request_env": sent,
            "kept": c["keep"],
            "first_clip_of_process": not ran,
            "size": [WIDTH, HEIGHT],
            "frames": c["frames"],
            "prompt_encode": "reused" if any("prompt encode reused" in x for x in lines) else "paid",
            "prompt_sha256": hashlib.sha256(PROMPT.encode()).hexdigest()[:12],
            "weights": weights,
            "lowres_forwards": int(low.group(1)) if low else 0,
            "lowres_latent": low.group(3) if low else None,
            "lowres_log": [x for x in lines if "low-res" in x][:4],
            "rungs": rungs,
            "noise_as_checked": (
                None
                if not want_noise or not draws
                else [d["video"] == want_noise.get("video") and d["audio"] == want_noise.get("audio") for d in draws]
            ),
            "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)),
            "dense_flags": flags[-FORWARDS:],
            "first_stage_flags": first[-FORWARDS:],
            "program_cache_misses": _try(lambda: dict(getattr(pipeline, "last_program_cache_misses", {}) or {})),
            **req,
            "num_inference_steps": FORWARDS + 1,
            "render_s": round(end - t, 3),
            "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)),
            "host": host,
            "log": lines[:80],
        }
        warnings = []
        if len(steps) != FORWARDS:
            warnings.append(f"{len(steps)} denoise steps reported, {FORWARDS} forwards asked")
        if arm == "S" and rec["lowres_forwards"]:
            warnings.append("a low-res first stage ran in an as-served clip")
        if arm == "L" and not rec["lowres_forwards"]:
            warnings.append("no low-res first stage ran in the clip sent without MINIMAX_H3_LOWRES_STEPS=0")
        if any("text-only prompt" in x for x in lines):
            warnings.append("a text-only prompt line in a text job")
        if c["keep"] and req.get("trace_captures"):
            warnings.append("a trace was captured during a kept clip")
        if rec["noise_as_checked"] is not None and not all(rec["noise_as_checked"][:1]):
            warnings.append("the first noise draw differs from the noise check's")
        rec["warnings"] = warnings
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            rec["latent_sha256"] = _sha(rows)
            rec["latent_shape"] = _try(lambda: list(rows.shape))
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        group = f"{arm}-f{c['frames']}"
        if not c["keep"]:
            first_crc[group] = rec["crc32"]
            _append("renders.jsonl", rec)
            logger.info(f"T1440 untimed {name}: {rec['render_s']} s, steps {rec['step_s']}, rungs {rungs}")
            return
        if c["seed"] == 0 and group in first_crc:
            rec["same_frames_as_untimed_first_clip"] = first_crc[group] == rec["crc32"]
        frames.tofile(ROOT / f"{name}.yuv")
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(
            f"T1440 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, rungs {rungs}, "
            f"captures {req.get('trace_captures')}, warnings {warnings}"
        )

    try:
        for c in clips:
            name = c["name"]
            if c["keep"] and ((ROOT / f"{name}.json").exists() or (ROOT / f"{name}.error").exists()):
                continue
            if out_of_time(name, need_of(c)):
                if LABEL == "warm":  # a warm job never asks for a second job: the clips job pays what is left
                    skipped.append(name)
                    continue
                break
            try:
                render(c)
                ran.append(name)
            except Exception as e:  # noqa: BLE001
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1440 clip {name} failed: {type(e).__name__}: {e}")
                if c["keep"]:
                    (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                if len(errors) >= 3:
                    break
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0

    wanted = [c["name"] for c in clips if c["keep"]]
    missing = [n for n in wanted if not (ROOT / f"{n}.json").exists() and not (ROOT / f"{n}.error").exists()]
    if LABEL == "warm" and any(s.startswith("signal") for s in stopped):
        missing = ["warm: stopped by a signal"]
    _append(
        "setup.jsonl",
        {"kind": "end", "ran": ran, "errors": errors, "skipped": skipped, "stopped": stopped, "missing": missing},
    )
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1440 end: ran {ran}, errors {errors}, skipped {skipped}, stopped {stopped}, missing {missing}")
    assert not (LABEL == "warm" and errors and not ran), f"T1440 warm: every clip failed: {errors}"
