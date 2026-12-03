"""drive_ref1205.py: task #1205's one reference-mode clip in one blx04 job, lossless frames out (runref1205.sh starts it).

The clip <label>-r-s44 (label lxhr): serving's model h3-fast-r2v = base MiniMax H3 (task ref2va, transformer_ref) with
the LightX2V ref2v 4-step adapter, case ex4, seed 44, 6 s (158 frames), 1344x768, sound. The two ex4 pictures (the
cover-cropped 1344x768 files the first+last-frame jobs send) go in as anchored picture references (first -> anchor
"first", last -> anchor "last"), never as image= / last_image=. 4 forwards = num_inference_steps 5, shifts 12.0 / 3.0,
strength 1.0: serving's h3-fast-r2v (ltx_server/h3.py:53-68, 520-522 at 53b0d6c93). Serving has H3_ANCHORED_REFS = False
(ltx_server/config.py:443), so it does not send this job today; a reference job gets no first-frame pin or fade there
(h3.py:1466, 1532-1533), so none is applied here.
Kept: <name>.yuv (yuv420p frames as the pipeline returns them), <name>.aud.npy, <name>.rows.npy (the final latent rows
the decode got, condition rows first) and <name>.json (written last, temp file + rename). A job that finds the json and
a whole yuv renders nothing. The transformer's converted weights are read from the cache, never written.
The helpers are copied from drive_t1205.py (importing it would run its environment reads and its plan).
"""
# READY1205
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
from loguru import logger
from PIL import Image

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
LABEL = os.environ.get("T1205_LABEL", "")
JOB = os.environ.get("T1205_JOB", "")
COMMIT = os.environ.get("T1205_COMMIT", "")  # the tree copy's commit, as runref1205.sh checked it
ADAPTER = os.environ.get("T1205_ADAPTER", "")
PICTURES = {"first": os.environ.get("T1205_FRAME", ""), "last": os.environ.get("T1205_END", "")}  # anchor -> file
SET = [x for x in os.environ.get("T1205_SET", "").split(",") if x]  # the switches the runner sets, by name
NAME = f"{LABEL}-r-s44"
CASE, SEED, SECONDS, FRAMES, FORWARDS = "ex4", 44, 6, 158, 4
WIDTH, HEIGHT = 1344, 768
VIDEO_SHIFT, AUDIO_SHIFT, DIGEST = 12.0, 3.0, "e470d3043fb3"  # the adapter file's sha256 starts with DIGEST
RAW = (FRAMES, HEIGHT * 3 // 2, WIDTH)  # the yuv420p frames of the whole clip
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_FIRST_LATENT_HOLD")
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "references=", "keyframe", "prompt encode", "ignored", "T1205", "low-res", "lowres", "LoFi", "fidelity",
        "turbo adapter", "step cache", "skipped")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _write(name, rec):
    tmp = ROOT / f"{name}.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, "commit": COMMIT, **rec}, indent=1))
    os.replace(tmp, ROOT / name)


def _host():
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), **mem}


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _noise(x):
    return None if x is None else hashlib.sha256(x.float().numpy().tobytes()).hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def _try(read):
    try:
        return read()
    except Exception as e:
        return f"unknown: {type(e).__name__}"


def _applied(pipeline):  # what the loaded transformer's first block holds
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    return {key: str(_try(read))[:80] for key, read in (
        ("agmm_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: b.use_fused_agmm),
        ("ff1_fidelity", lambda: b.ff1_compute_kernel_config.math_fidelity),
        ("qkv_fidelity", lambda: b.attn.qkv_compute_kernel_config.math_fidelity),
        ("sdpa_fidelity", lambda: b.attn.sdpa_matmul_fidelity),
    )}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    yuv, meta = ROOT / f"{NAME}.yuv", ROOT / f"{NAME}.json"
    if meta.exists() and yuv.exists() and yuv.stat().st_size == int(np.prod(RAW)):
        (ROOT / "done").write_text(f"{JOB}\n")
        logger.info(f"T1205 {NAME} is kept already: nothing rendered")
        return
    case = json.load(open(os.environ["T1205_CASES"]))[CASE]
    assert NAME == "lxhr-r-s44" and ADAPTER, (NAME, ADAPTER)
    for k in (*SOL_KEYS, "H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH",
              "MINIMAX_H3_VIDEO_SHIFT", "MINIMAX_H3_AUDIO_SHIFT"):
        assert k in SET or k not in os.environ, f"{k}={os.environ[k]!r}: a switch the runner (T1205_SET) does not name"
    pictures = {}
    for anchor, path in PICTURES.items():
        with Image.open(path) as im:
            assert im.size == (WIDTH, HEIGHT), f"{path}: {im.size}"  # at the clip's size: the pipeline does not resample it
            pictures[anchor] = im.convert("RGB")
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1205_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is links into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s and would write a 63 G leaf
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1205 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1205 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer_ref", "text_encoder", "vae", "audio_vae"), task="ref2va",
        vae_output_type="yuv420", warmup=False, lora_path=ADAPTER, lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # as task 1115's ref2va jobs: the audio decode runs eagerly
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    loaded = {
        "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "transformer_cache": cached or None, "dit_weight_mode": _try(pipeline._dit_weight_mode), "task": _try(lambda: pipeline.task),
        "trace_denoise": pipeline.trace_denoise, "requested_sol": str(pipeline._requested_sol_schedule()),
        "sol_preset": _try(pipeline._sol_preset), "keyframe_noise_aug": str(getattr(pm, "MINIMAX_H3_KEYFRAME_NOISE_AUG", None)),
        "vae_encoder_dtype": str(vae.dtype), "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
        "applied": _applied(pipeline), "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())), "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    }
    _append("setup.jsonl", {"kind": "load", **loaded, "adapter": ADAPTER, "switches": switches, "host": _host()})
    logger.info(f"T1205 load {load_s} s, weights {str(weights)[:12]}, preset {loaded['sol_preset']}, requested sol {loaded['requested_sol']}")
    assert str(weights).startswith(DIGEST) and getattr(pipeline, "transformer_file", None) is None, (weights, DIGEST)
    assert (pipeline.video_shift, pipeline.audio_shift) == (VIDEO_SHIFT, AUDIO_SHIFT), (pipeline.video_shift, pipeline.audio_shift)

    req, held, steps, marks, lines, stopped = {}, {}, [], {}, [], []
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    pack0, decode0 = pm.build_ref2va_packed_sequence, pipeline._decode_video

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):  # the request's start noise: the pictures' conditioning noise is drawn first, then video, audio
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({
            "condition": _try(lambda: _noise(out[0])), "video": _noise(out[1]), "audio": _noise(out[2]),
            "condition_shapes": [list(s) for s in kw.get("condition_latent_shapes", ())]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def pack(text_token_tags, references, *args, **kw):  # where each picture's rows sit: time, and the grid's corners
        layout = pack0(text_token_tags, references, *args, **kw)
        try:
            pos, cursor, blocks = layout.position_ids, int(text_token_tags.shape[0]), []
            for r in references:
                rows = pos[cursor : cursor + r.num_video_rows]
                blocks.append({"anchor": getattr(r, "anchor", None), "latent": [r.latent_height, r.latent_width], "rows": r.num_video_rows,
                               "time": sorted({round(float(x), 4) for x in rows[:, 0]}),
                               "hw": [round(float(x), 4) for x in (rows[0, 1], rows[0, 2], rows[-1, 1], rows[-1, 2])]})
                cursor += r.num_video_rows
            video = pos[layout.video_indices[layout.num_condition_video_rows :]]  # the generated video rows
            req["packed"] = {"text_tokens": int(text_token_tags.shape[0]), "sequence_length": int(layout.sequence_length), "pictures": blocks,
                             "target_time": [round(float(video[0, 0]), 4), round(float(video[-1, 0]), 4)],
                             "target_hw": [round(float(x), 4) for x in (video[0, 1], video[0, 2], video[-1, 1], video[-1, 2])]}
        except Exception as e:
            req["packed_error"] = f"{type(e).__name__}: {e}"[:300]
        return layout

    def decode(vae_, rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = _try(lambda: [int(x) for x in args[:4]])  # latent frames, height, width, condition rows
        return decode0(vae_, rows, *args, **kw)

    def on_event(event):
        now, kind = time.perf_counter(), type(event).__name__
        if kind == "DenoiseStep":
            last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
            steps.append(now)
            _append("progress.jsonl", {"name": NAME, "step": len(steps), "step_s": round(now - last_t, 3)})
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    asked = FORWARDS + 1  # serving: an adapter's forwards plus one (h3.turbo_steps)
    need = 90.0  # one clip with its first-request compiles (task 1115's first LightX2V reference clip: 34 s)
    try:
        if time.time() + need > DEADLINE:
            stopped.append(f"{NAME}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1205 out of time: {stopped[-1]}")
        else:
            pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
            pm.build_ref2va_packed_sequence, pipeline._decode_video = pack, decode
            sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
            vae.last_decode_profile = None
            host, asked_schedule = _host(), pipeline._requested_sol_schedule()
            references = [MiniMaxH3Reference(image=pictures[a], anchor=a) for a in ("first", "last")]
            error = out = None
            t = time.perf_counter()
            try:
                out = pipeline(case["video_prompt"], seed=SEED, on_event=on_event, num_inference_steps=asked,
                               num_frames=FRAMES, height=HEIGHT, width=WIDTH, references=references)
            except Exception as e:
                error = e
            finally:
                end = time.perf_counter()
                logger.remove(sink)
                schedule = getattr(pipeline, "_sol_schedule", None)
            start = marks.get("denoising", [t])[0]
            flags, first = req.get("dense_steps", []), req.get("first_stage", [])
            low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
            n_low = int(low.group(1)) if low else 0
            if schedule is None:
                pattern = "L" * n_low + "d" * (FORWARDS - n_low)
            else:
                pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-FORWARDS:], first[-FORWARDS:]))
            rec = {
                "name": NAME, "token": "r-s44", "case": CASE, "seconds": SECONDS, "seed": SEED, "forwards": FORWARDS, "num_inference_steps": asked,
                "kind": "reference mode: two anchored picture references (first, last), no image= / last_image=",
                "model": "h3-fast-r2v: MiniMax H3 transformer_ref (task ref2va) + LightX2V ref2v 4-step adapter", "size": f"{WIDTH}x{HEIGHT}",
                "frames": FRAMES, "prompt_sha256": case["sha256"][:12], "prompt_chars": case["chars"],
                "adapter": ADAPTER, "adapter_sha256": str(weights)[:12], "adapter_strength": pipeline.lora_strength,
                "references": [{"anchor": a, "file": PICTURES[a], "size": list(pictures[a].size), "sha256": _sha(np.asarray(pictures[a]))} for a in ("first", "last")],
                "arm_env": {k: os.environ.get(k) for k in SET}, "switches": switches, **loaded,
                "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
                "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
                **req,
                "step_cache_default": _try(lambda: policy.step_cache_default(asked, pm.video_latent_num_frames(FRAMES), weights, keyframe_anchors=("first", "last"))),
                "step_cache_log": [x for x in lines if "step cache" in x][:4],
                "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
                "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
                "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
                "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host,
                "first_frame_pin": "none: serving pins and fades only a job with image= (ltx_server/h3.py:1466, 1532-1533)",
                "serving": "H3_ANCHORED_REFS = False (ltx_server/config.py:443 at 53b0d6c93): serving does not send anchored references today",
                "log": lines[:80],
            }
            anchors = [b.get("anchor") for b in (req.get("packed") or {}).get("pictures", [])]
            checks = [
                (len(steps) == FORWARDS, f"{len(steps)} forwards ran, not {FORWARDS}"),
                (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
                (len(pattern) == FORWARDS, f"pattern {pattern!r} for {FORWARDS} forwards"),
                (sorted(map(str, anchors)) == ["first", "last"], f"packed pictures' anchors {anchors} ({req.get('packed_error')})"),
            ]
            rec["warnings"] = [why for ok, why in checks if not ok]
            if error is not None:
                rec["error"] = f"{type(error).__name__}: {error}"[:800]
                _append("renders.jsonl", rec)
                raise error
            if "rows" in held:
                rows = held["rows"].detach().cpu().float().numpy()
                np.save(ROOT / f"{NAME}.rows.npy", rows)
                rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
            rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
            frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
            assert frames.shape == RAW and frames.dtype == np.uint8, (frames.shape, frames.dtype)
            frames.tofile(ROOT / f"{NAME}.yuv.tmp")
            os.replace(ROOT / f"{NAME}.yuv.tmp", yuv)
            rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype), "pix_fmt": "yuv420p"}
            rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"
            wave = out.audio[0].detach().cpu().float().numpy()
            np.save(ROOT / f"{NAME}.aud.npy", wave)
            rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
            rec["save_s"] = round(time.perf_counter() - end, 2)
            _append("renders.jsonl", rec)
            kept = {k: v for k, v in rec.items() if k != "log"}
            kept["attention_log"] = [x for x in lines if "attention: " in x or "low-res" in x or "LoFi" in x][:8]
            _write(f"{NAME}.json", kept)
            logger.info(f"T1205 kept {NAME}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, schedule {schedule}, "
                        f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1205 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pm.build_ref2va_packed_sequence, pipeline._decode_video = pack0, decode0
    if meta.exists():
        (ROOT / "done").write_text(f"{JOB}\n")
    else:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {NAME}\n")
    logger.info(f"T1205 job over: missing {'none' if meta.exists() else NAME}, stopped {stopped or 'no'}")
