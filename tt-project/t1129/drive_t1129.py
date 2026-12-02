"""drive_t1129.py: task #1129's one clip of HyperFlow's default path in one blx04 job (run1129.sh starts it).

A trimmed copy of task #1122's drive_t1122.py. The clip is T1129_PLAN's one token <case>-<seconds>-f<forwards>-n-s<seed>
(ex4-10-f8-n-s42), its name hf-<token>: case ex4 = the text after 'Generated video:' of chat-int's
mode_matrix_inputs/ex4/prompt.txt, text only, 1344x768, sound; arm n = no request setting at all (the job starts
with every Sol-Attn and low-res switch unset and sets none). MiniMaxH3TurboPipeline merges the HyperFlow adapter
(T1129_ADAPTER) over the plain H3 transformer at strength 1 with the adapter's own shifts (video 12, audio 3) and
serving's num_inference_steps (forwards plus one). Converted weights are read from the cache, never written.

What the record proves about the default path, forward by forward (`forwards_ran`): the blocks whose ring attention
ran through Sol-Attn (0 of 50 = full attention) and the packed length of the stage the forward ran in (one stage of
the full-resolution length = no low-res first stage). `warnings` lists what did not hold; any warning fails the test,
after the clip is kept. The start noise depends only on the seed and the clip's shape: its sha256 and the final
latent's are in the record, to set beside task #1122's all-dense full-resolution arm (c) of the same seed.
One clip, no second render: this is no timing run. The seconds in the record are those of a process's first clip.
"""
# READY1129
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

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1129_ROOT"])
DEADLINE = float(os.environ["T1129_DEADLINE"])
JOB = os.environ.get("T1129_JOB", "")
PLAN = [x for x in os.environ.get("T1129_PLAN", "").split(",") if x]
ADAPTER = os.environ.get("T1129_ADAPTER", "")
VIDEO_SHIFT, AUDIO_SHIFT, FORWARDS, DIGEST = 12.0, 3.0, 8, "9297f4505bfd"  # the HyperFlow adapter's own
LABEL = "hf"

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
# every switch a request (or a worker) could use to ask for Sol-Attn, a low-res stage or another fidelity: all unset
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_PRESET", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB",
            "H3_SOL_DENSE_STEPS_JOB", "H3_SOL_COUNT_LOWRES", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE",
            "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE", "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE")
WIDTH, HEIGHT = 1344, 768
FULL_LATENT = (HEIGHT // 16, WIDTH // 16)  # 48 x 84
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "prompt encode", "ignored", "T1129", "low-res", "lowres", "LoFi", "fidelity", "hyperflow", "turbo adapter",
        "step cache", "skipped")


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            if k in ("MemFree", "MemAvailable"):
                mem[k] = round(int(v.split()[0]) / 1048576, 1)
    return {"load1": round(os.getloadavg()[0], 1), **mem}


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def clip_of(token):
    m = re.fullmatch(r"(ex4)-(10)-f(\d+)-n-s(\d+)", token)
    assert m, f"plan token {token!r}"
    dur, forwards, seed = int(m.group(2)), int(m.group(3)), int(m.group(4))
    assert forwards == FORWARDS, f"token {token}: HyperFlow runs {FORWARDS} forwards"
    return {"name": f"{LABEL}-{token}", "token": token, "case": m.group(1), "dur": dur, "frames": policy.get_num_frames(dur),
            "forwards": forwards, "seed": seed}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1129(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1129_CASES"]))
    for k in SOL_KEYS:
        assert k not in os.environ, f"{k}={os.environ[k]!r}: the job runs with no request setting"
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert k not in os.environ, f"{k} is set"
    assert len(PLAN) == 1, f"one clip a job, not {PLAN}"
    c = clip_of(PLAN[0])
    name = c["name"]
    if (ROOT / f"{name}.json").exists():
        (ROOT / "done").write_text(f"{JOB}\n")
        return
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1129_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a link into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1129 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1129 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
        vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER, lora_path=ADAPTER, lora_strength=1.0,
        video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT)
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    blocks = list(pipeline._transformer.transformer_blocks)
    lowres_defaults = [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()]
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "adapter": ADAPTER, "transformer_cache": cached or None,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
        "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()},
        "sol_default_on_text": dict(getattr(policy, "SOL_DEFAULT_ON_TEXT", {})),
        "lowres_defaults": lowres_defaults, "blocks": len(blocks),
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
    })
    logger.info(f"T1129 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}, "
                f"SOL_DEFAULT_ON {dict(policy.SOL_DEFAULT_ON)}, LOWRES_DEFAULTS {lowres_defaults}")
    assert str(weights).startswith(DIGEST) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
    assert getattr(pipeline, "hyperflow", None) is not None and preset == "hyperflow", preset
    # the tree under test is the landed default: HyperFlow in neither table, its preset still there for a request
    assert "hyperflow" not in policy.SOL_DEFAULT_ON and "hyperflow" in policy.SOL_PRESETS, policy.SOL_DEFAULT_ON
    assert not any(str(k[0]).startswith(DIGEST) for k in pm.LOWRES_DEFAULTS), lowres_defaults
    assert requested is None, requested
    pipeline._warming_audio_trace, pipeline.trace_audio = pipeline.trace_audio, False

    req, held = {}, {}
    build0, draw0, decode0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._decode_video

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    need = 70.0  # a process's first clip of this cell took 62 s with more to compile (blx04 job 092)
    if time.time() + need > DEADLINE:
        why = f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)"
        (ROOT / "stopped").write_text(why + "\n")
        logger.warning(f"T1129 out of time: {why}")
        return

    forwards = c["forwards"]
    steps, marks, lines, ran = [], {}, [], []

    def on_event(event):
        now, kind = time.perf_counter(), type(event).__name__
        if kind == "DenoiseStep":
            last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
            steps.append(now)
            seq = pipeline.last_seq_len
            row = {"forward": len(steps), "sigma": round(float(event.sigma), 5),
                   "sol_blocks": sum(bool(getattr(b.attn, "_sol", {}).get("on")) for b in blocks), "blocks": len(blocks),
                   "sol_key": getattr(pipeline, "_sol_key", None), "packed": int(seq.logical), "bucket": int(seq.padded),
                   "step_s": round(now - last_t, 3)}
            ran.append(row)
            _append("progress.jsonl", {"name": name, **row})
            logger.info(f"T1129 forward {row['forward']} of {event.total}: Sol-Attn blocks {row['sol_blocks']} of {row['blocks']}, "
                        f"packed {row['packed']} (bucket {row['bucket']}), {row['step_s']} s")
        elif kind in ("SectionStart", "SectionEnd"):
            marks.setdefault(event.name, []).append(now)

    sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
    pipeline._build_schedulers, pm.draw_request_latents, pipeline._decode_video = build, draw, decode
    vae.last_decode_profile = None
    host = _host()
    error = out = None
    t = time.perf_counter()
    try:
        out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=forwards + 1,
                       num_frames=c["frames"], height=HEIGHT, width=WIDTH)
    except KeyboardInterrupt as e:
        (ROOT / "stopped").write_text(f"stopped by a signal ({e}); missing {name}\n")
        logger.warning("T1129 stopped by a signal")
        return
    except Exception as e:
        error = e
    finally:
        end = time.perf_counter()
        logger.remove(sink)
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._decode_video = build0, draw0, decode0
    schedule = getattr(pipeline, "_sol_schedule", None)
    try:  # whether the tree ran this job's ring attention matmuls at LoFi (its default for some adapter jobs)
        lofi = bool(pipeline._ring_matmul_lofi("text", pm.video_latent_num_frames(c["frames"])))
    except Exception as e:
        lofi = f"unknown: {type(e).__name__}"
    start = marks.get("denoising", [t])[0]
    stages = [x for x in lines if "packed sequence" in x]
    lowres = [x for x in lines if "low-res first stage" in x]
    sol_lines = [x for x in lines if "attention: Sol-Attn" in x]
    geometry = req.get("decode_geometry") or []
    rec = {
        "name": name, "token": c["token"], "case": c["case"], "kind": "text", "seconds": c["dur"], "seed": c["seed"],
        "forwards": forwards, "mode": "n", "arm_env": {}, "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"],
        "prompt_sha256": cases[c["case"]]["sha256"][:12], "prompt_chars": cases[c["case"]]["chars"], "weights": weights,
        "forwards_ran": ran, "pattern_ran": "".join("s" if r["sol_blocks"] else "d" for r in ran),
        "lowres_forwards": len(lowres), "packed_stages": stages, "sol_schedule": str(schedule), "sol_asked": str(requested),
        "sol_key": str(getattr(pipeline, "_sol_key", None)), **req, "num_inference_steps": forwards + 1, "adapter": ADAPTER,
        "ring_matmul_lofi": lofi, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
        "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "first_clip_of_process": True,
        "log": lines[:80],
    }
    checks = [
        (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
        (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
        (all(r["sol_blocks"] == 0 and r["sol_key"] is None for r in ran), f"a forward ran Sol-Attn blocks: {[r['sol_blocks'] for r in ran]}"),
        (schedule is None and not sol_lines, f"a Sol-Attn schedule ran: {schedule} {sol_lines}"),
        (not lowres, f"a low-res first stage ran: {lowres}"),
        (len(stages) == 1 and len({r["packed"] for r in ran}) == 1, f"more than one stage: {stages}"),
        (geometry[1:3] == list(FULL_LATENT), f"decode geometry {geometry}, not latent {FULL_LATENT}"),
    ]
    rec["warnings"] = [why for ok, why in checks if not ok]
    if error is not None:
        rec["error"] = f"{type(error).__name__}: {error}"[:800]
        _append("renders.jsonl", rec)
        raise error
    rows = held.get("rows")
    if rows is not None:
        rows = rows.detach().cpu()
        rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
        rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
    rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
    frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
    frames.tofile(ROOT / f"{name}.yuv")
    rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
    rec["crc32"] = f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"
    wave = out.audio[0].detach().cpu().float().numpy()
    np.save(ROOT / f"{name}.aud.npy", wave)
    rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
    rec["save_s"] = round(time.perf_counter() - end, 2)
    _append("renders.jsonl", rec)
    kept = {k: v for k, v in rec.items() if k != "log"}
    kept["attention_log"] = [x for x in lines if "attention: " in x or "low-res" in x or "LoFi" in x or "packed sequence" in x][:8]
    tmp = ROOT / f"{name}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **kept}, indent=1))
    os.replace(tmp, ROOT / f"{name}.json")
    (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1129 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {rec['pattern_ran']}, lofi {lofi}, "
                f"schedule {schedule}, stages {stages}, noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, "
                f"warnings {rec['warnings'] or 'none'}")
    assert not rec["warnings"], rec["warnings"]
