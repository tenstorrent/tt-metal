"""drive_t1122.py: task #1122's clips of one model (label) in one blx04 job, lossless frames out (run1122.sh starts it).

A clip is a plan token <case>-<seconds>-f<forwards>-<arm>-s<seed>, its name <label>-<token>:
  case     ex1, ex4 = the text after 'Generated video:' of chat-int's mode_matrix_inputs/ex<N>/prompt.txt; c4 = task
           #1060's case 4 prompt. Text only: no start frame is sent
  seconds  6 or 10 (policy.get_num_frames), 1344x768, sound
  arm      the request's switches, set in os.environ for that request alone and taken out after it (the tree reads
           them at each request); T1122_ARMS (JSON {arm: {"env": {...}, "sinks": true|false|null}}) replaces or adds arms
           a  as served: what serving sent for the model at the user's renders (ltx-server release 6c2e4e1e, h3.py
              request_env): nothing for HyperFlow and LightX2V (the tree's default Sol-Attn schedule, low-res first
              forwards and LoFi matmuls); for Turbo (v1t) and Mystic 0.25 (v1tm025) H3_SOL_DENSE_JOB=1 on a text job
              longer than 6 s at 6 or 8 forwards (Mystic: 8 or 4) and on a Mystic start-frame job at 8 forwards of any
              length; nothing on a 6 s text job or on a start-frame job of the Turbo file (served_env below; until
              03:20 PST 12-02 it left the job kind out: job 130's v1t-ex4s-10-f6-a-s44 got the switch serving does
              not send)
           b  a with H3_SOL_ATTN=0: no sparse schedule, every forward dense (the tree's other defaults stay)
           c  b with MINIMAX_H3_LOWRES_STEPS=0: every forward dense at full resolution
           d  c's request switches in a job loaded with main's matmul fidelity, no step cache, no AdaLN precompute
              (label <model>.d; run1122.sh names the switches). dm, ds, da, dv: d with one of them put back
           k  a with the model's Sol preset given sinks=True (no switch exists: policy.SOL_PRESETS is patched for the
              request); l  MINIMAX_H3_LOWRES_STEPS=0 alone; j  H3_SOL_DENSE_JOB=1
The start noise depends only on the seed and the clip's shape: its sha256 is in each record, so the arms of a seed
are proven to start from the same noise. Each record carries what ran: the tree's 'attention:' and 'low-res' log
lines, the dense/sparse flag of every forward, whether the ring matmuls ran at LoFi, the seconds of each forward and
section. A record's `warnings` lists what did not hold (for example a dense arm that ran a sparse forward).
T1122_PLAN is what the job must keep (all kept: the file `done`), T1122_OPT what it adds while the time allows. A clip
is kept when <name>.json exists (written last); a later job of the label skips kept clips. No in-job mp4.
Adapter labels (hf: HyperFlow, 8 forwards; lx: LightX2V fl2v, 4 forwards): MiniMaxH3TurboPipeline merges T1122_ADAPTER
over the plain H3 transformer at strength 1 with the adapter's own shifts and serving's num_inference_steps (forwards
plus one). Label v1t: the served 10Eros-Max Turbo file; v1tm025: the served Mystic 0.25 file, loaded with serving's
worker switches (H3_SOL_ATTN=1, H3_SOL_TAU=1.13, H3_SOL_DENSE_STEPS=3, 160 AdaLN rows). T1122_LOAD_KEYS names the
request switches run1122.sh set at load (a worker's or a variant's): they hold for every request, under the arm's own.
Converted weights are read from the cache, never written.
"""
# READY1122
import dataclasses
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

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1122_ROOT"])
DEADLINE = float(os.environ["T1122_DEADLINE"])
LABEL = os.environ.get("T1122_LABEL", "")
JOB = os.environ.get("T1122_JOB", "")
PLAN = [x for x in os.environ.get("T1122_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1122_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1122_ADAPTER", "")
# label -> the adapter's video shift, audio shift, forwards, digest start
ADAPTERS = {"hf": (12.0, 3.0, 8, "9297f4505bfd"), "lx": (6.0, 3.0, 4, "97b775707bb5")}
MODEL = LABEL.split(".")[0]  # label = model[.variant]: the variant names the job's load-time settings
VARIANT = LABEL.split(".")[1] if "." in LABEL else ""
LOAD_KEYS = tuple(os.environ.get("T1122_LOAD_KEYS", "").split())
FILES = {"v1t": "EROS_MAX_V1_TURBO", "v1tm025": "EROS_MAX_V1_TURBO_MYSTIC_025"}
# h3.py SOL_DENSE_TURBO_CELLS / SOL_DENSE_CELLS at 67bad3cb6~1: (job kind, forwards) -> dense on clips longer than
# these seconds (None: any length). No entry for a start-frame job of the ErosMax file: it ran the tree's Sol default.
SERVED_DENSE = {"v1t": {("text", 6): 6, ("text", 8): 6},
                "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6}}
TREE = MODEL in ADAPTERS

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE")
ARMS = {
    "a": {"env": {}, "sinks": None},
    "b": {"env": {"H3_SOL_ATTN": "0"}, "sinks": None},
    "c": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None},
    **{x: {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None} for x in ("d", "dm", "ds", "da", "dv")},
    # d at the vendor script's video shift (update of 23:50 PST 12-01). "video_shift" is the pipeline's own field, which the
    # tree reads when it builds each request's schedulers: set on the loaded pipeline for this request alone, put back after it
    "d12": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None, "video_shift": 12.0},
    # c and d with the same text in MiniMax's official start-frame prompt format (update of 00:25 PST 12-02, finding D6 of
    # /home/smarton/fasth3/private/weights-setup/TABLE.txt): only the prompt differs from c or d of the same job
    "cp": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None, "prompt": "official"},
    "dp": {"env": {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None, "prompt": "official"},
    "k": {"env": {}, "sinks": True},
    "l": {"env": {"MINIMAX_H3_LOWRES_STEPS": "0"}, "sinks": None},
    "j": {"env": {"H3_SOL_DENSE_JOB": "1"}, "sinks": None},
    **json.loads(os.environ.get("T1122_ARMS") or "{}"),
}


# MiniMax's guide docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md (huggingface.co/MiniMaxAI/MiniMax-H3, sha256 2cfebc096a6e):
# line 19 the instruction of a request with a start frame, line 34 "The instruction must be the first line of the final
# prompt, followed by one blank line before the core fields", line 39 the first core field. The same string opens the
# prompt of scripts/readme/reproducible-768p-fl2va-request.sh (github.com/MiniMax-AI/MiniMax-H3). Our text has no
# overall_soundscape or non_diegetic_music field (lines 41, 43): none is made up here.
OFFICIAL_HEAD = "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced."


def prompt_of(c, text):
    """The prompt as sent and its format: the case's text as it is, or the same text in the official start-frame format."""
    if ARMS[c["mode"]].get("prompt") != "official":
        return text, "plain"
    assert c["files"], f"{c['name']}: the official format's first line names a start frame, this clip has none"
    return f"{OFFICIAL_HEAD}\n\nintegrated_multimodal_description: [Shot 1] {text}", "official: instruction line, blank line, integrated_multimodal_description: [Shot 1] + the same text"


def served_env(c):
    """Serving's per-request switches for this clip (h3.py request_env): Turbo's and Mystic's dense text cells, and
    Turbo's 10 s 4-forward text job without the low-res first stage."""
    env = {}
    kind = "image" if c["files"] else "text"
    if MODEL == "v1t" and (kind, c["dur"], c["forwards"]) == ("text", 10, 4):
        env["MINIMAX_H3_LOWRES_STEPS"] = "0"
    cells = SERVED_DENSE.get(MODEL, {})
    cell = (kind, c["forwards"])
    if cell in cells and (cells[cell] is None or c["dur"] > cells[cell]):
        env["H3_SOL_DENSE_JOB"] = "1"
    return env


WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1122", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "step cache", "skipped")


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


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def clip_of(token):
    m = re.fullmatch(r"(ex1|ex4s|ex4|c4)-(6|10)-f(\d+)-([a-z][a-z0-9]*)-s(\d+)", token)
    assert m, f"plan token {token!r}"
    case, dur, forwards, arm, seed = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4), int(m.group(5))
    # ex4s: case ex4 with its start frame (image= only), the hedgehog still-camera cell of the 23:17 PST 12-01 update
    files = {"image": Path(os.environ["T1122_FRAME"])} if case == "ex4s" else {}
    case = case.rstrip("s")
    assert arm in ARMS, f"token {token}: no arm {arm!r}"
    assert not TREE or forwards == ADAPTERS[MODEL][2], f"token {token}: {LABEL} runs {ADAPTERS[MODEL][2]} forwards"
    return {"name": f"{MODEL}-{token}", "token": token, "case": case, "dur": dur, "frames": policy.get_num_frames(dur),
            "forwards": forwards, "mode": arm, "seed": seed,
            "files": files}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1122(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1122_CASES"]))
    base = {k: os.environ[k] for k in SOL_KEYS if k in os.environ}
    for k in base:
        assert k in LOAD_KEYS, f"{k}={base[k]!r}: the job starts with every request switch unset but run1122.sh's own ({LOAD_KEYS})"
    assert bool(ADAPTER) == TREE, (LABEL, ADAPTER)
    for k in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert not TREE or k not in os.environ, f"{k} is set on an adapter label"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    for c, _ in clips:
        for f in c["files"].values():
            with Image.open(f) as im:
                assert im.size == (WIDTH, HEIGHT), f"{f}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1122_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a link into another owner's cache: read it, never write there
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1122 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1122 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
                  task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)
    t0 = time.perf_counter()
    if TREE:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            **common, lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[MODEL][0], audio_shift=ADAPTERS[MODEL][1])
    else:
        pipeline = MiniMaxH3Pipeline.create_pipeline(**common)
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "adapter": ADAPTER or None, "transformer_cache": cached or None,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
        "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()}, "sol_default_on_text": dict(policy.SOL_DEFAULT_ON_TEXT),
        "lowres_defaults": [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()],
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
    })
    logger.info(f"T1122 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}")
    if TREE:
        assert str(weights).startswith(ADAPTERS[MODEL][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
        assert (getattr(pipeline, "hyperflow", None) is not None) == (MODEL == "hf"), LABEL
    else:
        assert weights == getattr(policy, FILES[MODEL]), weights
    assert preset == {"hf": "hyperflow", "lx": "lightx2v"}.get(MODEL, "10eros-max"), preset
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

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
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
    compiled, last = set(), {"arm": None}

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1122 out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards, arm = c["name"], c["forwards"], ARMS[c["mode"]]
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        env = {**(served_env(c) if c["mode"] == "a" else {}), **arm["env"]}
        for k in SOL_KEYS:
            os.environ.pop(k, None)
        os.environ.update(base)
        os.environ.update(env)
        presets0 = policy.SOL_PRESETS
        if arm.get("sinks") is not None:
            policy.SOL_PRESETS = {**presets0, preset: dataclasses.replace(presets0[preset], sinks=bool(arm["sinks"]))}
        asked = forwards + 1  # serving: an adapter's forwards plus one (h3.turbo_steps), a file's H3_STEPS the same way
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        asked_schedule = pipeline._requested_sol_schedule()
        shifts0 = (pipeline.video_shift, pipeline.audio_shift)
        if arm.get("video_shift") is not None:
            assert TREE and getattr(pipeline, "hyperflow", None) is None, f"{name}: a shift per request only on an adapter with no fixed grid"
            pipeline.video_shift = float(arm["video_shift"])
        shifts = (pipeline.video_shift, pipeline.audio_shift)
        prompt, prompt_format = prompt_of(c, cases[c["case"]]["video_prompt"])
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=HEIGHT, width=WIDTH, **keys)
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            schedule = getattr(pipeline, "_sol_schedule", None)
            try:  # whether the tree ran this job's ring attention matmuls at LoFi (its default for some adapter jobs)
                lofi = bool(pipeline._ring_matmul_lofi("image" if keys else "text", pm.video_latent_num_frames(c["frames"])))
            except Exception as e:
                lofi = f"unknown: {type(e).__name__}"
            for k in env:
                os.environ.pop(k, None)
            os.environ.update(base)
            policy.SOL_PRESETS = presets0
            pipeline.video_shift, pipeline.audio_shift = shifts0
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        if schedule is None:
            pattern = "L" * n_low + "d" * (forwards - n_low)
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-forwards:], first[-forwards:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": "start frame" if keys else "text", "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "mode": c["mode"], "arm_env": env, "load_env": base, "variant": VARIANT, "arm_sinks": arm.get("sinks"),
            "video_shift": shifts[0], "audio_shift": shifts[1], "load_video_shift": shifts0[0],
            "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"], "frame_files": {k: str(f) for k, f in c["files"].items()},
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "prompt_chars": len(prompt), "prompt_format": prompt_format,
            "text_sha256": cases[c["case"]]["sha256"][:12], "weights": weights,
            "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req, "num_inference_steps": asked, "adapter": ADAPTER or None, "ring_matmul_lofi": lofi,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (not (env.get("H3_SOL_ATTN") == "0" or env.get("H3_SOL_DENSE_JOB") == "1") or "s" not in pattern, f"a dense arm ran {pattern}"),
            (env.get("H3_SOL_ATTN") != "0" or schedule is None, f"H3_SOL_ATTN=0 but the schedule is {schedule}"),
            (env.get("MINIMAX_H3_LOWRES_STEPS") != "0" or n_low == 0, f"MINIMAX_H3_LOWRES_STEPS=0 but {n_low} low-res forwards ran"),
            (len(pattern) == forwards, f"pattern {pattern!r} for {forwards} forwards"),
            (pipeline.video_shift == shifts0[0], f"video shift left at {pipeline.video_shift}, loaded with {shifts0[0]}"),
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
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x or "low-res" in x or "LoFi" in x][:8]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1122 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, lofi {lofi}, schedule {schedule}, "
                    f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            shape = (c["case"], c["dur"], c["forwards"])
            need = 20.0 + c["forwards"] * (3.7 if VARIANT else 2.5) * c["dur"] / 10 + (50.0 if shape not in compiled else 0.0) + (30.0 if last["arm"] != c["mode"] else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(shape)
            last["arm"] = c["mode"]
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1122 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1122 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
