# READY1355
"""Task #1355 (user order, message ids 3131 and 3155): per-clip cuts of the 10 s first+last-frame ErosMax stream clip.

One model load of the low-step ErosMax file (v1t) under one of two labels, then the plan's clips, 10 s (243 frames) at
1344x768 from the ex4 start and last pictures, every clip with MINIMAX_H3_PROMPT_REUSE=0 (a stream sends a new prompt
every clip, user msg 2074). A plan token is ex4fl-10-f<forwards>[r<full forwards>]-<arm>-s<seed>[-w|-b|-wb]:
  label srv  serving's ErosMax load (H3_SOL_ATTN=0 and its fidelity switches, decode overlap at its default 64).
    arm eu   one pass as served: MINIMAX_H3_SAMPLER=euler, <forwards> forwards at full size (f4 = the served clip,
             f3 = the cut to three forwards).
    arm 2p   two passes as one request: MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=<forwards> at 2/3 size,
             the learned upscaler, MINIMAX_H3_REFINE_STEPS=<full forwards> at full size (r1 = one full forward).
  label sol  the same load with H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 and H3_VAE_TILE_OVERLAP=32.
    arm d    every forward dense (H3_SOL_DENSE_JOB=1): the decode overlap cut alone.
    arm s3 / s2 / s1   the first 3 / 2 / 1 forwards dense, the rest sparse (H3_SOL_DENSE_STEPS_JOB=<n>).
    arm 2p   the two-pass request under this load (its forwards are dense): the stack with the overlap cut.
  -w   the warm-up render of a block (untimed; record and crc32 kept, no frames); -b a timed repeat of a clip that
       ran earlier in the job; -wb the warm-up of the repeat block.
A token of this task ends in .<variant><n> (n numbers the block, so a clip can repeat); the tree under test is
ltx-rt 91179de6a19a + commits a7c3172462d0 (the learned upscaler replays a trace) and dca74c60578d:
  .new   the tree as it is (the upscaler traced: the default path of the landing head).
  .old   the upscaler eager, as before the commit: MINIMAX_H3_LOWRES_UPSCALER_TRACE=0 around the request.
  arm 2e   the 2p request with MINIMAX_H3_SAMPLER=euler (the stream recipe 3 small + 1 full of task 1324).
  .prof  .new with vae.profile=True: the decode's device bucket is synced, so read-back and join show their own time.
  .snd   .new with the sound decode traced (as serving's worker runs it); it stays traced for every later clip.
  .reuse .new without MINIMAX_H3_PROMPT_REUSE=0: the pipeline's own prompt reuse (a repeat of prompt and pictures).
Kept per clip: the record <name>.json (sigmas, time per step, sections, decode profile, timed calls with their start
against the request's start, stamped log lines, crc32 of the frames, sha256 of latents and sound, and each against
the first clip of the same arm and seed). No frames or waveforms are written: the proof is the hashes. The start-noise
sha256 is taken on warm-up clips only (hashing sits on the timed path).
A structure copy of task 1316's drive_t1316.py.
"""
import hashlib
import json
import os
import re
import signal
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1355_ROOT"])
DEADLINE = float(os.environ["T1355_DEADLINE"])
LABEL = os.environ.get("T1355_LABEL", "v1t")
JOB = os.environ.get("T1355_JOB", "")
PLAN = [t for t in os.environ.get("T1355_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1355_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1355_LOAD_KEYS", "").split())
REF = LABEL.endswith("ref")
MODEL = LABEL[:-3] if REF else LABEL
MODEL = {"srv": "v1t", "sol": "v1t", "land": "v1t"}.get(MODEL, MODEL)  # the follow-up cells render the v1t file under their own label
FILES = {"v1t": "EROS_MAX_V1_TURBO", "v1tm025": "EROS_MAX_V1_TURBO_MYSTIC_025"}
# serving's per-request H3_SOL_DENSE_JOB=1 cells (h3.py 875cd5289): (kind, forwards) -> over this many seconds (None: any)
SERVED_DENSE = {
    "v1t": {("text", 6): 6, ("text", 8): 6},
    "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6},
}
ARMS = {"eu": "euler", "2p": "lcm", "2e": "euler", "d": "euler", "s1": "euler", "s2": "euler", "s3": "euler"}
SOL_ARMS = {"d": None, "s1": 1, "s2": 2, "s3": 3}  # dense forwards before the sparse ones (None: all dense)
REFINE = 3
# task 1106's L1344 (task 1104's request): the card's recipe as one request; MINIMAX_H3_LOWRES_STEPS = the forwards
TWO_PASS = {"MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_REFINE_STEPS": str(REFINE), "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_LOWRES_UPSCALER_TRACE")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1355", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale")  # fmt: skip
VARIANTS = ("old", "new", "snd", "reuse", "prof")
TIMED = ("_encode_request_prompt", "_encode_keyframes", "_encode_keyframes_host", "_denoise_lowres", "_lowres_stage", "_denoise", "_learned_upscale",
         "_refine_noise", "_denoise_refine", "_decode_audio", "_decode_video")  # fmt: skip


def served_env(c):
    env = {}
    if c["kind"] in ("first+last", "reference"):  # serving sets no per-request switch for an ErosMax stream clip or reference job
        return env
    cells, cell = SERVED_DENSE.get(MODEL, {}), (c["kind"], c["forwards"])
    if cell in cells and (cells[cell] is None or c["dur"] > cells[cell]):
        env["H3_SOL_DENSE_JOB"] = "1"
    return env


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


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def clip_of(token):
    # task 1249: f<small forwards>r<full forwards> names a split of the two-pass arm (r2 or r3; no r = the card's 3)
    m = re.fullmatch(r"(ex4|ex1)(s|fl)-10-f(2|3|4|6|8)(?:r(1|2|3))?-(eu|2p|2e|d|s1|s2|s3)-s(\d+)(-w|-b|-wb)?(?:\.(old|new|snd|reuse|prof)(\d))?", token)
    assert m, f"bad plan token {token}"
    case, shape, forwards, arm, seed = m.group(1), m.group(2), int(m.group(3)), m.group(5), int(m.group(6))
    refine = int(m.group(4) or REFINE)
    assert arm in ("2p", "2e") or not m.group(4), f"{token}: a refine count goes with the two-pass arm only"
    assert arm in ("2p", "2e") or (arm in SOL_ARMS) == (LABEL == "sol"), f"{token}: arm {arm} does not run under label {LABEL}"
    fr = os.environ["T1355_FRAMES"]  # follow-up cells: the pictures of the token's case
    assert (shape == "r") == REF, f"{token}: a reference clip runs under a ...ref label only"
    files = {
        "s": {"image": f"{fr}/{case}-first.png"},
        "fl": {"image": f"{fr}/{case}-first.png", "last_image": f"{fr}/{case}-last.png"},
        "r": {"reference": os.environ.get("T1355_REFPIC")},
    }[shape]
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "shape": shape, "dur": 10,
            "kind": {"s": "image", "fl": "first+last", "r": "reference"}[shape], "frames": policy.get_num_frames(10),
            "forwards": forwards, "refine": refine, "arm": arm, "seed": seed, "files": files, "warmup": m.group(7) in ("-w", "-wb"), "repeat": m.group(7) in ("-b", "-wb"),
            "variant": m.group(8) or "new", "block": int(m.group(9) or 0)}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1355(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1355_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            if k != "reference":
                with Image.open(f) as im:
                    assert im.size == (WIDTH, HEIGHT), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert LABEL in ("srv", "sol", "land"), LABEL  # land: the load of srv on the landing head 23ef9097eb55
    assert os.environ.get("H3_SOL_ATTN") == ("1" if LABEL == "sol" else "0"), "srv: serving's H3_SOL_ATTN=0; sol: H3_SOL_ATTN=1"
    assert ("H3_VAE_TILE_OVERLAP" in os.environ) == (LABEL == "sol"), "the decode overlap is set under label sol only"
    assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1355_", "TT_DIT_"))}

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
            raise RuntimeError(f"T1355 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1355 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    if REF:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            vae_output_type="yuv420", warmup=False)  # fmt: skip
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    else:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    assert pipeline._latent_upscaler is not None, "the learned latent upscaler was not built at load"
    try:
        preset = pipeline._sol_preset()
    except Exception as e:  # noqa: BLE001
        preset = "unread: " + repr(e)[:120]
    def _try(read):
        try:
            return read()
        except Exception as e:  # noqa: BLE001
            return "unread: " + repr(e)[:120]

    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "task": "ref2va" if REF else "t2va",
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "dit_weight_mode": _try(pipeline._dit_weight_mode), "trace_denoise": _try(lambda: pipeline.trace_denoise),
        "switches": switches, "load_keys": list(LOAD_KEYS),
        "requested_sol": _try(lambda: str(pipeline._requested_sol_schedule())),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sampler_lcm_default": _try(lambda: repr(dict(policy.SAMPLER_LCM_DEFAULT))[:400]),
        "lowres_defaults": _try(lambda: [[str(k[0])[:12], *k[1:]] for k in pm.LOWRES_DEFAULTS]),
        "video_shift": _try(lambda: pipeline.video_shift), "audio_shift": _try(lambda: pipeline.audio_shift),
        "host": _host(), "applied": _applied(pipeline),
        "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })  # fmt: skip
    assert weights == getattr(policy, FILES[MODEL]), weights

    req, held, clock, draws, calls, first, waits = {}, {}, {"t0": 0.0}, [], [], {}, []
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    waits0 = {"sync": ttnn.synchronize_device, "trace": ttnn.execute_trace}
    refine0 = pipeline._refine_schedulers

    def refine():
        got = refine0()
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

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
        draws.append(threading.current_thread().name[:24])
        if clock.get("hash"):  # warm-up clips only: the hash costs time on the thread that draws
            req.setdefault("noise_sha256", []).append({
                "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
        return out

    def waited(kind):  # the host thread's time inside a trace replay call or a device sync: [kind, start, s, thread]
        fn = waits0[kind]

        def call(*a, **kw):
            t1 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                if len(waits) < 4000:
                    waits.append([kind, round(t1 - clock["t0"], 4), round(time.perf_counter() - t1, 5),
                                  threading.current_thread().name[:12]])  # fmt: skip

        return call

    def timed(attr):
        fn = getattr(pipeline, attr)

        def call(*a, **kw):
            t1 = time.perf_counter()
            try:
                return fn(*a, **kw)
            finally:
                calls.append([attr, round(t1 - clock["t0"], 4), round(time.perf_counter() - t1, 4),
                              threading.current_thread().name[:24]])  # fmt: skip

        setattr(pipeline, attr, call)
        return fn

    class Inline:  # .old: the refine noise is drawn on the request's thread, where the refine pass asks for it
        def __init__(self, *a, **kw):
            pass

        def submit(self, fn, *a, **kw):
            class Later:
                def result(_):
                    return fn(*a, **kw)

            return Later()

        def shutdown(self, *a, **kw):
            pass

    pool0, encode_clips0, profile0 = pm.ThreadPoolExecutor, type(vae).encode_clips, vae.profile

    def variant(v):
        os.environ.pop("MINIMAX_H3_LOWRES_UPSCALER_TRACE", None)
        if v == "old":  # the learned upscaler runs eager, as before commit a7c3172462d0
            os.environ["MINIMAX_H3_LOWRES_UPSCALER_TRACE"] = "0"
        vae.profile = True if v == "prof" else profile0
        if v == "snd":  # stays for every later clip: an untraced sound decode under a live trace raises
            pipeline.trace_audio = True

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
    ttnn.synchronize_device, ttnn.execute_trace = waited("sync"), waited("trace")
    pipeline._refine_schedulers = refine
    timed0 = {attr: timed(attr) for attr in TIMED if hasattr(pipeline, attr)}  # after the hooks above, so a call's time holds its hook's
    stopped, errors, ran = [], [], []

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
            return True
        return False

    def render(c):
        name, forwards = c["name"], c["forwards"]
        steps, marks, lines, stamped = [], {}, [], []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                steps.append(now)
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        def keep(m):
            text = m.record["message"]
            if any(k in text for k in KEEP):
                lines.append(text[:300])
                stamped.append([round(time.perf_counter() - clock["t0"], 3), text[:110]])

        sink = logger.add(keep, level="INFO")
        keys = {}
        for k, f in c["files"].items():
            img = Image.open(f).convert("RGB")
            if k == "reference":
                keys["references"] = [MiniMaxH3Reference(image=img)]
            else:
                keys[k] = img
        env = {**served_env(c), "MINIMAX_H3_SAMPLER": ARMS[c["arm"]], "MINIMAX_H3_PROMPT_REUSE": "0"}
        if c["variant"] == "reuse":
            del env["MINIMAX_H3_PROMPT_REUSE"]
        if c["arm"] in SOL_ARMS:
            n = SOL_ARMS[c["arm"]]
            env.update({"H3_SOL_DENSE_JOB": "1"} if n is None else {"H3_SOL_DENSE_STEPS_JOB": str(n)})
        two = c["arm"] in ("2p", "2e")
        if two:
            env.update(TWO_PASS, MINIMAX_H3_LOWRES_STEPS=str(forwards), MINIMAX_H3_REFINE_STEPS=str(c["refine"]))
        ran_forwards = forwards + (c["refine"] if two else 0)
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        asked = forwards + 1
        req.clear()
        held.clear()
        draws.clear()
        calls.clear()
        waits.clear()
        variant(c["variant"])
        clock["hash"] = c["warmup"]
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=HEIGHT, width=WIDTH, **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first_flags = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = {"image": ("first",), "first+last": ("first", "last"), "reference": ()}[c["kind"]]
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "sampler": ARMS[c["arm"]], "request_env": env,
            "warmup": c["warmup"], "timed": not c["warmup"], "repeat": c["repeat"], "refine_forwards": c["refine"] if two else 0,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [WIDTH, HEIGHT], "frames": c["frames"], "pictures": c["files"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "lowres_forwards": int(low.group(1)) if low else 0, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "dense_flags": flags[-ran_forwards:], "first_stage_flags": first_flags[-ran_forwards:],
            "step_cache_default": step_cache_default,
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "program_cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
            **req, "num_inference_steps": asked, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
            "variant": c["variant"], "block": c["block"], "calls": list(calls), "waits": list(waits), "stamped": stamped[:60],
            "step_end_s": [round(x - t, 3) for x in steps], "noise_draws": list(draws),
            "trace_audio": bool(pipeline.trace_audio), "vae_profile": bool(vae.profile), "host_end": _host(),
        }  # fmt: skip
        warnings = []
        if len(steps) != ran_forwards:
            warnings.append(f"{len(steps)} forwards ran, {ran_forwards} asked")
        if two and (not low or int(low.group(1)) != forwards or not any("learned latent upscale" in x for x in lines)
                    or not any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(draws) != (2 if two else 1):
            warnings.append(f"{len(draws)} noise draws")
        if (ARMS[c["arm"]] == "lcm") != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
        if c["arm"] in SOL_ARMS:
            n = SOL_ARMS[c["arm"]]
            want = [True] * forwards if n is None else [i < n for i in range(forwards)]
            if rec["dense_flags"] != want:
                warnings.append(f"dense flags {rec['dense_flags']} are not the arm's {want}")
        elif LABEL == "sol" and not all(rec["dense_flags"]):  # under label srv no schedule is loaded: every flag is False
            warnings.append(f"a sparse forward in a dense arm: {rec['dense_flags']}")
        if any("ignored" in x for x in lines):
            warnings.append("a request switch was ignored: " + next(x for x in lines if "ignored" in x)[:160])
        rec["warnings"] = warnings
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            try:
                rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
                rec["latent_shape"] = list(rows.shape)
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = np.ascontiguousarray(out.audio[0].detach().cpu().float().numpy())
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["audio_shape"] = list(wave.shape)
        # the proof that a variant changes nothing: against the first clip of the same arm, split and seed
        key = (c["arm"], forwards, c["refine"] if two else 0, c["seed"])
        base = first.get(key)
        if base is None:
            first[key] = {"name": name, "crc32": rec["crc32"], "latent": rec.get("latent_sha256"),
                          "frames": np.array(frames, copy=True), "wave": wave.copy()}  # fmt: skip
        else:
            same = {"first": base["name"], "frames": rec["crc32"] == base["crc32"],
                    "latent": rec.get("latent_sha256") == base["latent"], "sound": bool(np.array_equal(wave, base["wave"]))}  # fmt: skip
            if not same["sound"] and wave.shape == base["wave"].shape:
                d = wave.astype(np.float64) - base["wave"]
                same["sound_max_abs_diff"] = float(np.abs(d).max())
                same["sound_snr_db"] = round(float(10 * np.log10((base["wave"].astype(np.float64) ** 2).mean() / max((d**2).mean(), 1e-30))), 1)
            if not same["frames"] and frames.shape == base["frames"].shape:
                d = frames.astype(np.int16) - base["frames"]
                mse = float((d.astype(np.float32) ** 2).mean())
                same["frames_max_abs_diff"] = int(np.abs(d).max())
                same["frames_psnr_db"] = round(float(10 * np.log10(255.0**2 / max(mse, 1e-12))), 2)
            rec["same_as_first"] = same
            if not (same["frames"] and same["latent"] and same["sound"]):
                warnings.append(f"not the output of {base['name']}: {same}")
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1355 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    compiled = set()
    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            # a split changes no tensor shape, only the count of forwards; the sparse arms share one trace
            shape = (c["shape"], "sparse" if SOL_ARMS.get(c["arm"]) else "2p" if c["arm"] == "2e" else c["arm"])
            if c["arm"] in ("2p", "2e"):  # low-res forwards, the upscaler, the refine forwards; two new shapes when cold
                need = 20.0 + c["forwards"] * 1.0 + c["refine"] * 2.5 + (0.0 if shape in compiled else 110.0)
            else:
                need = 16.0 + c["forwards"] * 2.5 + (0.0 if shape in compiled else 110.0 if shape[1] == "sparse" else 45.0)
            if out_of_time(name, need):
                break
            try:
                render(c)
                ran.append(name)
            except Exception as e:  # noqa: BLE001  the next clip still runs: a refused two-pass clip is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1355 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                if len(errors) >= 3:
                    break
            compiled.add(shape)
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        for attr, fn in timed0.items():
            setattr(pipeline, attr, fn)
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        ttnn.synchronize_device, ttnn.execute_trace = waits0["sync"], waits0["trace"]
        pipeline._refine_schedulers = refine0
        variant("new")
    # an optional clip the clock cut is not worth one more job (the task's cap is 4 jobs): only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1355 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
