# READY1386C
"""Task #1392, step 1c of task #1386 (order o497): seed 44's wall-sign swap on served Mystic, text-only prompt.
A names-changed copy of task #1380's drive_t1380b.py (tree 17a93d75a765) with two token tails and one kept file:
  -h  MINIMAX_H3_FIRST_LATENT_HOLD=1 on the request (the start picture held at latent 1 too)
  -e  the small pass steps with Euler; the hand-off hook sets MINIMAX_H3_SAMPLER=lcm, so the refine steps with LCM
      (the tree reads the sampler at each denoise call; task 1352's arm 2m)
and <name>.small.npy, the small pass's final rows at the hand-off. Label mys1c = v1tm025 as served. No code change
in the tree: existing request keys and this driver's hooks only.

From the copied driver:

One model load per job, then the plan's clips: 10 s (243 frames) at 1344x768 from case ex4's start picture, the
two-pass recipe as served (8 small LCM forwards at 896x512, the learned latent upscale, 3 LCM refine forwards), called
with the text, image= and num_inference_steps = 9 (8 forwards). Labels (run1380.sh sets the load switches):
  srv   the low-step ErosMax file v1t with serving's matmul settings (QKV hifi2, AGMM balanced, FF_UP lofi, SDPA lofi),
        H3_SOL_ATTN=0 and the upscaler built at load
  full  the same file with every matmul switch at full fidelity (hifi4, AGMM accurate, the VAE decoder at HiFi4)
A plan token is ex4-10-<arm>-s<seed>. Arms (request switches are set per clip and removed after it):
  tree  the tree's own start-frame request: the picture goes into the prompt (flavor fl2va) and in as a VAE keyframe
  text  the card's request: a text-only prompt (flavor t2va, no picture), the picture as a VAE keyframe alone. The tree
        has no request key for it, so this driver replaces the pipeline's _encode_request_prompt for the clip.
MINIMAX_H3_PROMPT_REUSE=0 on every request: each clip pays its own prompt encode.
Equal noise: per clip the record holds the sha256 of each noise draw (the request's keyframe, video and audio rows at
the seed, the refine draw), of the low-res noise rows and hand-off noise, and of the LCM generator's state before each
step, so two arms of a seed are compared draw by draw. The keyframe encode's rows are hashed beside them.
The first clip of a process and of an arm is its timing warm-up (kept and measured for quality, marked untimed).
Kept per clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json.
A structure copy of task 1315's drive_t1315.py.

drive_t1386c.py (coordinator's additions of 19:05 and 19:20 PST 12-05): the same pair (tree request against text-only
prompt, same noise) on the other served shapes. Labels: mys = served Mystic (file v1tm025), ero = the low-step ErosMax
file v1t, both with serving's matmul settings. A plan token is ex4<s|fl>-10-<recipe>-<arm>-s<seed>:
  s   start picture; fl  first+last frame (the stream clip: image= and last_image=)
  f8r3l  two passes 8 small + 3 full, LCM (called with 9)      f4r3l  two passes 4 small + 3 full, LCM (called with 5)
  f4e    one pass, 4 Euler forwards, the stream as served (5)  f3r1e  3 small + 1 full, Euler (called with 4)
Mystic start-picture requests carry H3_SOL_DENSE_JOB=1 as serving sends it.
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
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1386C_ROOT"])
DEADLINE = float(os.environ["T1386C_DEADLINE"])
LABEL = os.environ.get("T1386C_LABEL", "srv")
JOB = os.environ.get("T1386C_JOB", "")
PLAN = [t for t in os.environ.get("T1386C_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1386C_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1386C_LOAD_KEYS", "").split())
MODEL = {"mys1c": "v1tm025"}[LABEL]
PDD = False
REFINE = 3
TWO_PASS = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_LOWRES_SCALE": "2/3",
            "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_REFINE_STEPS": str(REFINE),
            "MINIMAX_H3_PROMPT_REUSE": "0"}  # fmt: skip
ARMS = ("tree", "text")
# recipe: (small or only forwards, refine forwards, sampler)
RECIPES = {"f8r3l": (8, 3, "lcm"), "f4r3l": (4, 3, "lcm"), "f4e": (4, 0, "euler"), "f3r1e": (3, 1, "euler")}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("MINIMAX_H3_FIRST_LATENT_HOLD", "H3_SOL_DENSE_JOB", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS",
                "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_PROMPT_REUSE")  # fmt: skip
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1386C", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale")  # fmt: skip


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


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def clip_of(token):
    m = re.fullmatch(r"(ex4)(s|fl)-10-(%s)-(%s)-s(\d+)(-h|-e)?" % ("|".join(RECIPES), "|".join(ARMS)), token)
    assert m, f"bad plan token {token}"
    case, shape, recipe, arm, seed = m.group(1), m.group(2), m.group(3), m.group(4), int(m.group(5))
    forwards, refine, sampler = RECIPES[recipe]
    tail = (m.group(6) or "")[1:]
    assert not tail or (refine and sampler == "lcm"), f"tail -{tail} needs a two-pass LCM recipe: {token}"
    env = {"MINIMAX_H3_SAMPLER": sampler, "MINIMAX_H3_PROMPT_REUSE": "0"}
    if refine:
        env.update({"MINIMAX_H3_LOWRES_STEPS": str(forwards), "MINIMAX_H3_LOWRES_SCALE": "2/3",
                    "MINIMAX_H3_LOWRES_UPSCALE": "learned", "MINIMAX_H3_REFINE_STEPS": str(refine)})  # fmt: skip
    if MODEL == "v1tm025" and shape == "s":  # serving's per-request key for a Mystic start-picture job
        env["H3_SOL_DENSE_JOB"] = "1"
    if tail == "h":
        env["MINIMAX_H3_FIRST_LATENT_HOLD"] = "1"
    if tail == "e":  # the small pass only: the hand-off hook sets lcm again for the refine
        env["MINIMAX_H3_SAMPLER"] = "euler"
    fr = os.environ["T1386C_FRAMES"]
    files = {"image": f"{fr}/{case}-first.png"}
    if shape == "fl":
        files["last_image"] = f"{fr}/{case}-last.png"
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "dur": 10, "shape": shape, "recipe": recipe,
            "kind": "start picture" if shape == "s" else "first+last", "sampler": sampler, "two": bool(refine),
            "frames": policy.get_num_frames(10), "forwards": forwards, "env": env, "ran": forwards + refine,
            "draws": 2 if refine else 1, "node": None, "arm": arm, "seed": seed, "warm": f"{shape}-{recipe}-{arm}-{tail}",
            "files": files, "tail": tail, "refine": refine}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1386c(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1386C_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            with Image.open(f) as im:
                assert im.size == (WIDTH, HEIGHT), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    two_pass = any(c["two"] for c, _ in clips)
    if two_pass:
        assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1386C_", "TT_DIT_"))}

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
            raise RuntimeError(f"T1386C the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1386C transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    if two_pass:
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
        "kind": "load", "load_s": load_s, "weights": weights, "task": "t2va", "commit": os.environ.get("T1386C_COMMIT"),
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
        "pdd": _try(lambda: {
            "pdd_steps": int(pipeline._pdd["contract"]["pdd_steps"]),
            "pdd_step_indices": [int(i) for i in pipeline._pdd["contract"].get("pdd_step_indices", [])],
            "grid_max_t": pipeline._pdd["contract"].get("grid_max_t"),
            "shifts": {k: float(v) for k, v in pipeline._pdd["shifts"].items()}}) if PDD else None,
    })  # fmt: skip
    assert weights == {"v1t": policy.EROS_MAX_V1_TURBO, "v1tm025": policy.EROS_MAX_V1_TURBO_MYSTIC_025}[MODEL], weights
    applied = _applied(pipeline)
    want = {"ff1_fidelity": "LoFi", "qkv_fidelity": "HiFi2", "sdpa_fidelity": "LoFi"}
    wrong = {k: applied.get(k) for k, v in want.items() if v.lower() not in str(applied.get(k)).lower()}
    _append("setup.jsonl", {"kind": "matmul check", "want": want, "applied": applied, "wrong": wrong})
    assert not wrong, f"T1386C label {LABEL}: the first block's matmul settings are not the label's: {wrong}"

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0, denoise_refine0 = pipeline._refine_schedulers, pipeline._denoise_refine
    low_noise0, handoff0, lcm0 = pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step
    encode_keyframes0, prompt0 = pipeline._encode_keyframes, pipeline._encode_request_prompt
    state, lock = {"node": None, "arm": None}, threading.Lock()

    def refine():
        node = state["node"]
        if node is None:
            got = refine0()
        else:  # the tree has no refine pass for a PDD file: one forward from this node of the file's grid to clean
            contract = pipeline._pdd["contract"]
            grid = int(contract["pdd_steps"])
            got = (pm.MiniMaxH3Scheduler(shift=pipeline.video_shift), pm.MiniMaxH3Scheduler(shift=pipeline.audio_shift))
            for modality, sched in zip(("video", "audio"), got):
                nodes, _ = comfy_h3.pdd_plan(contract, [node, grid], pipeline._pdd["shifts"][modality])
                sched.set_timesteps(sigmas=nodes.to(torch.float32))
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

    def denoise_refine(*args, **kw):
        node = state["node"]
        if node is not None:  # the fused head of grid intervals [node, grid) for the one refine forward
            grid = int(pipeline._pdd["contract"]["pdd_steps"])
            pipeline._pdd_active = ({"video": [node, grid], "audio": [node, grid]}, pipeline._pdd_active[1])
            req["refine_pdd_nodes"] = [node, grid]
        return denoise_refine0(*args, **kw)

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def _h(x):  # sha256 of a tensor's values (fp32), or of each of a list's
        if x is None:
            return None
        if isinstance(x, (list, tuple)):
            return [_h(y) for y in x]
        return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()

    def draw(generator, **kw):  # the refine draw runs on a host thread beside the first pass
        out = draw0(generator, **kw)
        entry = {"draw": "request" if len(kw.get("condition_latent_shapes", ())) else "refine",
                 "keyframe": _h(out[0]), "video": _h(out[1]), "audio": _h(out[2]),
                 "video_shape": list(out[1].shape), "audio_shape": list(out[2].shape)}  # fmt: skip
        with lock:
            req.setdefault("noise_sha256", []).append(entry)
        return out

    def low_noise(rows, *args, **kw):
        out = low_noise0(rows, *args, **kw)
        with lock:
            req.setdefault("lowres_noise_sha256", []).append({"in": _h(rows), "out": _h(out), "shape": list(out.shape)})
        return out

    def handoff(lowres_rows, noise_rows, sigma, *args, **kw):
        out = handoff0(lowres_rows, noise_rows, sigma, *args, **kw)
        small = lowres_rows.detach().float().cpu().numpy()
        if state.get("name"):
            np.save(ROOT / f"{state['name']}.small.npy", small)
        with lock:
            req.setdefault("handoff", []).append({"noise": _h(noise_rows), "sigma": round(float(sigma), 6),
                                                  "rows_in": _h(lowres_rows), "rows_out": _h(out),
                                                  "small_shape": list(small.shape)})  # fmt: skip
            if state.get("tail") == "e":  # the sampler is read at each denoise call: the refine steps with LCM
                os.environ["MINIMAX_H3_SAMPLER"] = "lcm"
                req["refine_sampler_env"] = "lcm"
        return out

    def lcm(self, i, sample, model_output, generator):  # the generator's state before the step: what it will draw
        entry = {"i": int(i), "sigma": round(float(self.sigmas[i]), 6), "shape": list(sample.shape),
                 "generator": hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()}  # fmt: skip
        with lock:
            req.setdefault("lcm_steps", []).append(entry)
        return lcm0(self, i, sample, model_output, generator)

    def encode_keyframes(vae_, keyframes):
        t1 = time.perf_counter()
        out = encode_keyframes0(vae_, keyframes)
        with lock:
            req.setdefault("keyframe_encode", []).append({
                "pictures": [list(k.size) if hasattr(k, "size") and not callable(k.size) else None for k in keyframes],
                "rows": _h(out), "shape": list(out.shape), "s": round(time.perf_counter() - t1, 3)})  # fmt: skip
        return out

    def prompt_hook(flavor, prompt_, keyframes):
        # arm text is the card's workflow: text-only conditioning, the picture goes in as a VAE keyframe alone
        text_only = state["arm"] == "text"
        t1 = time.perf_counter()
        out = prompt0("t2va", prompt_, []) if text_only else prompt0(flavor, prompt_, keyframes)
        entry = {"asked": flavor, "ran": "t2va (text only)" if text_only else flavor, "pictures_in_prompt":
                 0 if text_only else len(keyframes), "s": round(time.perf_counter() - t1, 3)}  # fmt: skip
        try:
            entry["rows"] = int(out[1].shape[0])
            entry["tags"] = {str(int(k)): int(v) for k, v in zip(*torch.unique(out[1].detach().cpu(), return_counts=True))}
        except Exception as e:  # noqa: BLE001
            entry["unread"] = type(e).__name__
        with lock:
            req.setdefault("prompt", []).append(entry)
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
    pipeline._refine_schedulers, pipeline._denoise_refine = refine, denoise_refine
    pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step = low_noise, handoff, lcm
    pipeline._encode_keyframes, pipeline._encode_request_prompt = encode_keyframes, prompt_hook
    stopped, errors, ran, warmed, failed_arms = [], [], [], {}, set()

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
            return True
        return False

    def render(c):
        name, forwards = c["name"], c["forwards"]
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
            level="INFO")  # fmt: skip
        keys, notes = {}, {}
        for k, f in c["files"].items():
            notes[k] = {"from": Path(f).name, "sha256": _sha(f),
                        "why": "case ex4's first.jpg of the chat's mode_matrix_inputs, fitted to 1344x768 by task 1315"}  # fmt: skip
            keys[k] = Image.open(f).convert("RGB")
        env = dict(c["env"])
        two, ran_forwards = c["two"], c["ran"]
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        state["node"], state["arm"] = c["node"], c["arm"]
        state["name"], state["tail"] = name, c["tail"]
        asked = forwards + 1
        req.clear()
        held.clear()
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
            state["node"], state["arm"] = None, None
            state["name"], state["tail"] = None, ""
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = ("first",) if c["shape"] == "s" else ("first", "last")
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "request_env": env, "shape": c["shape"],
            "recipe": c["recipe"], "model": MODEL,
            "sampler": env.get("MINIMAX_H3_SAMPLER", "euler (no sampler key)"), "ran_forwards": ran_forwards,
            "timed": bool(ran) and warmed.get(c["warm"], 0) > 0, "refine_forwards": ran_forwards - forwards,
            "pdd_refine_node": c["node"], "first_clip_of_process": not ran,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [WIDTH, HEIGHT], "frames": c["frames"], "pictures": c["files"], "picture_notes": notes,
            "arm_renders_before_in_process": warmed.get(c["warm"], 0),
            "prompt_encode": "reused" if any("prompt encode reused" in x for x in lines) else "paid",
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "lowres_forwards": int(low.group(1)) if low else 0, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "dense_flags": flags[-ran_forwards:], "first_stage_flags": first[-ran_forwards:],
            "step_cache_default": step_cache_default,
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "program_cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
            **req, "num_inference_steps": asked, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }  # fmt: skip
        warnings = []
        if len(steps) != ran_forwards:
            warnings.append(f"{len(steps)} forwards ran, {ran_forwards} asked")
        if two and (not low or int(low.group(1)) != forwards or not any("learned latent upscale" in x for x in lines)
                    or not any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != c["draws"]:
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        got = req.get("prompt", [])
        if len(got) != 1 or got[0]["ran"] != ("t2va (text only)" if c["arm"] == "text" else "fl2va"):
            warnings.append(f"the prompt encode is not the arm's: {got}")
        n_lcm = len(req.get("lcm_steps", []))
        if c["tail"] == "e":  # Euler small pass, LCM refine: LCM steps only in the refine
            if not (c["refine"] - 1 <= n_lcm <= c["refine"]) or req.get("refine_sampler_env") != "lcm":
                warnings.append(f"mixed arm: {n_lcm} LCM steps recorded, refine sampler {req.get('refine_sampler_env')}")
        elif c["sampler"] == "lcm" and n_lcm < ran_forwards - 2:
            warnings.append(f"{n_lcm} LCM steps recorded")
        if c["sampler"] != "lcm" and req.get("lcm_steps"):
            warnings.append(f"{n_lcm} LCM steps ran in an Euler clip")
        if (c["tail"] == "h") != any("first_hold" in x for x in lines):
            warnings.append("the log's anchors line does not match the arm's hold")
        rec["tail"] = c["tail"]
        if (c["sampler"] == "lcm") != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
        if ran_forwards > forwards and not any("refine pass" in x for x in lines):
            warnings.append("no refine pass line in the log")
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
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1386C kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    skipped = []

    def need_of(c):  # warm forwards about 2 s each; a process's first clip, an arm's first clip and new shapes cost more
        cold = 0.0 if ran or errors else 45.0 + 70.0  # the process's first clip: two sizes, traces, the upscaler
        if (ran or errors) and not any(k.startswith(f"{c['shape']}-{c['recipe']}-") and k.endswith(f"-{c['tail']}") for k in warmed):
            cold = 60.0  # a recipe's first clip in a warm process: its traces and programs
        return 16.0 + c["ran"] * 2.5 + cold

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists() or (ROOT / f"{name}.error").exists():
                continue
            if c["warm"] in failed_arms:
                skipped.append(f"{name}: arm {c['warm']} failed on an earlier clip of this job")
                (ROOT / f"{name}.error").write_text(skipped[-1] + "\n")
                continue
            if out_of_time(name, need_of(c)):
                break
            try:
                render(c)
                ran.append(name)
                warmed[c["warm"]] = warmed.get(c["warm"], 0) + 1
            except Exception as e:  # noqa: BLE001  the next arm still runs: a refused arm is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1386C clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                failed_arms.add(c["warm"])
                if len(errors) >= 3:
                    break
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers, pipeline._denoise_refine = refine0, denoise_refine0
        pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step = low_noise0, handoff0, lcm0
        pipeline._encode_keyframes, pipeline._encode_request_prompt = encode_keyframes0, prompt0
    # an optional clip the clock cut is not worth one more job: only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "skipped": skipped, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1386C end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
