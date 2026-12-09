# READY1552
"""Task #1552: ErosMax two-pass start-picture clips at the other served lengths and sizes, each seed twice from
the same noise: as served, and with the colour trim switched off for that request.

One model load of the low-step ErosMax file (label v1t), then the plan's clips from the ex4 start picture,
cover-cropped to the clip's size as serving does it (prep1552.sh stages the pictures). A plan token is
ex4s-<seconds>-<width>x<height>-f<forwards>-<arm>-s<seed>[-w]:
  arm 2p   as served, the card's two-pass recipe as one request: MINIMAX_H3_SAMPLER=lcm,
           MINIMAX_H3_LOWRES_STEPS=<forwards>, MINIMAX_H3_LOWRES_SCALE=2/3, MINIMAX_H3_LOWRES_UPSCALE=learned,
           MINIMAX_H3_REFINE_STEPS=3 at the default denoise, MINIMAX_H3_PROMPT_KEYFRAMES=0 (serving sends it);
           num_inference_steps = <forwards> + 1. <forwards> + 3 forwards. Both colour keys are unset: the tree
           decides (policy.CHROMA_RAMP_TRIM lists the jobs it trims).
  arm 2o   arm 2p with MINIMAX_H3_CHROMA_RAMP_TRIM=0 for that request: the clip as decoded. Same seed, same noise.
  arm eu   one pass, MINIMAX_H3_SAMPLER=euler, <forwards> forwards at full size (task 1253's arm; in no plan here).
  arm fb   the two-pass keys at a shape the recipe cannot run (task 1253's arm; in no plan here).
  -w       the warm-up render of a shape (kept, marked untimed). A warm-up kept by an earlier job does not warm
           this process: it is rendered again while a timed clip of its shape is still to render, and passed over
           once none is.
MINIMAX_H3_CHROMA_RAMP_TRIM, MINIMAX_H3_CHROMA_PICTURE_REF and every other key of REQUEST_KEYS must be unset at
load and are removed before and after every clip.
Kept per clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json (start-noise sha256 of
every draw, sigmas, time per step, sections, decode profile, the low-res, upscaler and refine lines of the log,
the 'chroma ramp trim' lines as chroma_log, what the tree's decode hook did as chroma_trim, the tree's commit).
A clip that raised leaves <name>.error and is not rendered again by a later job (remove the file to retry it);
the later clips of its shape are passed over with an .error file that says so.
A copy of task 1253's drive_t1253.py (names 1253 -> 1552) with: arm 2o; the request keys and log filters of task
1519's drive_t1519p.py (the current tree); the warm-up rule above, which run1318.sh had in bash; one compiled
shape for both two-pass arms; chroma_log, chroma_trim and commit in the record.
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
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1552_ROOT"])
DEADLINE = float(os.environ["T1552_DEADLINE"])
LABEL = os.environ.get("T1552_LABEL", "v1t")
JOB = os.environ.get("T1552_JOB", "")
PLAN = [t for t in os.environ.get("T1552_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1552_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1552_LOAD_KEYS", "").split())
REF = LABEL.endswith("ref")
MODEL = LABEL[:-3] if REF else LABEL
FILES = {"v1t": "EROS_MAX_V1_TURBO", "v1tm025": "EROS_MAX_V1_TURBO_MYSTIC_025"}
# serving's per-request H3_SOL_DENSE_JOB=1 cells (h3.py 875cd5289): (kind, forwards) -> over this many seconds (None: any)
SERVED_DENSE = {
    "v1t": {("text", 6): 6, ("text", 8): 6},
    "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6},
}
ARMS = {"eu": "euler", "2p": "lcm", "2o": "lcm", "fb": "lcm"}
TWO = ("2p", "2o")  # the two-pass arms: one request but for TRIM_OF, so the same compiled shapes
TRIM_OF = {"2o": "0"}  # MINIMAX_H3_CHROMA_RAMP_TRIM of an arm; no entry: unset, the tree decides
REFINE = 3
# task 1106's L1344 (task 1104's request): the card's recipe as one request; MINIMAX_H3_LOWRES_STEPS = the forwards
TWO_PASS = {
    "MINIMAX_H3_LOWRES_SCALE": "2/3",
    "MINIMAX_H3_REFINE_STEPS": str(REFINE),
    "MINIMAX_H3_LOWRES_UPSCALE": "learned",
}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
# task 1519's list (drive_t1519p.py): unset at load, removed before and after every clip
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_REFINE_COLOR",
                "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_LOWRES_KEYFRAME_CLEAN", "MINIMAX_H3_FIRST_LATENT_HOLD",
                "MINIMAX_H3_PROMPT_KEYFRAMES", "MINIMAX_H3_CHROMA_RAMP_TRIM", "MINIMAX_H3_CHROMA_PICTURE_REF")  # fmt: skip
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1552", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "does not run",
        "one pass", "chroma ramp trim")  # fmt: skip


def served_env(c):
    env = {}
    if c["kind"] in (
        "first+last",
        "reference",
    ):  # serving sets no per-request switch for an ErosMax stream clip or reference job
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
    return {
        k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))
    }


def _trim_state(held):
    """What the tree's decode hook did for the clip just rendered: None when the decode did not ask (the clip
    raised before it); installed False when the tree does not trim this job (not listed, or switched off);
    else whether it took the start picture's gain, the frames it saw, and per frame 0-8 whether it scaled the
    chroma (an empty list: the clip was left as decoded, with a line in chroma_log saying why)."""
    if "trim" not in held:
        return None
    trim = held["trim"]
    if trim is None:
        return {"installed": False}
    try:
        tables = trim._tables
        return {"installed": True, "picture": trim._picture is not None, "frames_seen": int(trim._seen),
                "scaled": None if tables is None else [t is not None for t in tables]}  # fmt: skip
    except Exception as e:  # noqa: BLE001
        return {"installed": True, "unread": repr(e)[:120]}


def clip_of(token):
    m = re.fullmatch(r"ex4s-(\d+)-(\d+)x(\d+)-f(4|6|8)-(eu|2p|2o|fb)-s(\d+)(-w)?", token)
    assert m and not REF, f"bad plan token {token}"
    dur, width, height, forwards, seed = (int(m.group(i)) for i in (1, 2, 3, 4, 6))
    files = {"image": f"{os.environ['T1552_FRAMES']}/ex4-first-{width}x{height}.png"}
    return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "shape": "s", "dur": dur, "width": width,
            "height": height, "kind": "image", "frames": policy.get_num_frames(dur), "forwards": forwards,
            "arm": m.group(5), "seed": seed, "files": files, "warmup": bool(m.group(7))}  # fmt: skip


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1552(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1552_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            if k != "reference":
                with Image.open(f) as im:
                    assert im.size == (c["width"], c["height"]), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {
        k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1552_", "TT_DIT_"))
    }

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if (
            not (sub.startswith("transformer") or sub.startswith("comfy_pruned"))
            or get0 is None
            or tt_model.is_loaded()
        ):
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(
                f"T1552 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1552 transformer weights " + json.dumps(entry))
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

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0 = pipeline._refine_schedulers
    frames0 = pipeline._decode_on_frames

    def decode_on_frames(*args, **kw):  # what the tree hands the decode: a ChromaRampTrim for a job it trims
        got = frames0(*args, **kw)
        held["trim"] = got if type(got).__name__ == "ChromaRampTrim" else None
        return got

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
        req.setdefault("noise_sha256", []).append({
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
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
    pipeline._refine_schedulers = refine
    pipeline._decode_on_frames = decode_on_frames
    stopped, errors, ran, passed_over = [], [], [], []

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
        keys = {}
        for k, f in c["files"].items():
            img = Image.open(f).convert("RGB")
            if k == "reference":
                keys["references"] = [MiniMaxH3Reference(image=img)]
            else:
                keys[k] = img
        env = {**served_env(c), "MINIMAX_H3_SAMPLER": ARMS[c["arm"]], "MINIMAX_H3_PROMPT_KEYFRAMES": "0"}
        two, sent = c["arm"] in TWO, c["arm"] in (*TWO, "fb")  # fb: the keys are sent, one pass is expected
        if sent:
            env.update(TWO_PASS, MINIMAX_H3_LOWRES_STEPS=str(forwards))
        if c["arm"] in TRIM_OF:
            env["MINIMAX_H3_CHROMA_RAMP_TRIM"] = TRIM_OF[c["arm"]]
        ran_forwards = forwards + (REFINE if two else 0)
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        asked = forwards + 1
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=c["height"], width=c["width"], **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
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
            "warmup": c["warmup"], "timed": not c["warmup"], "refine_forwards": REFINE if two else 0,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x or "low-res first stage" in x][:6],
            "size": [c["width"], c["height"]], "frames": c["frames"], "pictures": c["files"],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "lowres_forwards": int(low.group(1)) if low else 0, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "dense_flags": flags[-ran_forwards:], "first_stage_flags": first[-ran_forwards:],
            "step_cache_default": step_cache_default,
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "chroma_log": [x for x in lines if "chroma ramp trim" in x][:4],
            "chroma_trim": _trim_state(held), "commit": os.environ.get("T1552_COMMIT"),
            "shape_renders_before": c.get("before"),
            "program_cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
            **req, "num_inference_steps": asked, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }  # fmt: skip
        warnings = []
        if len(steps) != ran_forwards:
            warnings.append(f"{len(steps)} forwards ran, {ran_forwards} asked")
        if two and (
            not low
            or int(low.group(1)) != forwards
            or not any("learned latent upscale" in x for x in lines)
            or not any("refine pass" in x for x in lines)
        ):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if not c["warmup"] and not c.get("before"):
            warnings.append("no render of this shape ran before it in this process: its time is a cold one")
        if c["arm"] in TRIM_OF and (rec["chroma_trim"] or {}).get("installed"):
            warnings.append("the tree installed its colour trim in a clip that switched it off")
        if len(req.get("noise_sha256", [])) != (2 if two else 1):
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        if c["arm"] == "fb":
            said = [x for x in lines if "low-res first stage does not run" in x]
            if len(said) != 1 or any("learned latent upscale" in x or "refine pass" in x for x in lines):
                warnings.append(f"{len(said)} fallback lines, or an upscale or refine line beside it")
            rec["fallback_log"] = said[:3]
        if sent != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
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
        logger.info(
            f"T1552 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}"
        )

    compiled, bad = {}, set()  # compiled: shape -> its renders in this process; bad: shapes a clip of which raised

    def shape_of(c):  # the two-pass arms differ by a key the decode reads on the host: the same programs and traces
        return (c["dur"], c["width"], c["height"], c["forwards"], "two" if c["arm"] in TWO else c["arm"])

    def on_disk(c, *suffixes):
        return any((ROOT / f"{c['name']}{s}").exists() for s in suffixes)

    def need_of(c, cold=None):
        part, cold = c["dur"] / 10, (shape_of(c) not in compiled) if cold is None else cold
        if c["arm"] in TWO:  # low-res forwards, the upscaler, the refine forwards; two new shapes when cold
            return 20.0 + (c["forwards"] * 1.0 + REFINE * 2.5) * part + (70.0 if cold else 0.0)
        return 16.0 + c["forwards"] * 2.5 * part + (45.0 if cold else 0.0)

    try:
        for c, required in clips:
            name, shape = c["name"], shape_of(c)
            if c["warmup"]:
                # A warm-up an earlier job kept does not warm this process: it is rendered again while a timed clip
                # of its shape is still to render (and only with time for one such clip after it), else passed over.
                todo = [
                    k
                    for k, _ in clips
                    if not k["warmup"] and shape_of(k) == shape and not on_disk(k, ".json", ".error")
                ]
                if shape in compiled or shape in bad or not todo:
                    continue
                if out_of_time(name, need_of(c) + need_of(todo[0], cold=False)):
                    break
                for suffix in (".json", ".error"):
                    (ROOT / f"{name}{suffix}").unlink(missing_ok=True)
            else:
                if on_disk(
                    c, ".json", ".error"
                ):  # an .error is an answer too: remove the file to render the clip again
                    continue
                if shape in bad:
                    passed_over.append(f"{name}: passed over, an earlier clip of its shape raised in job {JOB}")
                    (ROOT / f"{name}.error").write_text(passed_over[-1] + "\n")
                    logger.error(f"T1552 clip {passed_over[-1]}")
                    continue
                if out_of_time(name, need_of(c)):
                    break
            c["before"] = compiled.get(shape, 0)
            try:
                render(c)
                ran.append(name)
            except Exception as e:  # noqa: BLE001  the next shape still runs: a refused two-pass clip is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1552 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                bad.add(shape)
                if len(errors) >= 3:
                    break
                continue
            compiled[shape] = compiled.get(shape, 0) + 1
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers = refine0
        pipeline._decode_on_frames = frames0
    # an optional clip the clock cut is not worth one more job: only the plan's timed clips count (a warm-up is
    # rendered for the clips after it, never for itself)
    missing = [c["name"] for c, needed in clips if needed and not c["warmup"] and not on_disk(c, ".json", ".error")]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "passed_over": passed_over,
                            "stopped": stopped, "missing": missing})  # fmt: skip
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(
        f"T1552 end: ran {ran}, errors {errors}, passed over {passed_over}, stopped {stopped}, missing {missing}"
    )
