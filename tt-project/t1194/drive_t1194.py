"""drive_t1194.py: task #1194's device twin of the CPU run of the authors' code, one model (label) in one blx04 job,
lossless frames out (run1194.sh starts it). Task #1160's driver (drive_t1160.py), changed for this run:
  - the clip is 39 frames (the CPU run's length) at 1344x768, hedgehog case ex4, start frame sent as image=, seed 44.
    The tree serves 107 to 362 frames and refuses the rest before any device work (policy.validate_num_frames): the
    driver lets this one length through, as the CPU run's --lift-min-duration does for the authors' code. Every
    record says so (length_guard).
  - the start noise is the CPU run's: the request's first draw is set beside the files ref1194.py saved
    (T1194_REF: noise-condition.pt, noise-video.pt, noise-audio.pt) and, where it differs, replaced by them. The
    record's noise.result says "equal" or "replaced by the reference's"; anything else is a warning (the rule: start
    noise differs = void).
Everything else is the landed head's default path: no switch is set, the load record and each clip's record name
what the tree turned on by itself (Sol schedule, low-resolution forwards, step cache, matmul fidelities).
Labels: hf = HyperFlow, 8 forwards; lx = LightX2V, 4 forwards (the adapter over the plain H3 transformer, read from
the weight cache as a hit, never converted or written). Plan tokens: ex4s-n39-f<forwards>-a-s<seed>.
"""
# READY1194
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
import torch
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1194_ROOT"])
DEADLINE = float(os.environ["T1194_DEADLINE"])
LABEL = os.environ.get("T1194_LABEL", "")
JOB = os.environ.get("T1194_JOB", "")
COMMIT = os.environ.get("T1194_COMMIT", "")  # the tree copy's commit, as run1194.sh checked it
PLAN = [x for x in os.environ.get("T1194_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1194_OPT", "").split(",") if x]
ADAPTER = os.environ.get("T1194_ADAPTER", "")
FRAME = os.environ.get("T1194_FRAME", "")
END = os.environ.get("T1194_END", "")
REF = Path(os.environ.get("T1194_REF", "/nonexistent"))  # the CPU run's folder (its start noise)
# label -> the adapter's video shift, audio shift, forwards, digest start
ADAPTERS = {"hf": (12.0, 3.0, 8, "9297f4505bfd"), "lx": (6.0, 3.0, 4, "97b775707bb5")}
MODEL = LABEL[:2]
# tt-metal main's start noise (task #1108, blx04 job 053, results.jsonl): (seconds, seed) -> video, audio
MAIN_NOISE = {(10, 44): {"video": "3cf73970d8b8d41b", "audio": "2661cf4b2d127018"}}
FRAMES = {124: 5, 243: 10}  # frames of a clip: its seconds as served (124 frames is the served 5 s clip)
# arm -> levels added to every RGB value of the start picture ("shadow": more in the dark, see start_picture)
LIFT = {"a": 0, "b": 0, "e": 0, "c": 2, "d": 2, "g": 1, "h": 1, "s": "shadow", "t": "shadow"}
CHAIN = {"b": "a", "d": "c", "h": "g", "t": "s"}  # arm -> the arm whose clip's last frame is its start picture

TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048)
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
SOL_KEYS = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
            "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
            "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_FIRST_LATENT_HOLD")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1194", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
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


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def last_frame_rgb(path):
    """The last stored frame of a kept clip as RGB uint8: the BT.601 limited-range inverse of its planar yuv420p frame
    (chroma planes resized bilinearly), rounded. Returns (rgb, frame index)."""
    size = HEIGHT * 3 // 2 * WIDTH
    m = np.memmap(path, np.uint8, "r")
    n = m.size // size
    assert n and m.size == n * size, f"{path}: {m.size} bytes is no whole number of {WIDTH}x{HEIGHT} yuv420p frames"
    f = np.array(m[(n - 1) * size:n * size]).reshape(HEIGHT * 3 // 2, WIDTH)
    q = HEIGHT // 4  # a chroma plane is HEIGHT/2 x WIDTH/2 bytes = HEIGHT/4 rows of the planar frame
    y = (f[:HEIGHT].astype(np.float32) - 16.0) * (255.0 / 219.0)
    u, v = ((np.asarray(Image.fromarray(f[HEIGHT + i * q:HEIGHT + (i + 1) * q].reshape(HEIGHT // 2, WIDTH // 2)).resize(
        (WIDTH, HEIGHT), Image.BILINEAR), np.float32) - 128.0) * (255.0 / 224.0) for i in (0, 1))
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), n - 1


def _applied(pipeline):
    """The matmul fidelities and all-gather matmul mode the first transformer block holds after the load (best effort;
    task 1143's reader)."""
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    for key, read in (
        ("agmm_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: b.use_fused_agmm),
        ("ff1_fidelity", lambda: b.ff1_compute_kernel_config.math_fidelity),
        ("ff1_pin_fidelity", lambda: next(iter(b._ff1_pins.values())).compute_kernel_config.math_fidelity if b._ff1_pins else None),
        ("qkv_fidelity", lambda: b.attn.qkv_compute_kernel_config.math_fidelity),
        ("sdpa_fidelity", lambda: b.attn.sdpa_matmul_fidelity),
    ):
        try:
            out[key] = str(read())[:80]
        except Exception as e:
            out[key] = f"unknown: {type(e).__name__}"
    return out


def _try(read):
    try:
        return read()
    except Exception as e:
        return f"unknown: {type(e).__name__}"


def clip_of(token):
    """ex4s-n39-f<forwards>-a-s<seed>: arm a only (tree defaults, no switch set); 39 frames, the CPU run's length."""
    m = re.fullmatch(r"ex4s-n(\d+)-f(\d+)-a-s(\d+)", token)
    assert m, f"plan token {token!r}"
    frames, forwards, seed = int(m.group(1)), int(m.group(2)), int(m.group(3))
    assert frames == 39 and policy.align_num_frames(frames) == frames, f"token {token}: this task's clips are 39 frames"
    assert forwards == ADAPTERS[MODEL][2], f"token {token}: {LABEL} runs {ADAPTERS[MODEL][2]} forwards"
    return {"name": f"{LABEL}-{token}", "token": token, "case": "ex4", "dur": None, "frames": frames,
            "forwards": forwards, "mode": "a", "seed": seed, "source": None}


def _sha16(t):
    return hashlib.sha256(t.detach().float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _same_noise(out, patch_size):
    """The start noise the CPU run of the authors' code saved (ref1194.py: conditioning noise, then video, then audio,
    from seed 44) beside the tree's own first draw; where they differ the CPU run's replaces it (drive_t1124.py)."""
    note = {"ref": str(REF)}
    try:
        cond, video, audio = out
        raw_v = torch.load(REF / "noise-video.pt", weights_only=True).float()
        ra = torch.load(REF / "noise-audio.pt", weights_only=True).float()
        rv = pm.patchify_video_latents(raw_v, patch_size)
        note["ref_files_sha256"] = {"video": _sha16(raw_v), "audio": _sha16(ra)}
        note["ref_rows_sha256"] = {"video": _sha16(rv), "audio": _sha16(ra)}
        note["shapes"] = {"video": [list(rv.shape), list(video.shape)], "audio": [list(ra.shape), list(audio.shape)]}
        parts = {"video": rv.shape == video.shape and bool(torch.equal(rv, video.float())),
                 "audio": ra.shape == audio.shape and bool(torch.equal(ra, audio.float()))}
        has_cond = isinstance(cond, torch.Tensor) and cond.numel() > 0
        if has_cond != (REF / "noise-condition.pt").exists():
            parts["condition"] = "one side has conditioning noise, the other has none"
        elif has_cond:
            raw_c = torch.load(REF / "noise-condition.pt", weights_only=True).float()
            note["ref_files_sha256"]["condition"] = _sha16(raw_c)
            rc = pm.patchify_video_latents(raw_c, patch_size) if raw_c.dim() == 5 else raw_c
            note["shapes"]["condition"] = [list(raw_c.shape), list(rc.shape), list(cond.shape)]
            parts["condition"] = rc.numel() == cond.numel() and bool(torch.equal(rc.reshape(cond.shape), cond.float()))
            if not parts["condition"] and rc.numel() == cond.numel():
                note["condition_same_values"] = bool(torch.equal(rc.flatten().sort().values, cond.float().flatten().sort().values))
                cond = rc.reshape(cond.shape).to(cond.dtype)
                parts["condition"] = "replaced"
        note["parts"] = parts
        if all(v is True for v in parts.values()):
            return out, note | {"result": "equal"}
        if rv.shape == video.shape and ra.shape == audio.shape and parts.get("condition", True) in (True, "replaced"):
            return (cond, rv.to(video.dtype), ra.to(audio.dtype)), note | {"result": "replaced by the reference's"}
        return out, note | {"result": "other noise: the reference's does not fit the tree's shapes"}
    except Exception as e:  # the clip still renders; the record says its start noise is not the reference's
        return out, note | {"result": f"other noise: {type(e).__name__}: {e}"[:300]}


def start_picture(c):
    """The arm's start picture as RGB uint8 (HEIGHT, WIDTH, 3), and where it came from."""
    if c["source"]:
        rgb, index = last_frame_rgb(ROOT / f"{c['source']}.yuv")
        origin = {"chained_from": c["source"], "frame": index}
    else:
        with Image.open(FRAME) as im:
            rgb = np.asarray(im.convert("RGB"))
        origin = {"file": FRAME}
    lift = LIFT[c["mode"]]
    if lift == "shadow":
        y = rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
        add = np.clip(np.rint(3.1 - 0.0115 * y), 0, None).astype(np.int16)[..., None]
        origin["lift_levels"] = {str(k): int((add == k).sum()) for k in np.unique(add)}
        rgb = np.clip(rgb.astype(np.int16) + add, 0, 255).astype(np.uint8)
    elif lift:
        rgb = np.clip(rgb.astype(np.int16) + lift, 0, 255).astype(np.uint8)
    return rgb, {**origin, "lift": lift}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1194(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1194_CASES"]))
    assert MODEL in ADAPTERS and ADAPTER, (LABEL, ADAPTER)
    for k in (*SOL_KEYS, "H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH"):
        assert k not in os.environ, f"{k}={os.environ[k]!r}: the job runs the tree's defaults, every such switch unset"
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "empty plan"
    with Image.open(FRAME) as im:
        assert im.size == (WIDTH, HEIGHT), f"{FRAME}: {im.size}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1194_", "TT_DIT_"))}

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
            raise RuntimeError(f"T1194 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1194 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
        vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER,
        lora_path=ADAPTER, lora_strength=1.0, video_shift=ADAPTERS[MODEL][0], audio_shift=ADAPTERS[MODEL][1])
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "transformer_file": str(getattr(pipeline, "transformer_file", None)),
        "adapter": ADAPTER, "transformer_cache": cached or None,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
        "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()}, "sol_default_on_text": dict(getattr(policy, "SOL_DEFAULT_ON_TEXT", {})),
        "lowres_defaults": [[str(k[0])[:12], *k[1:], *v] for k, v in pm.LOWRES_DEFAULTS.items()],
        "keyframe_noise_aug": str(getattr(pm, "MINIMAX_H3_KEYFRAME_NOISE_AUG", None)),
        "keyframe_encode_seed": str(getattr(pm, "MINIMAX_H3_KEYFRAME_ENCODE_SEED", None)),
        "vae_encoder_dtype": str(vae.dtype),
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
        "applied": _applied(pipeline), "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())), "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })
    logger.info(f"T1194 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}")
    assert str(weights).startswith(ADAPTERS[MODEL][3]) and pipeline.transformer_file is None, (weights, pipeline.transformer_file)
    assert (getattr(pipeline, "hyperflow", None) is not None) == (MODEL == "hf"), LABEL
    assert preset == {"hf": "hyperflow", "lx": "lightx2v"}[MODEL], preset
    assert vae.dtype == ttnn.float32, f"the VAE encoder is {vae.dtype}, not float32: this is not the landed default"
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0, encode0 = pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes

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
        req["draws"] = req.get("draws", 0) + 1
        if req["draws"] == 1:  # the request's first draw is its start noise
            req["tree_noise_sha256"] = {"video": _sha16(out[1]), "audio": _sha16(out[2])}
            out, req["noise"] = _same_noise(out, kw["patch_size"])
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def encode(*args, **kw):  # the start-frame encode: what went in (the prepared picture) and the rows that came out
        out = encode0(*args, **kw)
        try:
            keyframes = kw["keyframes"] if "keyframes" in kw else args[-1]
            held["keyframes"] = [np.asarray(k.convert("RGB") if hasattr(k, "convert") else k).copy() for k in keyframes]
            held["encoded"] = out.detach().cpu().float().numpy().copy()
        except Exception as e:
            req["encode_capture_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["decode_args"] = (vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows)
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes = decode, capture, encode
    compiled = set()

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1194 out of time: {stopped[-1]}")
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

        picture, origin = start_picture(c)
        Image.fromarray(picture).save(ROOT / f"{name}.start.png")
        pictures = {"image": Image.fromarray(picture)}
        if c["mode"] == "e":
            with Image.open(END) as im:
                pictures["last_image"] = im.convert("RGB")
            origin["end_file"], origin["end_size"] = END, list(pictures["last_image"].size)
        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        asked = forwards + 1  # serving: an adapter's forwards plus one (h3.turbo_steps)
        req.clear()
        held.clear()
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        asked_schedule = pipeline._requested_sol_schedule()
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(cases[c["case"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=HEIGHT, width=WIDTH, **pictures)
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
            pattern = "L" * n_low + "d" * (forwards - n_low)
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-forwards:], first[-forwards:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": "start and end frame" if c["mode"] == "e" else "start frame", "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "mode": c["mode"], "arm_env": {}, "start_picture": {**origin, "sha256": _sha(picture)},
            "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"],
            "length_guard": (f"let through by the driver: {c['frames']} frames is under the served {policy.MINIMAX_H3_MIN_NUM_FRAMES}"
                             if c["frames"] in short else "the tree's"),
            "noise": req.get("noise"), "tree_noise_sha256": req.get("tree_noise_sha256"),
            "prompt_sha256": cases[c["case"]]["sha256"][:12], "prompt_chars": cases[c["case"]]["chars"], "weights": weights,
            "pattern_ran": pattern, "lowres_forwards": n_low, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req, "num_inference_steps": asked, "adapter": ADAPTER, "vae_encoder_dtype": str(vae.dtype),
            "step_cache_default": _try(lambda: policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights, keyframe_anchors=("first",))),
            "step_cache_log": [x for x in lines if "step cache" in x][:4], "applied": _applied(pipeline),
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }
        keyframes = held.get("keyframes") or []
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (len(pattern) == forwards, f"pattern {pattern!r} for {forwards} forwards"),
            ((req.get("noise") or {}).get("result") in ("equal", "replaced by the reference's"),
             f"the start noise is not the CPU run's: {req.get('noise')}"),
            (len(keyframes) == len(pictures) and keyframes[0].shape == picture.shape and bool((keyframes[0] == picture).all()),
             f"the encoder's first picture is not the one sent ({[list(k.shape) for k in keyframes]})"),
        ]
        rec["warnings"] = [why for ok, why in checks if not ok]
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        if "decode_args" in held:
            rows = held["decode_args"][1].detach().cpu().float().numpy()
            np.save(ROOT / f"{name}.rows.npy", rows)
            rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
        if "encoded" in held:
            np.save(ROOT / f"{name}.enc.npy", held["encoded"])
            rec["encoded_sha256"], rec["encoded_shape"] = _sha(held["encoded"]), list(held["encoded"].shape)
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
        _write(f"{name}.json", kept)
        logger.info(f"T1194 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, pattern {pattern}, schedule {schedule}, "
                    f"noise {req.get('noise_sha256')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    frames0 = policy.validate_num_frames
    short = sorted({c["frames"] for c, _ in clips if c["frames"] < policy.MINIMAX_H3_MIN_NUM_FRAMES})
    policy.validate_num_frames = lambda n: None if policy.align_num_frames(n) in short else frames0(n)
    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["source"] and not (ROOT / f"{c['source']}.json").exists():
                stopped.append(f"{name}: its source clip {c['source']} is not kept")
                continue
            two = c["mode"] == "e"  # a second keyframe is a new packed shape: its first clip traces again
            need = 25.0 + c["forwards"] * 2.5 + (50.0 if two not in compiled else 0.0)
            if out_of_time(name, need):
                break
            render(c)
            compiled.add(two)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1194 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        policy.validate_num_frames = frames0
        pipeline._decode_video, ttnn.begin_trace_capture, pipeline._encode_keyframes = decode0, capture0, encode0
    missing = [c["name"] for c, required in clips if required and not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1194 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
