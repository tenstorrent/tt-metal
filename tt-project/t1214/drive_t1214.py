"""drive_t1214.py: task #1214's per-forward check of Sulphur 3 at 50 steps (s3.safetensors) on the device against
ComfyUI's kept forwards (task 1188's reference), three requests in one blx04 job and one process (run1214.sh). From
t1188/drive_t1188.py (the twin, job 345), with the same load and request: task 1187's variant d, every change of ours off.

A clip is the plan token ex4r-r-f<forwards>-<arm>-s<seed>, its name <label>-<token>:
  ex4r   the text after 'Generated video:' of chat-int's mode_matrix_inputs/ex4/prompt.txt with the 448x256 start frame
         of ex4 (a start-frame job), 22 frames at 448x256: the shape of the reference run (task 1188's ref1188.py)
  arm b  the free run, as job 345 ran it (pass B of RULE.txt). The driver only reads: before every forward the video
         and audio latent that go in, after it both model outputs (before the pipeline scales them in place for its
         Euler step), after the step both latents.
  arm a  each forward on ComfyUI's own input (pass A): after step N the latent held on the device is replaced by
         ComfyUI's x-in-(N+1), mapped to our rows and uploaded the way the pipeline uploads its start latent (bfloat16).
         The audio is carried by ComfyUI's sampler as x_audio * sigma_video / sigma_audio (comfy/ldm/minimax/model.py),
         so its rows are x-in-(N+1)-audio * sigma_audio / sigma_video, with the tree's own two sigma lists (checked on
         CPU against the kept files: Euler in the audio's own sigmas reproduces them to 6e-8). The same reads as arm b.
  arm f  the free run with the Euler step kept on the host in float32 (pass F of RULE-EXT-F.txt): h_0 is the start
         noise, after forward N the driver sets h_(N+1) = h_N + c_N * (the output it read) and uploads it in place of
         the latent the device stepped in bfloat16, after the last forward too (the decode takes it). The same reads.
  All arms: the four matmul speed defaults of a ComfyUI-layout file are turned off by the load's environment (LOAD_ENV,
         set by run1214.sh and asserted here), with the step cache and the precomputed adaLN tables off and the VAE
         decode at HiFi4. At the request the driver sets REQUEST_ENV: Sol out and no low-resolution steps (their off
         value 0). Nothing else a request or the load reads is set (asserted).
Label: s3.d = Sulphur 3 (/home/smarton/models/sulphur-3/s3.safetensors, comfy_pruned layout), variant d of tasks 1140
and 1187. Converted weights are read from the cache only (this task's own copy of the leaf).

The request's start noise is replaced by the reference's (noise-video.npy, noise-audio.npy mapped to our rows) and the
start frame's condition noise by ComfyUI's (randn at the rows' shape, seeded with the seed), as tasks 1110, 1124, 1125,
1166 and 1188 did. The tree's sigma list is compared with the reference's (sigmas.npy).
Kept per clip: <name>.fwd.npz (per forward: the latents read before it, both model outputs, the latents after the step;
both sigma lists and step coefficients at full precision; the map from our video rows to ComfyUI's latent layout),
<name>.lat.npy (the rows the decode took), <name>.kf.npy, the frames and the audio, and <name>.json, written last: a
clip is kept when it exists, and a later job of the label skips kept clips. T1214_PLAN is what the job must keep (all
kept: the file `done`). No in-job mp4. No timing run: the reads sit inside the steps, seconds are only what was logged.
"""
# READY1214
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
import torch
from PIL import Image

import ttnn  # noqa: F401
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1214_ROOT"])
DEADLINE = float(os.environ["T1214_DEADLINE"])
LABEL = os.environ.get("T1214_LABEL", "")
JOB = os.environ.get("T1214_JOB", "")
PLAN = [x for x in os.environ.get("T1214_PLAN", "").split(",") if x]
MODEL = LABEL.split(".")[0]  # label = model.d
VARIANT = LABEL.partition(".")[2]
REF = Path(os.environ.get("T1214_REF", "/nonexistent"))
REF_CASES = {"ex4r": ("ex4", 22, "ex4-s44-f22", "T1214_FRAME448")}  # prompt, frames, reference, start frame
REF_SIZE = (448, 256)
# Every switch a request or the load reads. When the job starts only LOAD_ENV may be set among them (run1214.sh sets
# it); at the request the driver adds REQUEST_ENV and nothing else.
UNSET = ("H3_SOL_ATTN", "H3_SOL_TAU", "H3_SOL_DENSE_STEPS", "H3_SOL_POOLED", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES",
         "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_SDPA_MM_FIDELITY", "MINIMAX_H3_STEP_CACHE",
         "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_REFINE_STEPS",
         "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_QKV_MM_FIDELITY",
         "MINIMAX_H3_FF_UP_MM_FIDELITY", "H3_VAE_DECODER_MM_FIDELITY", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH",
         "H3_STEPS")
LOAD_ENV = {"MINIMAX_H3_AGMM_MODE": "accurate", "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4", "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
            "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4", "MINIMAX_H3_STEP_CACHE": "0", "MINIMAX_H3_ADALN_PRECOMPUTE": "0",
            "H3_VAE_DECODER_MM_FIDELITY": "HiFi4"}
REQUEST_ENV = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
S3_FILE = "/home/smarton/models/sulphur-3/s3.safetensors"
FILES = {"s3": "4314878cd7ecdff9554f96f7258fc7ff6b19fc6eef0f434b0a52ef9a60b65776"}  # pipeline._lowres_weights() of s3.safetensors
# What the first block holds when the four matmul speed defaults of a ComfyUI-layout file are off by LOAD_ENV: no pinned
# all-gather matmul, the feed-forward, QKV and attention matmuls at HiFi4 (task 1187's job 331 read the same for s3.d).
FOUR_OFF = {"agmm_pins": "False", "ff1_fidelity": "MathFidelity.HiFi4", "qkv_fidelity": "MathFidelity.HiFi4",
            "sdpa_fidelity": "MathFidelity.HiFi4"}
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1214", "low-res", "lowres", "LoFi", "fidelity", "hyperflow",
        "turbo adapter", "step cache", "skipped", "refine pass", "learned latent upscale")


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


def _sha(x):
    return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _ref_rows(path, stream, patch_size):
    """A reference latent or noise file in our row layout: video patchified, audio [1, 32, 2, T] as [2*T, 32]."""
    x = torch.from_numpy(np.load(path, allow_pickle=False)).float()
    if stream == "video":
        return pm.patchify_video_latents(x, patch_size)
    return x[0].permute(1, 2, 0).reshape(-1, x.shape[1])


def _applied(pipeline):
    """The matmul fidelities and all-gather matmul mode the first transformer block holds after the load (best effort)."""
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
            out[key] = f"unread ({type(e).__name__}: {e})"[:120]
    return out


def clip_of(token):
    m = re.fullmatch(r"(ex4r)-r-f(\d+)-(b|a|f)-s(\d+)", token)
    assert m, f"plan token {token!r}"
    case, forwards, arm, seed = m.group(1), int(m.group(2)), m.group(3), int(m.group(4))
    prompt, frames, ref, image = REF_CASES[case]
    return {"name": f"{LABEL}-{token}", "token": token, "case": case, "frames": frames, "forwards": forwards,
            "mode": arm, "seed": seed, "prompt": prompt, "size": REF_SIZE, "ref": REF / ref,
            "files": {"image": Path(os.environ[image])}}


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1214(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1214_CASES"]))
    assert set(LOAD_ENV) | set(REQUEST_ENV) <= set(UNSET)
    for k in UNSET:
        assert os.environ.get(k) == LOAD_ENV.get(k), f"{k}={os.environ.get(k)!r}: the job starts with {LOAD_ENV.get(k)!r} there"
    assert VARIANT == "d" and MODEL in FILES, LABEL
    assert os.environ.get("H3_TRANSFORMER_FILE") == S3_FILE, os.environ.get("H3_TRANSFORMER_FILE")
    assert os.environ.get("H3_TRANSFORMER_LAYOUT") == "comfy_pruned", os.environ.get("H3_TRANSFORMER_LAYOUT")
    clips = [clip_of(t) for t in PLAN]
    assert clips, "empty plan"
    for c in clips:
        for f in c["files"].values():
            with Image.open(f) as im:
                assert im.size == c["size"], f"{f}: {im.size}"
        need = ["noise-video.npy", "noise-audio.npy", "sigmas.npy"]
        if c["mode"] == "a":
            need += [f"x-in-{n}-{k}.npy" for n in range(c["forwards"]) for k in ("video", "audio")]
        gone = [n for n in need if not (c["ref"] / n).exists()]
        assert not gone, f"{c['name']}: the reference {c['ref']} lacks {gone}"
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1214_", "TT_DIT_"))}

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
            raise RuntimeError(f"T1214 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1214 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False)
    load_s = round(time.perf_counter() - t0, 1)
    weights = pipeline._lowres_weights()
    requested = pipeline._requested_sol_schedule()
    preset = pipeline._sol_preset()
    vae = pipeline._vae
    applied = _applied(pipeline)
    four_off = all(applied.get(k) == v for k, v in FOUR_OFF.items())
    _append("setup.jsonl", {
        "kind": "load", "applied": applied, "four_off": four_off, "load_s": load_s, "weights": weights,
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "transformer_layout": str(getattr(pipeline, "transformer_layout", os.environ.get("H3_TRANSFORMER_LAYOUT"))),
        "commit": os.environ.get("T1214_SHA"), "load_env": LOAD_ENV,
        "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "dit_weight_mode": pipeline._dit_weight_mode(),
        "trace_denoise": pipeline.trace_denoise, "switches": switches, "requested_sol": str(requested),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "adaln_curve": bool(getattr(pipeline._transformer, "adaln_curve", False)),
        "step_cache_serves": bool(pipeline._step_cache_serves()), "dynamic_length": bool(pipeline.dynamic_length),
        "pruned_speed_defaults_off": list(getattr(policy, "PRUNED_SPEED_DEFAULTS_OFF", ())),
        "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "host": _host(),
    })
    logger.info(f"T1214 load {load_s} s, weights {str(weights)[:12]}, preset {preset}, requested sol {requested}, "
                f"first block {json.dumps(applied)}, four off {four_off}")
    assert weights == FILES[MODEL], (LABEL, weights)
    assert cached and all(e["cache"] == "read" for e in cached), cached
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    sampler0, cache0 = pm.sampler, pm._step_cache_threshold
    kf0 = pipeline._encode_keyframes
    canvas0 = pipeline._resolve_explicit_canvas
    pipeline._resolve_explicit_canvas = lambda height, width: (height, width)  # 448x256 as asked, as tasks 1110, 1124, 1125
    # The tree serves 107 to 362 frames (4 to 15 s) and refuses the rest before any device work (policy.validate_num_frames;
    # jobs 276 and 277 ended there). The reference clip is 22 frames, the length a CPU run of ComfyUI fits: that one
    # length is let through here, every other count still goes to the tree's check.
    frames0 = policy.validate_num_frames
    short = sorted({c["frames"] for c in clips if c["frames"] < policy.MINIMAX_H3_MIN_NUM_FRAMES})
    assert set(short) <= {f for _, f, _, _ in REF_CASES.values()}, short
    policy.validate_num_frames = lambda n: None if policy.align_num_frames(n) in short else frames0(n)

    def encode_kf(vae_, keyframes):
        out = kf0(vae_, keyframes)
        if isinstance(out, torch.Tensor):
            held["keyframe"] = out.detach().float().cpu().clone()
        return out

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        ours = [float(x) for x in scheduler.sigmas]
        req["video_sigmas6"] = [round(x, 6) for x in ours]
        req["audio_sigmas6"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        theirs = [float(x) for x in np.load(held["ref"] / "sigmas.npy", allow_pickle=False)]
        req["sigmas_ref"] = {"ours": len(ours), "reference": len(theirs),
                             "max_abs_diff": max(abs(a - b) for a, b in zip(ours, theirs)) if len(ours) == len(theirs) else None}
        held["schedulers"] = (scheduler, audio_scheduler)
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req.setdefault("noise_sha256", []).append({"video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
                                                   "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})
        ref = held["ref"]
        if len(req["noise_sha256"]) > 1:  # only the request's first draw is the start noise
            return out
        cond, video, audio = out
        rv, ra = _ref_rows(ref / "noise-video.npy", "video", kw["patch_size"]), _ref_rows(ref / "noise-audio.npy", "audio", kw["patch_size"])
        note = {"reference": ref.name, "ref_video": _sha(rv), "ref_audio": _sha(ra),
                "ref_video_file": hashlib.sha256(np.load(ref / "noise-video.npy", allow_pickle=False).astype("<f4").tobytes()).hexdigest()[:16],
                "ref_audio_file": hashlib.sha256(np.load(ref / "noise-audio.npy", allow_pickle=False).astype("<f4").tobytes()).hexdigest()[:16],
                "shapes": [list(rv.shape), list(video.shape), list(ra.shape), list(audio.shape)]}
        req["noise"] = note
        assert rv.shape == video.shape and ra.shape == audio.shape, f"T1214 the reference's noise does not fit our rows: {note['shapes']}"
        held.update(patch_size=kw["patch_size"], v_shape=tuple(rv.shape), a_shape=tuple(ra.shape),
                    start_v=rv.clone().float(), start_a=ra.clone().float())
        if isinstance(cond, torch.Tensor) and cond.numel():  # ComfyUI: randn at the condition rows' shape, seeded with the request's seed
            rc = torch.randn(tuple(cond.shape), generator=torch.Generator("cpu").manual_seed(held["seed"]), dtype=torch.float32)
            note["condition"] = {"ours": _sha(cond), "comfy": _sha(rc), "shape": list(cond.shape)}
            cond = rc.to(cond.dtype)
        note["result"] = "replaced"
        return cond, rv.to(video.dtype), ra.to(audio.dtype)

    def chosen(*args, **kw):
        out = sampler0(*args, **kw)
        req.setdefault("sampler", []).append(out)
        return out

    def cache_threshold(*args, **kw):
        out = cache0(*args, **kw)
        req.setdefault("step_cache", []).append(out)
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
    pm.sampler, pm._step_cache_threshold = chosen, cache_threshold
    pipeline._encode_keyframes = encode_kf

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1214 out of time: {stopped[-1]}")
            return True
        return False

    def render(c):
        name, forwards = c["name"], c["forwards"]
        steps, marks, lines = [], {}, []
        # What the hooks keep, one entry per forward: in_* the latents read from the device before the forward, o_* both
        # model outputs read before the pipeline scales them, af_* the latents after the step, at_step the forward calls
        # counted at each step's end, fed the inputs uploaded by the driver (arm a: the reference's; arm f: h_*, the
        # latents of the host's own float32 Euler step).
        fwd = {"calls": 0, "traced": [], "in_v": [], "in_a": [], "o_v": [], "o_a": [], "af_v": [], "af_a": [], "h_v": [], "h_a": [],
               "at_step": [], "fed": []}

        def read(value, shape):  # a device tensor [1, 1, cap, C] as our host rows [n, C], the way the pipeline reads its latent
            return pm.local_device_to_torch(value).float().reshape(-1, shape[-1])[: shape[0]].clone()

        def sigma_lists():
            return tuple([float(x) for x in sch.sigmas] for sch in held["schedulers"])

        def feed(n):  # the input of forward n (after the last forward: the decode's latent) in place of the latent the device holds
            if c["mode"] == "a":  # ComfyUI's own input
                sv, sa = sigma_lists()
                xv = _ref_rows(c["ref"] / f"x-in-{n}-video.npy", "video", held["patch_size"])
                xa = _ref_rows(c["ref"] / f"x-in-{n}-audio.npy", "audio", held["patch_size"]) * (sa[n] / sv[n])
            else:  # arm f: the host's float32 Euler step of forward n-1, from the output just read
                scheduler, audio_scheduler = held["schedulers"]
                hv, ha = (fwd["h_v"][-1], fwd["h_a"][-1]) if fwd["h_v"] else (held["start_v"], held["start_a"])
                xv = hv + float(scheduler.step_coefficient(n - 1)) * fwd["o_v"][-1]
                xa = ha + float(audio_scheduler.step_coefficient(n - 1)) * fwd["o_a"][-1]
                assert xv.dtype == torch.float32 and xa.dtype == torch.float32, (xv.dtype, xa.dtype)
                fwd["h_v"].append(xv)
                fwd["h_a"].append(xa)
            assert tuple(xv.shape) == held["v_shape"] and tuple(xa.shape) == held["a_shape"], (xv.shape, xa.shape)
            traced = bool(fwd["traced"][-1])  # as the pipeline's own uploads: untraced rebinds, traced copies in place
            for state, rows in ((pipeline._tt_video, xv), (pipeline._tt_audio, xa)):
                cap = int(state.value.shape[2])
                state.update(pipeline._pad_host_rows(rows, cap).reshape(1, 1, cap, -1), traced=traced,
                             dtype=ttnn.bfloat16, device=mesh_device)
            fwd["fed"].append(n)

        model_class = type(pipeline._transformer)
        forward0 = model_class.forward
        assert "forward" not in vars(pipeline._transformer), "the transformer holds a forward of its own"

        def forward(self_, *args, **kw):
            fwd["calls"] += 1
            fwd["traced"].append(bool(kw.get("traced", False)))
            fwd["in_v"].append(read(kw["video_1BVC"], held["v_shape"]))
            fwd["in_a"].append(read(kw["audio_1BAC"], held["a_shape"]))
            video_velocity, audio_velocity = result = forward0(self_, *args, **kw)
            fwd["o_v"].append(read(video_velocity, held["v_shape"]))
            fwd["o_a"].append(read(audio_velocity, held["a_shape"]))
            return result

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                fwd["af_v"].append(read(pipeline._tt_video.value, held["v_shape"]))
                fwd["af_a"].append(read(pipeline._tt_audio.value, held["a_shape"]))
                fwd["at_step"].append(fwd["calls"])
                if (c["mode"] == "a" and len(steps) < forwards) or c["mode"] == "f":
                    feed(len(steps))
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        os.environ.update(REQUEST_ENV)  # Sol out and no low-resolution steps, as task 1187's variant d set them
        set_now = {k: os.environ[k] for k in UNSET if k in os.environ}  # nothing else may have set one since the job started
        asked = forwards + 1  # serving: a file's H3_STEPS is its forwards plus one
        req.clear()
        held.clear()
        held.update(ref=c["ref"], seed=c["seed"])
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        asked_schedule = pipeline._requested_sol_schedule()
        t = clock["t0"] = time.perf_counter()
        model_class.forward = forward
        try:
            out = pipeline(cases[c["prompt"]]["video_prompt"], seed=c["seed"], on_event=on_event, num_inference_steps=asked,
                           num_frames=c["frames"], height=c["size"][1], width=c["size"][0], **keys)
        except Exception as e:
            error = e
        finally:
            model_class.forward = forward0
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_ENV:
                os.environ.pop(k, None)
            schedule = getattr(pipeline, "_sol_schedule", None)
            try:  # the attention matmul fidelity the first block holds after the request (LoFi is the pruned speed default)
                built = str(pipeline._transformer.transformer_blocks[0].attn.sdpa_matmul_fidelity)
                lofi = built.endswith("LoFi")
            except Exception as e:
                built = lofi = f"unknown: {type(e).__name__}"
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines if "low-res first stage" in x), None)
        n_low = int(low.group(1)) if low else 0
        refine = next((re.search(r"refine pass: (\d+) forwards", x) for x in lines if "refine pass" in x), None)
        n_ref = int(refine.group(1)) if refine else 0
        if schedule is None:
            pattern = "L" * n_low + "d" * (forwards - n_low) + "r" * n_ref
        else:
            pattern = "".join("L" if fs else "d" if f else "s" for f, fs in zip(flags[-forwards:], first[-forwards:]))
        rec = {
            "name": name, "token": c["token"], "case": c["case"], "kind": "start frame", "seed": c["seed"], "forwards": forwards,
            "mode": c["mode"], "env_set_by_driver": REQUEST_ENV, "switches_set_at_request": set_now,
            "size": f"{c['size'][0]}x{c['size'][1]}", "reference": str(c["ref"]), "frames": c["frames"], "frame_files": {k: str(f) for k, f in c["files"].items()},
            "prompt_sha256": cases[c["prompt"]]["sha256"][:12], "prompt_chars": cases[c["prompt"]]["chars"], "weights": weights,
            "applied": applied, "four_off": four_off,
            "length_guard": f"let through by the driver: {c['frames']} frames is under the served {policy.MINIMAX_H3_MIN_NUM_FRAMES}" if c["frames"] in short else "the tree's",
            "pattern_ran": pattern, "lowres_forwards": n_low, "sparse_forwards": pattern.count("s"), "refine_forwards": n_ref,
            "sol_schedule": str(schedule), "sol_asked": str(asked_schedule), "sol_key": str(getattr(pipeline, "_sol_key", None)),
            **req, "num_inference_steps": asked, "ring_matmul_lofi": lofi, "sdpa_matmul_fidelity_at_request": built,
            "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift,
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
            "forward_calls": fwd["calls"], "forward_calls_at_step": fwd["at_step"], "forwards_traced": sorted(set(fwd["traced"])),
            "fed": fwd["fed"], "reads": {k: len(fwd[k]) for k in ("in_v", "in_a", "o_v", "o_a", "af_v", "af_a", "h_v", "h_a")},
        }
        diff = (req.get("sigmas_ref") or {}).get("max_abs_diff")
        checks = [
            (len(steps) == forwards, f"{len(steps)} forwards ran, not {forwards}"),
            (len(req.get("noise_sha256", [])) == 1, f"noise draws {req.get('noise_sha256')}"),
            (diff is not None and diff <= 1e-6, f"the sigma list differs from the reference's: {req.get('sigmas_ref')}"),
            (set_now == {**LOAD_ENV, **REQUEST_ENV}, f"switches set at the request: {set_now}"),
            (schedule is None and "s" not in pattern, f"the attention schedule is {schedule}, pattern {pattern}"),
            (n_low == 0 and n_ref == 0, f"{n_low} low-res and {n_ref} refine forwards ran"),
            (set(req.get("sampler", [])) == {"euler"}, f"sampler {req.get('sampler')}"),
            (req.get("noise", {}).get("result") == "replaced", f"start noise {req.get('noise')}"),
            (not any(req.get("step_cache", [])), f"the step cache ran: {req.get('step_cache')}"),
            (lofi is False, f"attention matmuls at LoFi: {lofi} ({built})"),
            (four_off, f"the four speed defaults are not all off at the load: {applied}"),
            ((pipeline.video_shift, pipeline.audio_shift) == (12.0, 3.0), f"shifts {pipeline.video_shift}/{pipeline.audio_shift}"),
            (fwd["calls"] == forwards and fwd["at_step"] == list(range(1, forwards + 1)),
             f"{fwd['calls']} forward calls, at the steps' ends {fwd['at_step']}"),
            (all(len(fwd[k]) == forwards for k in ("in_v", "in_a", "o_v", "o_a", "af_v", "af_a")), "a read is missing"),
            (fwd["fed"] == {"b": [], "a": list(range(1, forwards)), "f": list(range(1, forwards + 1))}[c["mode"]], f"fed {fwd['fed']}"),
            (len(fwd["h_v"]) == len(fwd["h_a"]) == (forwards if c["mode"] == "f" else 0), f"host steps {len(fwd['h_v'])}"),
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
            np.save(ROOT / f"{name}.lat.npy", rows.float().numpy())  # the rows the decode took: a CPU decode can be set beside the device's
        if fwd["o_v"] and held.get("schedulers"):
            shape = np.load(c["ref"] / "noise-video.npy", allow_pickle=False).shape
            index = pm.patchify_video_latents(torch.arange(int(np.prod(shape)), dtype=torch.float32).reshape(shape), held["patch_size"])
            scheduler, audio_scheduler = held["schedulers"]
            stack = lambda k: torch.stack(fwd[k]).numpy().astype(np.float32)
            np.savez(ROOT / f"{name}.fwd.tmp.npz", **{k: stack(k) for k in ("in_v", "in_a", "o_v", "o_a", "af_v", "af_a", "h_v", "h_a") if fwd[k]},
                     start_v=held["start_v"].numpy().astype(np.float32), start_a=held["start_a"].numpy().astype(np.float32),
                     sigmas_v=np.array([float(x) for x in scheduler.sigmas], dtype=np.float64),
                     sigmas_a=np.array([float(x) for x in audio_scheduler.sigmas], dtype=np.float64),
                     coef_v=np.array([float(scheduler.step_coefficient(i)) for i in range(len(fwd["o_v"]))], dtype=np.float64),
                     coef_a=np.array([float(audio_scheduler.step_coefficient(i)) for i in range(len(fwd["o_v"]))], dtype=np.float64),
                     video_index=index.numpy().astype(np.int64), ref_shape=np.array(shape, dtype=np.int64),
                     at_step=np.array(fwd["at_step"], dtype=np.int64), fed=np.array(fwd["fed"], dtype=np.int64))
            os.replace(ROOT / f"{name}.fwd.tmp.npz", ROOT / f"{name}.fwd.npz")
            rec["forwards_file"] = f"{name}.fwd.npz"
        if held.get("keyframe") is not None:
            np.save(ROOT / f"{name}.kf.npy", held["keyframe"].numpy())
            rec["keyframe_rows"] = {"shape": list(held["keyframe"].shape), "sha256": _sha(held["keyframe"])}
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
        kept["attention_log"] = [x for x in lines if any(k in x for k in ("attention: ", "low-res", "LoFi", "step cache", "adaLN tables", "refine pass", "learned latent upscale"))][:12]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **kept}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1214 kept {name}: {rec['render_s']} s, steps {rec['step_s'][:4]}..., pattern {pattern}, lofi {lofi}, schedule {schedule}, "
                    f"sigmas {req.get('sigmas_ref')}, noise {req.get('noise')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for c in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            # Job 345 of task 1188 (the same clip, first of its process): 37.3 s after a 72.5 s load, 0.32 s a forward.
            # The reads and uploads of this driver add to that: 200 s allowed for a clip.
            if out_of_time(name, 200.0):
                break
            render(c)
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1214 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pm.sampler, pm._step_cache_threshold = sampler0, cache0
        pipeline._encode_keyframes = kf0
        pipeline._resolve_explicit_canvas = canvas0
        policy.validate_num_frames = frames0
    missing = [c["name"] for c in clips if not (ROOT / f"{c['name']}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1214 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
