"""Task 1466: which forward first leaves the authors' run (hedgehog ex4, seed 44, 22 frames, 1344x768).

The device twin of task 1342 (drive_t1342.py), one model load per job; the load's switches come from run1466.sh (label
full = every matmul speed default of ours off, label srv = as served). Both requests are the card's: 8 LCM forwards at
896x512 (simple grid, shift 12/3), the learned latent upscale, 3 LCM refine forwards from denoise 0.3 at 1344x768,
the prompt text only, the start noise and every LCM step noise those of the CPU run of ComfyUI (T1466_REF).
  free   free-running: each forward takes our own step result, as the twin did
  fed    every forward takes the authors' input: the hook returns their x-in of the next forward (picture and sound;
         the sound is carried on the picture's sigma in their sampler, so it is scaled by our sound sigma / the
         picture's sigma), pass 1's last step returns their clean latent, and the hand-off returns their upscaled
         latent, so pass 2 starts from it. The keyframe rows and the text rows stay ours.
  sfed   (Addendum 13, request a) the picture runs free and the sound is fed: the hook returns the authors' sound x-in
         of the next forward and, at pass 1's last step, their clean sound; the picture's hand-off stays ours.
  vfed   (Addendum 13, request b) the reverse: the picture is fed (their x-in, their clean latent after pass 1, their
         upscaled latent into pass 2) and the sound runs free.
After every forward the hook saves what the forward saw (<name>.xin.p<P>.<i>.<stream>.npy) and its clean estimate
x0 = input + sigma * output (<name>.x0.p<P>.<i>.<stream>.npy), and records how far the input was from the authors'
x-in (largest difference and PCC). A request whose <name>.json exists is kept, so a cut job resumes at the next one.
"""
# READY1466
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

import ttnn  # noqa: F401
from models.tt_dit.models.vae.minimax_h3 import latent_upscaler_minimax_h3 as lu
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1466_ROOT"])
DEADLINE = float(os.environ["T1466_DEADLINE"])
LABEL = os.environ.get("T1466_LABEL", "srv")
JOB = os.environ.get("T1466_JOB", "")
PLAN = [x for x in os.environ.get("T1466_PLAN", "").split(",") if x]
OPT = [x for x in os.environ.get("T1466_OPT", "").split(",") if x and x != "-"]
REF = Path(os.environ.get("T1466_REF", "/nonexistent"))
V1T = "/home/sulphur/models/v1/v1t.safetensors"
SEED, FRAMES, SIZE = 44, 22, (1344, 768)
CARD = {"MINIMAX_H3_LOWRES_STEPS": "8", "MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned",
        "MINIMAX_H3_REFINE_STEPS": "3", "MINIMAX_H3_REFINE_DENOISE": "0.3", "MINIMAX_H3_SAMPLER": "lcm",
        "MINIMAX_H3_PROMPT_REUSE": "0"}
STREAM4 = {"MINIMAX_H3_SAMPLER": "euler", "MINIMAX_H3_PROMPT_REUSE": "0"}
NEED = {"free": 120.0, "fed": 90.0, "sfed": 120.0, "vfed": 90.0}  # job 733: 30 s the first request of a load, 10 s the next
FEED = {"free": (), "fed": ("video", "audio"), "sfed": ("audio",), "vfed": ("video",)}  # the streams handed the authors' input
MODE = {"free": "free-running", "fed": "fed the authors' input before every forward",
        "sfed": "the picture free-running, the sound fed the authors' input before every forward",
        "vfed": "the picture fed the authors' input before every forward, the sound free-running"}
FOUR_OFF = {"agmm_pins": "False", "ff1_fidelity": "MathFidelity.HiFi4", "qkv_fidelity": "MathFidelity.HiFi4",
            "sdpa_fidelity": "MathFidelity.HiFi4"}
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile", "attention: ",
        "anchors=", "keyframe", "prompt encode", "ignored", "T1466", "low-res", "lowres", "LoFi", "fidelity", "step cache",
        "skipped", "refine pass", "learned latent upscale", "one pass", "sampler")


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


def _sha(x):
    return hashlib.sha256(x.detach().float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _pcc(a, b):
    a, b = a.detach().double().flatten(), b.detach().double().flatten()
    a, b = a - a.mean(), b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()).clamp_min(1e-30))


def _ref_rows(path, stream, patch_size):
    x = torch.from_numpy(np.load(path, allow_pickle=False)).float()
    if stream == "video":
        return pm.patchify_video_latents(x, patch_size)
    return x[0].permute(1, 2, 0).reshape(-1, x.shape[1])


def _applied(pipeline):
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"[:200]}
    for key, read in (
        ("agmm_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: b.use_fused_agmm),
        ("ff1_fidelity", lambda: b.ff1_compute_kernel_config.math_fidelity),
        ("qkv_fidelity", lambda: b.attn.qkv_compute_kernel_config.math_fidelity),
        ("sdpa_fidelity", lambda: b.attn.sdpa_matmul_fidelity),
    ):
        try:
            out[key] = str(read())[:80]
        except Exception as e:
            out[key] = f"unread ({type(e).__name__}: {e})"[:120]
    return out


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1466(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    tokens = [*PLAN, *[t for t in OPT if t not in PLAN]]
    assert PLAN and set(tokens) <= set(NEED), tokens
    preset = {k: os.environ.pop(k) for k in sorted(set(CARD) | set(STREAM4)) if k in os.environ}  # request keys: set per clip
    assert os.environ.get("H3_TRANSFORMER_FILE") == V1T, os.environ.get("H3_TRANSFORMER_FILE")
    assert os.environ.get("H3_TRANSFORMER_LAYOUT") == "comfy_pruned", os.environ.get("H3_TRANSFORMER_LAYOUT")
    prompt = open(os.environ["T1466_PROMPT"]).read().strip()  # as ref1342.py reads it
    image_file = Path(os.environ["T1466_IMAGE"])
    with Image.open(image_file) as im:
        assert im.size == SIZE, f"{image_file}: {im.size}"
    p1_sigmas = [float(x) for x in np.load(REF / "p1-sigmas.npy", allow_pickle=False)]
    ref_sigmas = {1: p1_sigmas, 2: [float(x) for x in np.load(REF / "p2-sigmas.npy", allow_pickle=False)]}
    stopped = []
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1466_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's leaf is a copy of another task's cache entry: read it, never convert
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():  # a miss: converting takes 280-450 s, no clip would fit after it
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1466 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1466 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either

    t0 = time.perf_counter()
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va", vae_output_type="yuv420", warmup=False)
    load_s = round(time.perf_counter() - t0, 1)
    try:
        weights = str(pipeline._lowres_weights())
    except Exception as e:
        weights = f"unread ({type(e).__name__})"
    vae = pipeline._vae
    applied = _applied(pipeline)
    four_off = all(applied.get(k) == v for k, v in FOUR_OFF.items())
    load_warn = []
    if LABEL == "full" and not four_off:
        load_warn.append(f"label full, but the four matmul speed defaults are not all off at the load: {applied}")
    if (pipeline.video_shift, pipeline.audio_shift) != (12.0, 3.0):
        load_warn.append(f"shifts {pipeline.video_shift}/{pipeline.audio_shift}, the card says 12/3")
    _append("setup.jsonl", {
        "kind": "load", "preset_request_keys": preset, "applied": applied, "four_off": four_off, "load_s": load_s, "weights": weights,
        "transformer_cache": cached or None, "commit": os.environ.get("T1466_COMMIT"), "load_warnings": load_warn,
        "dit_weight_mode": str(pipeline._dit_weight_mode()), "trace_denoise": bool(pipeline.trace_denoise),
        "switches": switches, "step_cache_serves": bool(pipeline._step_cache_serves()),
        "dynamic_length": bool(pipeline.dynamic_length), "video_shift": pipeline.video_shift,
        "audio_shift": pipeline.audio_shift, "host": _host(),
    })
    logger.info(f"T1466 load {load_s} s, weights {weights[:12]}, first block {json.dumps(applied)}, four off {four_off}, warnings {load_warn}")
    assert cached and all(e["cache"] == "read" for e in cached), cached
    trace_audio = pipeline.trace_audio
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False

    geo = {}

    def geometry(patch_size):  # the first draw of a request names the patch size
        if not geo:
            r1, r2 = (_ref_rows(REF / f"p{p}-noise-video.npy", "video", patch_size) for p in (1, 2))
            assert r1.shape[0] < r2.shape[0], (r1.shape, r2.shape)
            geo.update(patch=patch_size, shape1=tuple(r1.shape), n1=r1.shape[0], n2=r2.shape[0], vdim=r1.shape[1])
        return geo

    req, held, clock = {}, {}, {"t0": 0.0}
    build0, draw0, decode0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._decode_video
    capture0, sampler0, kf0 = ttnn.begin_trace_capture, pm.sampler, pipeline._encode_keyframes
    canvas0, enc0, refine0 = pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pipeline._refine_schedulers
    lowres0, handoff0, lcm0 = pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step
    shapes0, pad0 = lu.chip_shapes, lu.pad_frames
    pipeline._resolve_explicit_canvas = lambda height, width: (height, width)
    # The tree serves 107 frames and more and refuses the rest before any device work. The reference clip is 22 frames,
    # the length a CPU run of ComfyUI fits: that one length is let through here.
    frames0 = policy.validate_num_frames
    policy.validate_num_frames = lambda n: None if policy.align_num_frames(n) == policy.align_num_frames(FRAMES) else frames0(n)

    def encode_kf(vae_, keyframes):
        out = kf0(vae_, keyframes)
        if isinstance(out, torch.Tensor):
            req.setdefault("keyframe_encodes", []).append({"shape": list(out.shape), "sha256": _sha(out.detach().cpu())})
            if "keyframe" not in held:  # the first encode of a request is the full-size keyframe
                held["keyframe"] = out.detach().float().cpu().clone()
            elif "keyframe1" not in held:  # the second is pass 1's small keyframe
                held["keyframe1"] = out.detach().float().cpu().clone()
        return out

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        ours = [float(x) for x in scheduler.sigmas]
        req["video_sigmas6"] = [round(x, 6) for x in ours]
        req["audio_sigmas6"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        if held.get("token") != "stream4":
            req["sigmas_ref"] = {"ours": len(ours), "reference": len(p1_sigmas), "max_abs_diff":
                                 max(abs(a - b) for a, b in zip(ours, p1_sigmas)) if len(ours) == len(p1_sigmas) else None}
        return scheduler, audio_scheduler

    def refine_schedulers():
        out = refine0()
        try:
            if out is not None:
                req["refine_sigmas6"] = [[round(float(x), 6) for x in s.sigmas] for s in out]
        except Exception as e:
            req["refine_sigmas6"] = f"unread ({type(e).__name__}: {e})"[:160]
        return out

    def swap(ours, path, stream, patch_size, note, key):
        ref = _ref_rows(path, stream, patch_size)
        note[key] = {"file": path.name, "ours": _sha(ours), "reference": _sha(ref), "shapes": [list(ours.shape), list(ref.shape)]}
        if ref.shape != ours.shape:
            note[key]["result"] = "kept ours: the shapes differ"
            return ours
        note[key]["result"] = "replaced"
        return ref.to(ours.dtype)

    def draw(generator, **kw):
        cond, video, audio = draw0(generator, **kw)
        first = len(kw.get("condition_latent_shapes", ())) > 0
        note = {"draw": "start" if first else "refine"}
        req.setdefault("noise", []).append(note)
        ps = kw["patch_size"]
        geometry(ps)
        if held.get("token") == "stream4":  # one pass at full size: ComfyUI's noise of seed 44 at that size
            video = swap(video, REF / "p2-noise-video.npy", "video", ps, note, "video")
            audio = swap(audio, REF / "p2-noise-audio.npy", "audio", ps, note, "audio")
        elif first:  # the full-size video noise is not used (the hand-off's sigma is 0); the small one is swapped below
            audio = swap(audio, REF / "p1-noise-audio.npy", "audio", ps, note, "audio")
        else:  # the card's second sampler takes the same seed: ComfyUI's noise of seed 44 at full size
            video = swap(video, REF / "p2-noise-video.npy", "video", ps, note, "video")
            audio = swap(audio, REF / "p2-noise-audio.npy", "audio", ps, note, "audio")
        return cond, video, audio

    def lowres_noise(video_rows, num_latent_frames, *args, **kw):
        out = lowres0(video_rows, num_latent_frames, *args, **kw)
        note = {"draw": "low-res", "frames": int(num_latent_frames)}
        req.setdefault("noise", []).append(note)
        if not geo or tuple(out.shape) != geo["shape1"]:  # the keyframe's noise (weight 0.001): the tree's own
            note["video"] = {"result": "kept ours (keyframe noise)", "shape": list(out.shape)}
            return out
        return swap(out, REF / "p1-noise-video.npy", "video", geo["patch"], note, "video")

    # The learned upscaler's 5-frame conv takes 2 frames from the neighbour chip, so a chip must hold 2: the tree
    # pads 7 latent frames to 8 (1 a chip) and raises (job 993). Here the clip is padded to 2 frames a chip with the
    # module's own keep mask, which zeroes the added frames before every conv over frames, as it does for the
    # frames the module adds itself (a 4 s clip runs this very layout: 13 frames as 16).
    def wide_shapes(frames, height, width, size, mesh_shape):
        return shapes0(max(frames, 2 * mesh_shape[1]), height, width, size, mesh_shape)

    def wide_pad(latent, cols):
        frames = latent.shape[lu.FRAME_AXIS]
        if frames >= 2 * cols:
            return pad0(latent, cols)
        pad = 2 * cols - frames
        req["upscaler_frames"] = {"clip": int(frames), "run": int(frames + pad), "why": "2 frames a chip for the conv over frames; the added ones masked"}
        padded = torch.cat([latent, latent[:, :, -1:].expand(-1, -1, pad, -1, -1)], dim=lu.FRAME_AXIS)
        return padded, torch.arange(frames + pad) < frames

    def ref_in(p, i, stream, sigma):
        """The authors' x-in of forward i of pass p as rows. Their sampler carries the sound on the picture's sigma
        (comfy/ldm/minimax/model.py undoes it before the network): scaled here by our sound sigma / the picture's."""
        rows = _ref_rows(REF / f"p{p}-x-in-{int(i)}-{stream}.npy", stream, geo["patch"])
        return rows * (sigma / ref_sigmas[p][int(i)]) if stream == "audio" else rows

    def ref_clean(p, i, stream):
        """The authors' clean estimate after forward i of pass p as rows; their sound file holds 4 x the clean sound
        (the picture's shift 12 over the sound's shift 3)."""
        rows = _ref_rows(REF / f"p{p}-x0-{int(i)}-{stream}.npy", stream, geo["patch"])
        return rows * (pipeline.audio_shift / pipeline.video_shift) if stream == "audio" else rows

    def handoff(lowres_rows, *args, **kw):
        out = handoff0(lowres_rows, *args, **kw)
        held["p1"], held["up"] = lowres_rows.detach().float().cpu().clone(), out.detach().float().cpu().clone()
        if "video" in held.get("fed", ()):  # pass 2 starts from the authors' upscaled latent; ours (of their pass-1 latent) is kept above
            ref = _ref_rows(REF / "p2-up-video.npy", "video", geo["patch"])
            k = ref.shape[0]
            note = {"file": "p2-up-video.npy", "rows": [list(out.shape), list(ref.shape)], "sha256": _sha(ref)}
            req["fed_handoff"] = note
            if k > out.shape[0] or ref.shape[1:] != out.shape[1:]:
                note["result"] = "kept ours: the shapes differ"
                return out
            note.update(result="replaced", ours_pcc=round(_pcc(out[-k:].float().cpu(), ref), 6))
            out = out.clone()
            out[-k:] = ref.to(out.dtype)
        return out

    def lcm(self, i, sample, model_output, generator):
        base = lcm0(self, i, sample, model_output, generator)
        sigma, nxt = float(self.sigmas[i]), float(self.sigmas[i + 1])
        e = {"i": int(i), "rows": list(sample.shape), "sigma6": round(sigma, 6), "next6": round(nxt, 6)}
        req.setdefault("lcm", []).append(e)
        video = sample.shape[-1] == geo["vdim"] and sample.shape[0] >= geo["n1"]
        if video:
            held["pass"] = 1 if sample.shape[0] < geo["n2"] else 2
        p, stream = held.get("pass", 1), "video" if video else "audio"
        e.update({"stream": stream, "pass": p})
        try:  # what this forward saw, how far that was from the authors' x-in, and its clean estimate
            seen = sample.detach().float().cpu()
            x0 = seen + sigma * model_output.detach().float().cpu()
            np.save(ROOT / f"{held['name']}.xin.p{p}.{int(i)}.{stream}.npy", seen.numpy())
            np.save(ROOT / f"{held['name']}.x0.p{p}.{int(i)}.{stream}.npy", x0.numpy())
            ref = ref_in(p, i, stream, sigma)
            assert ref.shape == seen.shape, f"{list(ref.shape)} against {list(seen.shape)}"
            e["input"] = {"sha256": _sha(seen), "max_abs_diff": round(float((seen - ref).abs().max()), 6),
                          "pcc": round(_pcc(seen, ref), 7), "ref_abs_max": round(float(ref.abs().max()), 4)}
            e["x0"] = {"sha256": _sha(x0), "pcc_ref": round(_pcc(x0, ref_clean(p, i, stream)), 6)}
        except Exception as err:
            e["input"] = f"unread ({type(err).__name__}: {err})"[:200]
        fed = stream in held.get("fed", ())
        if nxt <= 0.0:
            e["noise"] = "none (last step)"
            if fed and p == 1:  # the upscaler and pass 2's sound start from the authors' pass-1 result
                try:
                    clean = ref_clean(p, i, stream)
                    assert clean.shape == base.shape, f"{list(clean.shape)} against {list(base.shape)}"
                    e["fed"] = {"file": f"p{p}-x0-{int(i)}-{stream}.npy", "sha256": _sha(clean)}
                    return clean.to(base.dtype)
                except Exception as err:
                    e["fed"] = f"not fed ({type(err).__name__}: {err})"[:200]
            return base
        try:  # ComfyUI draws its step noise on the packed latent, the tree on rows: take ComfyUI's
            noise = _ref_rows(REF / f"p{p}-stepnoise{int(i)}-{stream}.npy", stream, geo["patch"]).to(sample.dtype)
            k = noise.shape[0]
            assert noise.shape[1:] == sample.shape[1:] and k <= sample.shape[0] and (video or k == sample.shape[0]), \
                f"{list(noise.shape)} against {list(sample.shape)}"
            out = base.clone()
            out[-k:] = (1.0 - nxt) * (sample[-k:] + sigma * model_output[-k:]) + nxt * noise
            e.update({"noise": _sha(noise), "rows_replaced": int(k)})
        except Exception as err:
            e["noise"] = f"the tree's ({type(err).__name__}: {err})"[:200]
            out = base
        if fed:
            try:
                nxt_rows = ref_in(p, i + 1, stream, nxt)
                assert nxt_rows.shape == out.shape, f"{list(nxt_rows.shape)} against {list(out.shape)}"
                e["fed"] = {"file": f"p{p}-x-in-{int(i) + 1}-{stream}.npy", "sha256": _sha(nxt_rows),
                            "own_step_pcc": round(_pcc(out.float().cpu(), nxt_rows), 6)}
                return nxt_rows.to(out.dtype)
            except Exception as err:
                e["fed"] = f"not fed ({type(err).__name__}: {err})"[:200]
        return out

    def text_only(flavor, prompt_, keyframes):  # the card's workflow: text-only conditioning, the picture as a VAE keyframe
        out = enc0("t2va", prompt_, [])
        try:
            req["prompt"] = {"asked": flavor, "ran": "t2va (text only)", "rows": int(out[1].shape[0]),
                             "tags": [int(x) for x in torch.unique(out[1].detach().cpu()).tolist()][:8]}
        except Exception as e:
            req["prompt"] = {"asked": flavor, "ran": "t2va (text only)", "unread": type(e).__name__}
        return out

    def chosen(*args, **kw):
        out = sampler0(*args, **kw)
        req.setdefault("sampler", []).append(str(out))
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["rows"] = rows
        req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._decode_video = build, draw, decode
    ttnn.begin_trace_capture, pm.sampler, pipeline._encode_keyframes = capture, chosen, encode_kf
    pipeline._refine_schedulers = refine_schedulers
    pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step = lowres_noise, handoff, lcm
    lu.chip_shapes, lu.pad_frames = wide_shapes, wide_pad

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: needs about {need:.0f} s, {DEADLINE - time.time():.0f} s left before the job's limit (load took {load_s} s)")
            logger.warning(f"T1466 out of time: {stopped[-1]}")
            return True
        return False

    def render(token, textonly, why=""):
        name, card = f"{LABEL}-{token}", True
        env, forwards = dict(CARD if card else STREAM4), 8 if card else 4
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
        req.clear()
        held.clear()
        held.update(token=token, seed=SEED, name=name, fed=FEED[token])
        os.environ.update(env)
        if textonly:
            pipeline._encode_request_prompt = text_only
        vae.last_decode_profile = None
        host = _host()
        error = out = None
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=SEED, on_event=on_event, num_inference_steps=forwards + 1, num_frames=FRAMES,
                           height=SIZE[1], width=SIZE[0], image=Image.open(image_file).convert("RGB"))
        except Exception as e:
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in env:
                os.environ.pop(k, None)
            pipeline._encode_request_prompt = enc0
        start = marks.get("denoising", [t])[0]
        low = next((m for m in (re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines) if m), None)
        refine = next((m for m in (re.search(r"refine pass: (\d+) forwards", x) for x in lines) if m), None)
        n_low, n_ref = int(low.group(1)) if low else 0, int(refine.group(1)) if refine else 0
        lcms = req.get("lcm", [])
        swapped = [e for e in lcms if e.get("stream") == "video" and e.get("rows_replaced")]
        seen_ok = [e for e in lcms if isinstance(e.get("input"), dict)]
        fed_ok = [e for e in lcms if isinstance(e.get("fed"), dict)]
        low_in = [f"p{e['pass']}.{e['i']}.{e['stream']} {e['input']['pcc']}" for e in seen_ok
                  if e.get("stream") in FEED[token] and e["input"]["pcc"] < 0.9999]
        noise = req.get("noise", [])
        rec = {
            "name": name, "token": token, "case": "ex4", "kind": "start frame", "seed": SEED, "forwards": forwards,
            "mode": MODE[token], "fed_streams": list(FEED[token]),
            "conditioning": ("text-only prompt, the picture as a VAE keyframe (the card's workflow)" if textonly else
                             "the tree's start-frame request (picture in the prompt and as a VAE keyframe)") + why,
            "env_set_by_driver": env, "size": f"{SIZE[0]}x{SIZE[1]}", "reference": str(REF), "frames": FRAMES,
            "image": str(image_file), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "applied": applied, "four_off": four_off, "lowres_forwards": n_low, "refine_forwards": n_ref,
            "lowres_latent": low.group(3) if low else None, **req, "num_inference_steps": forwards + 1,
            "length_guard": f"let through by the driver: {FRAMES} frames is under the served minimum",
            "video_shift": pipeline.video_shift, "audio_shift": pipeline.audio_shift, "events": len(steps),
            "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": str(getattr(vae, "last_decode_profile", None))[:600], "host": host, "log": lines[:80],
        }
        diff = (req.get("sigmas_ref") or {}).get("max_abs_diff")
        replaced = [n.get("draw") for n in noise if (n.get("video") or {}).get("result") == "replaced"]
        if card:
            checks = [
                (n_low == 8 and n_ref == 3, f"{n_low} low-res and {n_ref} refine forwards ran, the card has 8 and 3"),
                (set(req.get("sampler", [])) == {"lcm"}, f"sampler {req.get('sampler')}"),
                (diff is not None and diff <= 1e-6, f"the sigma list differs from ComfyUI's: {req.get('sigmas_ref')}"),
                (replaced == ["low-res", "refine"], f"video start noise replaced at {replaced}, not at the low-res draw and the refine draw"),
                (len(swapped) == 9, f"{len(swapped)} LCM video step noises came from ComfyUI's run, not 9 (7 + 2)"),
                (len(seen_ok) == 22, f"{len(seen_ok)} of 22 step inputs (11 forwards, picture and sound) were saved and read against the authors'"),
            ]
            if FEED[token]:
                want = 10 * len(FEED[token])
                stray = [f"p{e['pass']}.{e['i']}.{e['stream']}" for e in fed_ok if e.get("stream") not in FEED[token]]
                checks += [
                    (len(fed_ok) == want, f"{len(fed_ok)} of {want} step results were replaced by the authors' (9 x-in and pass 1's clean latent a fed stream: {list(FEED[token])})"),
                    (not stray, f"step results of a stream that runs free were replaced: {stray}"),
                    (not low_in, f"fed forwards whose input PCC against the authors' x-in is under 0.9999: {low_in}"),
                ]
            if "video" in FEED[token]:
                checks.append(((req.get("fed_handoff") or {}).get("result") == "replaced", f"the hand-off was not fed: {req.get('fed_handoff')}"))
            elif req.get("fed_handoff"):
                checks.append((False, f"the hand-off was fed in a request whose picture runs free: {req.get('fed_handoff')}"))
        else:
            checks = [
                (len(steps) == 4, f"{len(steps)} forwards ran, not 4"),
                (n_low == 0 and n_ref == 0, f"{n_low} low-res and {n_ref} refine forwards ran"),
                (set(req.get("sampler", [])) == {"euler"}, f"sampler {req.get('sampler')}"),
                (replaced == ["start"], f"video start noise replaced at {replaced}"),
            ]
        rec["warnings"] = [*load_warn, *[bad for ok, bad in checks if not ok]]
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:800]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            rows = rows.detach().cpu()
            rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
            rec["latent_shape"], rec["latent_dtype"] = list(rows.shape), str(rows.dtype)
            np.save(ROOT / f"{name}.lat.npy", rows.float().numpy())  # the rows the decode took
        for key, ext in (("keyframe", "kf"), ("keyframe1", "kf1"), ("p1", "p1"), ("up", "up")):  # keyframe rows, pass 1's rows, the upscaled rows
            if held.get(key) is not None:
                np.save(ROOT / f"{name}.{ext}.npy", held[key].numpy())
                rec[f"{ext}_rows"] = {"shape": list(held[key].shape), "sha256": _sha(held[key])}
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = zlib.crc32(frames.tobytes())
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        rec["audio_sha256"] = hashlib.sha256(wave.tobytes()).hexdigest()[:16]
        rec["save_s"] = round(time.perf_counter() - end, 2)
        _append("renders.jsonl", rec)
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **{k: v for k, v in rec.items() if k != "log"}, "log": lines[:30]}, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1466 kept {name}: {rec['render_s']} s, low-res {n_low}, refine {n_ref}, sampler {sorted(set(req.get('sampler', [])))}, "
                    f"sigmas {req.get('sigmas_ref')}, latent {rec.get('latent_sha256')}, warnings {rec['warnings'] or 'none'}")

    try:
        for token in tokens:
            name = f"{LABEL}-{token}"
            if (ROOT / f"{name}.json").exists():
                continue
            if out_of_time(name, NEED[token]):
                break
            try:
                render(token, textonly=True)
            except Exception as e:
                why = f"{type(e).__name__}: {e}"[:600]
                logger.warning(f"T1466 {name} raised: {why}")
                if token in PLAN:  # no fall-back request here: the rows are of the card's request or of none
                    raise
    except KeyboardInterrupt as e:
        stopped.append(f"stopped by a signal ({e})")
        logger.warning("T1466 stopped by a signal: what is kept stays")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._decode_video = build0, draw0, decode0
        ttnn.begin_trace_capture, pm.sampler, pipeline._encode_keyframes = capture0, sampler0, kf0
        pipeline._refine_schedulers, pipeline._resolve_explicit_canvas = refine0, canvas0
        pm.lowres_noise_rows, pm.lowres_handoff_rows, pm.MiniMaxH3Scheduler.lcm_step = lowres0, handoff0, lcm0
        lu.chip_shapes, lu.pad_frames = shapes0, pad0
        policy.validate_num_frames = frames0
    missing = [f"{LABEL}-{t}" for t in PLAN if not (ROOT / f"{LABEL}-{t}.json").exists()]
    if missing:
        (ROOT / "stopped").write_text((stopped[0] if stopped else "not rendered") + f"; missing {', '.join(missing)}\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1466 job over: missing {missing or 'none'}, stopped {stopped or 'no'}")
