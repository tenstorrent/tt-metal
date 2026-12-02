"""Task #1124: the device twins of the CPU references (the authors' code), one model load a broker job.

One driver for both trees. Label <model>.<variant>: model hf (HyperFlow, 8 forwards) or lx (LightX2V, 4 forwards);
variant e = tt-metal main as it is, s = ltx-rt as served (tree defaults), d = ltx-rt with every speed default of ours
switched back (run1124.sh sets the switches). Every clip is 448x256, 124 frames, as the references (ref1124.py).
Plan tokens: c4-s42 (text only), ex4-s44 (the hedgehog start frame, already 448x256), c4-s42-vs12 (LightX2V at video shift 12), c4-s42-sol0 (as served but
H3_SOL_ATTN=0 on the request: the ltx-rt tip's HyperFlow default). The start noise of each request is compared with the
reference's saved noise (noise-*.pt of its folder) and replaced by it when it differs and the layouts fit; the record says
which. Kept per clip: lossless yuv420p frames, waveform, the rows given to the decode, the latents after each forward
(variants d and e), the grid, the attention pattern each forward ran and a record json (written last: marks the clip kept).
From tt-project/t1122/drive_t1122e.py (main) and drive_t1122.py / t1110/drive_t1110.py (ltx-rt). Copied into the tree for
one broker job and removed after; never on a code branch.
"""

from __future__ import annotations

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
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache

ROOT = Path(os.environ["T1124_ROOT"])
DEADLINE = float(os.environ["T1124_DEADLINE"])
LABEL = os.environ["T1124_LABEL"]  # <hf|lx>.<s|d|e>
MODEL, VARIANT = LABEL.split(".")
MAIN = VARIANT == "e"
JOB = os.environ.get("T1124_JOB", "")
TREE = os.environ.get("T1124_SHA", "")
COLLECT = os.environ.get("T1124_COLLECT") == "1"
A = "/home/smarton/models/lightx2v-h3-turbo/"
# steps: what the driver passes as num_inference_steps (None: the adapter's own grid), as in t1108
ARMS = {
    "hf": dict(name="HyperFlow", lora=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0, forwards=8, steps=None),
    "lx": dict(name="LightX2V", lora=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=3.0, forwards=4, steps=5),
}
M = ARMS[MODEL]
WIDTH, HEIGHT, FRAMES = 448, 256, 124
D = Path("/home/smarton/fasth3/data/t1124")
CASES = {"c4": dict(prompt=D / "c4-prompt.txt", image=None), "ex4": dict(prompt=D / "ex4-prompt.txt", image=D / "ex4-first-448x256.png")}
REFS = {("hf", "c4"): "ref-r1", ("lx", "c4"): "ref-r3", ("lx", "ex4"): "ref-ex4-lx", ("hf", "ex4"): "ref-ex4-hf"}
TIMES = ROOT / "times.json"
ATTRS = ("task", "video_shift", "audio_shift", "coresident", "vae_residency_mode", "trace_denoise", "bucket_denoise", "dynamic_length",
         "encoder_dynamic_length", "agmm_mode", "trace_audio", "bucket_ladder", "vae_output_type", "dit_fsdp", "max_sequence_length",
         "transformer_subfolder", "lora_strength")
KEEP = ("packed sequence", "adaLN tables", "attention: ", "anchors=", "keyframe", "ignored", "low-res", "lowres", "LoFi", "fidelity",
        "hyperflow", "turbo adapter", "step cache", "skipped", "canvas", "Sol")


def clip_of(token):
    m = re.fullmatch(r"(c4|ex4)-s(\d+)(-sol0|-vs12)?", token)
    assert m, f"plan token {token!r}"
    assert not (m.group(3) == "-sol0" and MAIN), "sol0 is an ltx-rt request switch"
    assert not (m.group(3) == "-vs12" and MODEL != "lx"), "vs12 is LightX2V's second video shift"
    prompt = CASES[m.group(1)]["prompt"].read_text().strip()
    return {"name": f"{LABEL}-{token}", "token": token, "case": m.group(1), "seed": int(m.group(2)), "sol0": m.group(3) == "-sol0",
            "video_shift": 12.0 if m.group(3) == "-vs12" else M["video_shift"],
            "frames": FRAMES, "forwards": M["forwards"], "prompt": prompt, "image": CASES[m.group(1)]["image"]}


def plan():
    out = []
    for key, required in (("T1124_PLAN", True), ("T1124_OPT", False)):
        out += [(clip_of(t), required) for t in os.environ.get(key, "").split(",") if t and t != "-"]
    assert out and len({c["name"] for c, _ in out}) == len(out), "empty plan or a token twice"
    return out


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, **rec}
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")


def _times():
    return json.loads(TIMES.read_text()) if TIMES.exists() else {}


def _set_time(key, value):
    times = _times()
    times[key] = round(float(value), 1)
    TIMES.write_text(json.dumps(times) + "\n")


def _plain(v):
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return str(v)


def _switches():
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "TT_DIT_"))}


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "mem_available_mb": mem.get("MemAvailable"), "mem_free_mb": mem.get("MemFree")}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


# ---- the load: main's own paths, nothing large written (as t1108) -----------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, *, model_name, subfolder, parallel_config, mesh_shape, mesh_device, dtype="bf16", is_fsdp=False, get_torch_state_dict=None, create_cache=True):
    kw = dict(model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape, mesh_device=mesh_device,
              dtype=dtype, is_fsdp=is_fsdp, get_torch_state_dict=get_torch_state_dict, create_cache=create_cache)
    kind = next((k for k in ("transformer", "text_encoder") if subfolder.startswith(k)), None)
    if kind is None or tt_model.is_loaded() or get_torch_state_dict is None or not create_cache:
        return _orig_load_model(tt_model, **kw)  # a small leaf: main's own path
    cache_dir = cache.model_cache_dir(model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape,
                                      mesh_device=mesh_device, dtype=dtype, is_fsdp=is_fsdp, required=False)
    on_disk = cache_dir is not None and cache._cache_is_complete(cache_dir)
    if kind == "text_encoder" and not on_disk:
        raise RuntimeError(f"t1124: no complete text encoder leaf at '{cache_dir}'; this job writes no large leaf")
    t0 = time.perf_counter()
    logger.info(f"T1124 load '{subfolder}': {'from its leaf' if on_disk else 'converted in memory, no leaf written'} ({_left():.0f} s left)")
    out = _orig_load_model(tt_model, **(kw if on_disk else kw | {"create_cache": False}))
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    loads.append(rec)
    _append("setup.jsonl", rec)
    logger.info(f"T1124 load: {json.dumps(rec)}")
    return out


# ---- the clips --------------------------------------------------------------------------------------------------------


def _host_tensor(x):
    if not isinstance(x, torch.Tensor):
        x = pm.local_device_to_torch(x)
    return x.detach().float().cpu().clone()


def _sha(x):
    return hashlib.sha256(x.float().contiguous().numpy().tobytes()).hexdigest()[:16]


def _same_noise(c, out, patch_size):
    """Compare the drawn (condition, video rows, audio rows) with the reference's saved noise; replace what differs when
    the layouts fit. Returns (out, what happened)."""
    # the start noise depends on seed and layout only, so the other model's reference of the same case holds the same
    # draws: used while this model's own reference has not saved its noise yet
    refs = [D / REFS[(m, c["case"])] for m in (MODEL, "lx" if MODEL == "hf" else "hf")]
    ref = next((r for r in refs if (r / "noise-audio.pt").exists()), refs[0])
    note = {"reference": ref.name, "video": _sha(out[1]), "audio": _sha(out[2])}
    if not (ref / "noise-audio.pt").exists():
        return out, note | {"result": "no reference file yet"}
    cond, video, audio = out
    rv = pm.patchify_video_latents(torch.load(ref / "noise-video.pt").float(), patch_size)
    ra = torch.load(ref / "noise-audio.pt").float()
    note |= {"ref_video": _sha(rv), "ref_audio": _sha(ra)}
    parts = {"video": rv.shape == video.shape and torch.equal(rv, video.float()), "audio": ra.shape == audio.shape and torch.equal(ra, audio.float())}
    has_cond = isinstance(cond, torch.Tensor) and cond.numel() > 0
    if has_cond != (ref / "noise-condition.pt").exists():
        parts["condition"] = f"ours draws condition noise: {has_cond}; the reference saved one: {not has_cond}"
    elif has_cond:
        try:
            rc = pm.patchify_video_latents(torch.load(ref / "noise-condition.pt").float(), patch_size)
            parts["condition"] = rc.numel() == cond.numel() and torch.equal(rc.reshape(cond.shape), cond.float())
            if not parts["condition"] and rc.numel() == cond.numel():
                parts["condition_same_values"] = bool(torch.equal(rc.flatten().sort().values, cond.float().flatten().sort().values))
                cond = rc.reshape(cond.shape).to(cond.dtype)
                parts["condition"] = "replaced"
        except Exception as e:  # noqa: BLE001
            parts["condition"] = f"{type(e).__name__}: {e}"[:200]
    note["parts"] = parts
    if all(v is True for v in parts.values()):
        return out, note | {"result": "equal"}
    cond_ok = parts.get("condition", True) in (True, "replaced")
    if rv.shape == video.shape and ra.shape == audio.shape and cond_ok:
        return (cond, rv.to(video.dtype), ra.to(audio.dtype)), note | {"result": "replaced by the reference's"}
    if rv.shape == video.shape and ra.shape == audio.shape:
        return (cond, rv.to(video.dtype), ra.to(audio.dtype)), note | {"result": "other noise (condition); video and audio the reference's"}
    return out, note | {"result": "other noise", "shapes": [list(rv.shape), list(video.shape), list(ra.shape), list(audio.shape)]}


def _render(pipeline, c, req):
    name = c["name"]
    req.clear()
    req["clip"] = c
    steps, marks, lines, dumps = [], {}, [], []
    env = {"H3_SOL_ATTN": "0"} if c["sol0"] else {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = time.perf_counter()
        if kind == "DenoiseStep":
            steps.append(now)
            _append("progress.jsonl", {"name": name, "step": len(steps), "sigma": float(getattr(ev, "sigma", float("nan"))), "t": round(now - t, 3)})
            if VARIANT in "de":  # the latents after this forward, beside the reference's forwardNN.pt
                try:
                    dumps.append(_host_tensor(pipeline._tt_video.value))
                except Exception as e:  # noqa: BLE001
                    req["dump_error"] = f"{type(e).__name__}: {e}"[:300]
        elif hasattr(ev, "name"):
            marks.setdefault(ev.name, []).append(now)

    kwargs = {"num_inference_steps": M["steps"]} if MAIN and M["steps"] else {} if MAIN else {"num_inference_steps": M["forwards"] + 1}
    if c["image"]:
        kwargs["image"] = Image.open(c["image"]).convert("RGB")
    sink = logger.add(lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None, level="INFO")
    os.environ.update(env)
    shift_was = pipeline.video_shift  # both trees read it when a request builds its grids
    pipeline.video_shift = c["video_shift"]
    try:
        try:
            asked = str(pipeline._requested_sol_schedule()) if hasattr(pipeline, "_requested_sol_schedule") else "None"
        except Exception as e:  # noqa: BLE001
            asked = f"unknown: {type(e).__name__}"
        out = pipeline(c["prompt"], seed=c["seed"], on_event=on_event, num_frames=c["frames"], height=HEIGHT, width=WIDTH, **kwargs)
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        frames = np.ascontiguousarray(video)
    finally:
        logger.remove(sink)
        pipeline.video_shift = shift_was
        for k in env:
            os.environ.pop(k, None)
    end = time.perf_counter()
    section = next((n for n in ("denoising", "denoise") if n in marks), None)
    start = marks[section][0] if section else (steps[0] if steps else end)
    step_s = [round(y - x, 3) for x, y in zip([start, *steps], steps)] if section else [round(y - x, 3) for x, y in zip(steps, steps[1:])]
    dense = req.get("dense_steps")
    schedule = str(getattr(pipeline, "_sol_schedule", None))
    if MAIN:
        pattern, lofi = "d" * len(steps), None
    else:
        # no Sol schedule: the dense ring ran every forward (the dense-step hook answers False there, as it has no schedule)
        pattern = "d" * len(steps) if schedule == "None" else "".join("d" if x else "s" for x in dense[-len(steps):]) if dense else "unknown"
        try:
            lofi = bool(pipeline._ring_matmul_lofi("image" if c["image"] else "text", pm.video_latent_num_frames(c["frames"])))
        except Exception as e:  # noqa: BLE001
            lofi = f"unknown: {type(e).__name__}"
    noise = req.get("noise", {})
    rec = {
        "name": name, "token": c["token"], "case": c["case"], "kind": "start frame" if c["image"] else "text", "seed": c["seed"],
        "forwards": len(steps), "variant": VARIANT, "request_env": env, "video_shift": c["video_shift"], "audio_shift": M["audio_shift"], "size": f"{WIDTH}x{HEIGHT}", "frames": c["frames"],
        "prompt_sha256": hashlib.sha256(c["prompt"].encode()).hexdigest()[:12], "prompt_chars": len(c["prompt"]), "adapter": M["lora"],
        "image": str(c["image"]) if c["image"] else None, "pattern_ran": pattern, "dense_calls": dense, "sol_schedule": schedule,
        "sol_asked": asked, "ring_matmul_lofi": lofi, "noise": noise, "noise_draws": req.get("draws", 0), "video_sigmas": req.get("video_sigmas"),
        "audio_sigmas": req.get("audio_sigmas"), "num_inference_steps": kwargs.get("num_inference_steps"),
        "decode_geometry": req.get("decode_geometry"), "dump_error": req.get("dump_error"), "rows_error": req.get("rows_error"),
        "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3), "step_s": step_s,
        "step_s_from": "denoise section" if section else "gaps between forwards",
        "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
        "host": _host(), "tree": TREE, "pipeline": type(pipeline).__name__, "switches": _switches(), "lines": lines[:60],
        "warnings": [w for w in (None if len(steps) == M["forwards"] else f"{len(steps)} forwards",
                                 None if noise.get("result") in ("equal", "replaced by the reference's") else f"noise: {noise.get('result')}") if w],
        "sampling_rate": int(out.sampling_rate), "fps": float(out.fps), "video_format": str(getattr(out, "video_format", None)),
    }
    frames.tofile(ROOT / f"{name}.yuv")
    rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
    rec["crc32"] = _crc(frames)
    wave = out.audio[0]
    wave = wave.detach().cpu().float().numpy() if hasattr(wave, "detach") else np.asarray(wave, dtype=np.float32)
    np.save(ROOT / f"{name}.aud.npy", wave)
    if dumps:
        torch.save(dumps, ROOT / f"{name}.fwd.pt")
    _append("renders.jsonl", rec)
    tmp = ROOT / f"{name}.json.tmp"
    tmp.write_text(json.dumps({"job": JOB, "label": LABEL, **rec}, indent=1))
    os.replace(tmp, ROOT / f"{name}.json")  # the record marks the clip as kept
    logger.info(f"T1124 clip {name}: {rec['render_s']} s, forwards {rec['step_s']}, pattern {pattern}, noise {noise.get('result')}, warnings {rec['warnings'] or 'none'}")
    return end - t


def _run(mesh_device):
    clips = plan()
    todo = [(c, r) for c, r in clips if not (ROOT / f"{c['name']}.json").exists()]
    if not todo:
        return
    common = dict(mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"), task="t2va",
                  vae_output_type="yuv420", warmup=False, **({"dit_fsdp": False} if MAIN else {}))
    if MAIN:
        cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=M["lora"], lora_strength=1.0, video_shift=M["video_shift"], audio_shift=M["audio_shift"])
    finally:
        cache.load_model = _orig_load_model
    setup = {"kind": "load", "load_s": round(time.perf_counter() - t0, 3), "loads": loads, "tree": TREE, "arm": M, "pipeline": type(pipeline).__name__,
             "dit_weight_mode": pipeline._dit_weight_mode(), **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
             "hyperflow": getattr(pipeline, "hyperflow", None) is not None, "switches": _switches(), "host": _host()}
    if not MAIN:
        try:
            from models.tt_dit.pipelines.minimax_h3 import policy
            setup |= {"sol_preset": str(pipeline._sol_preset()), "sol_presets": {k: str(v) for k, v in policy.SOL_PRESETS.items()},
                      "sol_default_on": {k: v for k, v in policy.SOL_DEFAULT_ON.items()}, "sol_default_on_text": dict(policy.SOL_DEFAULT_ON_TEXT),
                      "lowres_cell_at_this_size": [list(map(str, k)) for k in pm.LOWRES_DEFAULTS if tuple(k[1:4]) == (FRAMES, HEIGHT, WIDTH)]}
        except Exception as e:  # noqa: BLE001
            setup["policy_error"] = f"{type(e).__name__}: {e}"[:300]
    _append("setup.jsonl", setup)
    logger.info(f"T1124 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'}, default=str)[:3000]}")

    req = {}
    draw0, build0, decode0 = pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video
    dense0 = getattr(pipeline, "_is_sol_dense_step", None)

    def draw(generator, **kw):
        out = draw0(generator, **kw)
        req["draws"] = req.get("draws", 0) + 1
        if req["draws"] > 1 or "clip" not in req:  # ltx-rt draws again for a second stage: only the request's first draw is the start noise
            return out
        try:
            out, req["noise"] = _same_noise(req["clip"], out, kw["patch_size"])
        except Exception as e:  # noqa: BLE001
            req["noise"] = {"result": f"compare failed: {type(e).__name__}: {e}"[:300]}
        return out

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 6) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 6) for x in audio_scheduler.sigmas]
        return scheduler, audio_scheduler

    def dense_step(step, *args, **kw):
        out = dense0(step, *args, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        return out

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        try:
            req["decode_geometry"] = [int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows)]
            torch.save({"rows": _host_tensor(rows), "geometry": req["decode_geometry"]}, ROOT / f"{req['clip']['name']}.rows.pt")
        except Exception as e:  # noqa: BLE001
            req["rows_error"] = f"{type(e).__name__}: {e}"[:300]
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pm.draw_request_latents, pipeline._build_schedulers, pipeline._decode_video = draw, build, decode
    pipeline._resolve_explicit_canvas = lambda height, width: (height, width)  # 448x256 as asked, as task 1110
    if dense0 is not None:
        pipeline._is_sol_dense_step = dense_step
    rendered = 0
    try:
        for c, required in todo:
            # the first clip of a process compiles or loads every program (what it compiles stays for the next job): it starts
            # with whatever time is left; a later clip only when it fits (the last warm clip's time + 20 s, else 60 s)
            need = 40.0 if rendered == 0 else _times().get("clip_s", 40.0) + 20
            if _left() < need:
                if required:
                    raise OutOfTime(f"{c['name']}: {_left():.0f} s left, the clip needs about {need:.0f} s")
                logger.info(f"T1124 optional {c['name']} left out: {_left():.0f} s left, needs about {need:.0f} s")
                continue
            clip_s = _render(pipeline, c, req)
            rendered += 1
            _set_time("clip_s" if rendered > 1 else "first_clip_s", clip_s)
    finally:
        pm.draw_request_latents = draw0


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1124(mesh_device):
    if COLLECT:
        logger.info(f"T1124 collect: {LABEL}, {[c['name'] for c, _ in plan()]}")
        return
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    (ROOT / "done").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1124 stopped: {type(e).__name__}: {e}")
    missing = [c["name"] for c, required in plan() if required and not (ROOT / f"{c['name']}.json").exists()]
    if not missing:
        (ROOT / "done").write_text("0\n")
    logger.info(f"T1124 end: required clips missing {missing or 'none'}")
