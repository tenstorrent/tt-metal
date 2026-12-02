# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1108 device job: does the background get repainted on tt-metal main? Start-frame jobs (i2v: `image=` only) with
sound, 10 s (243 frames) at 1344x768, LTX case ex4 (the hedgehog at the garden-centre counter), seeds 42, 43, 44, from
a plain tt-metal main build (no ltx-rt change, no edit under models/ or ttnn/). One arm (T1108_LABEL) a job:
  m025  Mystic 0.25 (/home/sulphur/models/v1/v1tm025.safetensors), 8 forwards (num_inference_steps 9)
  v1t   10Eros-Max Turbo (/home/sulphur/models/v1/v1t.safetensors), 8 forwards (num_inference_steps 9)
  hf    HyperFlow adapter on base H3, 8 forwards (the adapter's own grid)
  lx    LightX2V adapter on base H3, 4 forwards (num_inference_steps 5, video shift 6)
Main's own pipeline at main's own 4x8 defaults (task t2va with image=, dynamic length, eager, all-dense attention),
dit_fsdp=False, yuv420, warmup=False. The frame is handed over as the served start-frame request does it: the picture
as RGB to `pipeline(prompt, image=...)` with height and width given, so `prepare_keyframe_image(..., stretch=True)`
stretches it to the canvas. The seed is the call's `seed=`: `draw_request_latents` with
torch.Generator().manual_seed(seed), the same code on main and on ltx-rt.

m025 and v1t: main has no loader for these files (ComfyUI pruned layout). The driver hands main's own conversion a
state dict in base H3's layout instead, built on the CPU by repack1108.py (see there): a subclass overrides
`_read_safetensors` for the transformer and `_dit_weight_mode` (the cache leaf's name). Nothing else of main is
replaced. hf and lx: main's own MiniMaxH3TurboPipeline, as task #1060 ran it.

One model load per job, nothing large written: a transformer or text encoder leaf that is complete on disk is loaded
by main's own path; a transformer with no leaf is converted in memory by main's own path with create_cache=False (the
data folder is near its limit); a text encoder with no leaf stops the job. A job renders the seeds that have no clip
yet, so a cut job is continued by the next one (the kernel cache it filled stays).

Per kept clip: the start noise's sha256 (video and audio rows, float32 bytes; the rows themselves once per seed in
noise/); the decoded yuv420p frames raw in frames/<clip>.yuv; the waveform in frames/<clip>.audio.npy; <clip>.mp4 by
main's own exporter (it marks the clip as kept, so a rerun resumes). The stream export (x264 veryfast crf 17) of these
frames is made afterwards on the CPU.
Copied into the main worktree for one broker job, removed after; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
from PIL import Image, ImageOps

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

sys.path.insert(0, os.environ["T1108_DIR"])
import repack1108  # noqa: E402

ROOT = Path(os.environ["T1108_ROOT"])
DEADLINE = float(os.environ["T1108_DEADLINE"])
MODEL = os.environ["T1108_LABEL"]
JOB = os.environ.get("T1108_JOB", "")
A = "/home/smarton/models/lightx2v-h3-turbo/"
# steps: what the driver passes as num_inference_steps (None: the adapter's own grid)
ARMS = {
    "m025": dict(name="Mystic 0.25", repack="/home/sulphur/models/v1/v1tm025.safetensors", tag="mystic025unfold", forwards=8, steps=9),
    "v1t": dict(name="10Eros-Max Turbo", repack="/home/sulphur/models/v1/v1t.safetensors", tag="v1tunfold", forwards=8, steps=9),
    "hf": dict(name="HyperFlow", lora=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0, forwards=8, steps=None),
    "lx": dict(name="LightX2V", lora=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=3.0, forwards=4, steps=5),
}
M = ARMS[MODEL]
INPUTS = Path("/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4")
PROMPT = (INPUTS / "prompt.txt").read_text().split("Generated video:", 1)[1].strip()
REQUEST = dict(num_frames=243, height=768, width=1344)
SEEDS = (42, 43, 44)
TIMES = ROOT / "times.json"
ATTRS = (
    "task",
    "video_shift",
    "audio_shift",
    "coresident",
    "vae_residency_mode",
    "trace_denoise",
    "bucket_denoise",
    "dynamic_length",
    "encoder_dynamic_length",
    "agmm_mode",
    "trace_audio",
    "bucket_ladder",
    "vae_output_type",
    "dit_fsdp",
    "max_sequence_length",
    "transformer_subfolder",
    "lora_strength",
)


def clip_name(seed):
    return f"main-{MODEL}-ex4-s{seed}"


class RepackOnMain(pm.MiniMaxH3Pipeline):
    """Main's pipeline, unchanged but for where the transformer's state dict comes from and its cache leaf's name."""

    def _dit_weight_mode(self):
        return f"{super()._dit_weight_mode()}_{M['tag']}"

    def _read_safetensors(self, subfolder):
        if subfolder != self.transformer_subfolder:
            return super()._read_safetensors(subfolder)
        state, info = repack1108.repack(log=logger.info, path=M["repack"])
        _append("prep.jsonl", {"kind": "repack", **info})
        return state


class OutOfTime(Exception):
    pass


def _term(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "model": MODEL, **rec}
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


# ---- the load: main's own paths, nothing large written ------------------------------------------------------------

loads = []
_orig_load_model = cache.load_model


def _load_model(tt_model, *, model_name, subfolder, parallel_config, mesh_shape, mesh_device, dtype="bf16", is_fsdp=False, get_torch_state_dict=None, create_cache=True):
    kw = dict(
        model_name=model_name,
        subfolder=subfolder,
        parallel_config=parallel_config,
        mesh_shape=mesh_shape,
        mesh_device=mesh_device,
        dtype=dtype,
        is_fsdp=is_fsdp,
        get_torch_state_dict=get_torch_state_dict,
        create_cache=create_cache,
    )
    kind = next((k for k in ("transformer", "text_encoder") if subfolder.startswith(k)), None)
    if kind is None or tt_model.is_loaded() or get_torch_state_dict is None or not create_cache:
        return _orig_load_model(tt_model, **kw)  # a small leaf: main's own path
    cache_dir = cache.model_cache_dir(
        model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape, mesh_device=mesh_device, dtype=dtype, is_fsdp=is_fsdp, required=False
    )
    on_disk = cache_dir is not None and cache._cache_is_complete(cache_dir)
    if kind == "text_encoder" and not on_disk:
        raise RuntimeError(f"t1108: no complete text encoder leaf at '{cache_dir}'; this job writes no large leaf")
    t0 = time.perf_counter()
    logger.info(f"t1108 load '{subfolder}': {'from its leaf' if on_disk else 'converted in memory, no leaf written'} ({_left():.0f} s left)")
    out = _orig_load_model(tt_model, **(kw if on_disk else kw | {"create_cache": False}))
    rec = {"kind": "load_model", "subfolder": subfolder, "cache_dir": str(cache_dir), "from_leaf": on_disk, "seconds": round(time.perf_counter() - t0, 1)}
    loads.append(rec)
    _append("prep.jsonl", rec)
    logger.info(f"t1108 load: {json.dumps(rec)}")
    return out


# ---- the clips ---------------------------------------------------------------------------------------------------


def _save_noise(seed, out, kw):
    """The request's start noise: what `draw_request_latents` returned for torch.Generator().manual_seed(seed); the
    rows themselves once per seed."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {"model": MODEL, "seed": seed, "generator": "torch.Generator().manual_seed(seed)", "request": REQUEST, "tree": os.environ.get("T1108_SHA")}
    meta["draw_kwargs"] = {k: _plain(v) for k, v in kw.items() if isinstance(v, (int, float, str, tuple, list))}
    sums = {}
    for part, rows in (("video", out[1]), ("audio", out[2])):
        a = np.ascontiguousarray(rows.float().numpy())
        sums[part] = hashlib.sha256(a.tobytes()).hexdigest()
        meta[part] = {"file": f"{MODEL}-s{seed}-{part}.npy", "shape": list(a.shape), "dtype": str(a.dtype), "sha256_of_bytes": sums[part]}
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
    (folder / f"{MODEL}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _render(pipeline, seed, name, req, image, first):
    req.clear()
    req["seed"] = seed
    steps, marks = [], {}
    t = time.perf_counter()

    def on_event(ev):
        kind = type(ev).__name__
        now = round(time.perf_counter() - t, 3)
        rec = {"clip": name, "kind": kind, "t": now}
        if kind == "DenoiseStep":
            rec.update(step=ev.step, total=ev.total, sigma=float(ev.sigma))
            steps.append({"step": ev.step, "total": ev.total, "sigma": float(ev.sigma), "t": now})
        elif hasattr(ev, "name"):
            rec["name"] = ev.name
            marks[f"{ev.name}:{'start' if kind == 'SectionStart' else 'end'}"] = now
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")

    kwargs = {} if M["steps"] is None else {"num_inference_steps": M["steps"]}
    out = pipeline(PROMPT, seed=seed, on_event=on_event, image=image, **kwargs, **REQUEST)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": "ex4",
        "mode": "start frame only (image=)",
        "seed": seed,
        "forwards": M["forwards"],
        "steps_passed": M["steps"],
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "first_clip_of_process": first,
        "call_s": round(call_s, 3),
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "frames_shape": list(video.shape),
        "frames_dtype": str(video.dtype),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "host": _host(),
    }
    (ROOT / "frames").mkdir(exist_ok=True)
    video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
    os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
    os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    t1 = time.perf_counter()
    export_video_audio_yuv(video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate))
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
    logger.info(f"t1108 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t


def _run(mesh_device):
    names = [clip_name(s) for s in SEEDS]
    if all((ROOT / f"{n}.mp4").exists() for n in names):
        (ROOT / "done").write_text("all clips exist\n")
        return
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        if "repack" in M:
            pipeline = RepackOnMain.create_pipeline(**common)
        else:
            pipeline = MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=M["lora"], lora_strength=1.0, video_shift=M["video_shift"], audio_shift=M["audio_shift"])
    finally:
        cache.load_model = _orig_load_model
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": loads,
        "tree": os.environ.get("T1108_SHA"),
        "arm": M,
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(f"t1108 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    # as the request path does before `prepare_keyframe_image`: EXIF-transposed, RGB
    image = ImageOps.exif_transpose(Image.open(INPUTS / "first.jpg")).convert("RGB")
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req and "noise_sha256" not in req:  # the request's own draw is the first one
            try:
                req["noise_sha256"] = _save_noise(req["seed"], out, kw)
            except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    pm.draw_request_latents = draw
    rendered = 0
    try:
        for seed, name in zip(SEEDS, names):
            if (ROOT / f"{name}.mp4").exists():
                continue
            # the first clip of a process compiles or loads every program, and what it compiles stays for the next
            # job: it starts with whatever time is left; a later clip only when it fits
            # no warm clip of this arm on record: on main one took 20.8-26.9 s at 8 forwards (jobs 017, 036) and 16.8 s
            # at 4 (job 053)
            need = 40.0 if rendered == 0 else _times().get("clip_s", 10.0 + 2.25 * M["forwards"]) + 20
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            clip_s = _render(pipeline, seed, name, req, image, rendered == 0)
            rendered += 1
            _set_time("clip_s" if rendered > 1 else "first_clip_s", clip_s)
    finally:
        pm.draw_request_latents = draw0
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1108(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"t1108 stopped: {type(e).__name__}: {e}")
