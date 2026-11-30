# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""t1060 device job: bug hunt row 2. HyperFlow (8 forwards) and LightX2V v1.3 (4 forwards) from a plain tt-metal main
build (no ltx-rt change), main's own Turbo pipeline run as main's own test runs it (task t2va, dit_fsdp=False, yuv420,
main's 4x8 preset: dynamic length, eager, all-dense attention, agmm balanced), warmup=False. Text jobs with sound, 10 s
(243 frames) at 1344x768, the hedgehog slow-camera prompt (cases.json, case 4, wording s4), seeds 42 and 43: the same
request, adapters, shifts and step counts as row 1's driver (tt-project/t1059/drive_t1059.py) on ltx-rt.

T1060_LABEL = hf | lx. One model load per job.

Main's weight cache is its own folder and starts cold. One conversion plus its write does not fit a 600 s job and
main's loader cannot resume a cut write, so a job that starts without `weights.ready` is a weights job: for the
transformer and the text encoder it runs main's own conversion (`load_torch_state_dict`), then writes the leaf one
tensor at a time with main's own `Parameter.save`, skipping tensors an earlier cut job wrote, and marks the leaf
complete as main does. A leaf that is already complete is not loaded in a weights job. Such a job renders nothing.
A job that starts with `weights.ready` touches no loader: main's own load path, order and code run untouched; the
driver only observes (start noise, events).

Per kept clip: the start noise (video and audio rows, float32 .npy, sha256 of the bytes, as row 1 saves it) in noise/;
the decoded yuv420p frames raw in frames/<clip>.yuv; the waveform in frames/<clip>.audio.npy; <clip>.mp4 by main's own
exporter (veryfast crf 23; it marks the clip as kept, so a rerun resumes). The lossless and /v1 exports of these frames
are made afterwards on the CPU with ltx-rt's exporter, the one row 1 uses.
Copied into the main worktree for one broker job, removed after; never on a code branch.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import pytest
from loguru import logger

import ttnn
from models.tt_dit.layers.module import Module
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1060_ROOT"])
DEADLINE = float(os.environ["T1060_DEADLINE"])
MODEL = os.environ["T1060_LABEL"]
CASES = json.loads(Path(os.environ["T1060_CASES"]).read_text())
JOB = os.environ.get("T1060_JOB", "")
REQUEST = dict(num_frames=243, height=768, width=1344)
SEEDS = (42, 43)
A = "/home/smarton/models/lightx2v-h3-turbo/"
# steps: what the driver passes as num_inference_steps (None: the adapter's own grid). The same table as row 1's.
MODELS = {
    "hf": dict(lora=A + "minimax_h3_hyperflow_8step_v1.0.safetensors", video_shift=12.0, audio_shift=3.0, forwards=8, steps=None),
    "lx": dict(lora=A + "minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors", video_shift=6.0, audio_shift=3.0, forwards=4, steps=5),
}
M = MODELS[MODEL]
READY = ROOT / "weights.ready"
TIMES = ROOT / "times.json"
CONVERT_S = {"transformer": 300.0, "text_encoder": 350.0}  # first guesses; the measured time replaces them
ATTRS = (
    "video_shift",
    "audio_shift",
    "lora_strength",
    "coresident",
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
    "merged_targets",
)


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


# ---- weights job: main's conversion, a write that resumes -------------------------------------------------------

prep = {"skipped": [], "converted": []}
_orig_load_model = cache.load_model


def _save_resumable(module, directory, prefix, stats):
    """`Module.save` with the same walk, names and `Parameter.save`, but a tensor already on disk is kept and each
    tensor reaches its name only once it is whole (written in .part/, then renamed)."""
    directory.mkdir(parents=True, exist_ok=True)
    for name, child in module.named_children():
        if type(child).save is not Module.save:  # a module with its own save writes itself, every time
            child.save(directory, prefix=f"{prefix}{name}.")
            stats["own_save"] += 1
        else:
            _save_resumable(child, directory, f"{prefix}{name}.", stats)
    part = directory / ".part"
    for name, parameter in module.named_parameters():
        fname = f"{prefix}{name}.tensorbin"
        if (directory / fname).exists():
            stats["kept"] += 1
            continue
        if _left() < 12:
            raise OutOfTime(f"the write of {directory.parent.name} is cut at {stats['kept'] + stats['written']} tensors; the next job goes on")
        part.mkdir(exist_ok=True)
        for old in part.iterdir():
            old.unlink()
        parameter.save(part / fname)
        for f in sorted(part.iterdir(), key=lambda p: p.name == fname):  # the tensor's own name last
            stats["bytes"] += f.stat().st_size
            os.replace(f, directory / f.name)
        stats["written"] += 1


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
    kind = next((k for k in CONVERT_S if subfolder.startswith(k)), None)
    if kind is None or tt_model.is_loaded() or get_torch_state_dict is None or not create_cache or type(tt_model).save is not Module.save:
        return _orig_load_model(tt_model, **kw)  # a small leaf: main's own path
    cache_dir = cache.model_cache_dir(
        model_name=model_name, subfolder=subfolder, parallel_config=parallel_config, mesh_shape=mesh_shape, mesh_device=mesh_device, dtype=dtype, is_fsdp=is_fsdp, required=False
    )
    if cache_dir is None:
        return _orig_load_model(tt_model, **kw)
    if cache._cache_is_complete(cache_dir):
        prep["skipped"].append(subfolder)
        logger.info(f"t1060 weights job: '{subfolder}' is complete on disk; not loaded in this job")
        _append("prep.jsonl", {"kind": "skip", "subfolder": subfolder, "cache_dir": str(cache_dir)})
        return None
    est = _times().get(f"convert_s:{kind}", CONVERT_S[kind])
    if prep["converted"] and _left() < est + 45:
        raise OutOfTime(f"{kind}: {_left():.0f} s left, its conversion takes about {est:.0f} s; the next job starts with it")
    logger.info(f"t1060 weights job: converting '{subfolder}' ({_left():.0f} s left)")
    t0 = time.perf_counter()
    state = get_torch_state_dict()  # main's own two steps, timed apart: the state dict on the host, then its conversion
    state_s = time.perf_counter() - t0
    tt_model.load_torch_state_dict(state)
    del state
    ttnn.distributed_context_barrier()
    convert_s = time.perf_counter() - t0
    _set_time(f"convert_s:{kind}", convert_s)
    logger.info(f"t1060 weights job: '{subfolder}' converted in {convert_s:.1f} s; writing to '{cache_dir}' ({_left():.0f} s left)")
    stats = dict(written=0, kept=0, bytes=0, own_save=0)
    t1 = time.perf_counter()
    complete = False
    try:
        _save_resumable(tt_model, cache_dir, "", stats)
        complete = True
    finally:
        save_s = time.perf_counter() - t1
        rec = {"kind": "convert", "subfolder": subfolder, "cache_dir": str(cache_dir), "convert_s": round(convert_s, 1), "state_s": round(state_s, 1), "save_s": round(save_s, 1), **stats, "complete": complete}
        _append("prep.jsonl", rec)
        logger.info(f"t1060 weights job: {json.dumps(rec)}")
    part = cache_dir / ".part"
    if part.is_dir() and not any(part.iterdir()):
        part.rmdir()
    cache._mark_cache_complete(cache_dir)
    prep["converted"].append(subfolder)
    return None


# ---- the clips ---------------------------------------------------------------------------------------------------


def _save_noise(seed, out, kw):
    """The request's start noise, once per seed, in row 1's format: what `draw_request_latents` returned for
    torch.Generator().manual_seed(seed)."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {"model": MODEL, "seed": seed, "generator": "torch.Generator().manual_seed(seed)", "request": REQUEST, "tree": os.environ.get("T1060_SHA")}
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


def _render(pipeline, seed, name, req):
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
    out = pipeline(CASES["4"]["video_prompt"], seed=seed, on_event=on_event, **kwargs, **REQUEST)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "seed": seed,
        "forwards": M["forwards"],
        "steps_passed": M["steps"],
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256"),
        "noise_error": req.get("noise_error"),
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
    logger.info(f"t1060 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t


def _run(mesh_device):
    names = [f"main-{MODEL}-c4-s{seed}" for seed in SEEDS]
    if all((ROOT / f"{n}.mp4").exists() for n in names):
        (ROOT / "done").write_text("all clips exist\n")
        return
    weights_job = not READY.exists()
    if weights_job:
        cache.load_model = _load_model
    t0 = time.perf_counter()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va",
            dit_fsdp=False,
            vae_output_type="yuv420",
            warmup=False,
            lora_path=M["lora"],
            lora_strength=1.0,
            video_shift=M["video_shift"],
            audio_shift=M["audio_shift"],
        )
    finally:
        cache.load_model = _orig_load_model
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "weights_job": weights_job,
        "skipped": prep["skipped"],
        "converted": prep["converted"],
        "tree": os.environ.get("T1060_SHA"),
        "lora": M["lora"],
        "hyperflow_adapter": getattr(pipeline, "hyperflow", None) is not None,
        "own_grid_points": getattr(getattr(pipeline, "hyperflow", None), "num_grid_points", None),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(f"t1060 loaded in {setup['load_s']} s: {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")
    if weights_job:
        READY.write_text(f"job {JOB}: transformer and text encoder leaves complete\n")
        if prep["skipped"]:
            raise OutOfTime("weights written; the next job renders")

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
    try:
        for seed, name in zip(SEEDS, names):
            if (ROOT / f"{name}.mp4").exists():
                continue
            need = _times().get("clip_s", 150.0) + 20
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, a clip takes about {need:.0f} s")
            _set_time("clip_s", _render(pipeline, seed, name, req))
    finally:
        pm.draw_request_latents = draw0
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1060(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"t1060 stopped: {type(e).__name__}: {e}")
