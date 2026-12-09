# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""FastH3 task 1667, cell "pair": ONE arm of the same-noise pair a job (one process, one clip, timed once).

Clip: ref2va, 328 frames (13 s) 1344x768, HyperFlow 8-step adapter on the references transformer, one 1920x1080
video-with-sound reference, seed 44, bucketed (MINIMAX_H3_DYNAMIC_LENGTH=0 comes from the job), 8 forwards.
  arm old = create_pipeline(bucket_ladder = the tree's 4x8 ref2va ladder without 212992): rung 240640
  arm new = the tree's ladder:                                                            rung 212992
The arm counts only if the pipeline's own log line "packed sequence N -> bucket R" shows that rung.

Run by job1667.sh (copied next to the tree's MiniMax-H3 tests). Environment: T1667_ROOT, T1667_ARM (old|new|timing),
T1667_SHA, T1667_DEADLINE (epoch), T1667_STOP_FILE, T1667_EX (ref.mp4, prompt.txt), T1667_ADAPTERS,
T1667_BROKER_JOB; optional T1667_BUILD (1: a missing weight leaf is converted and written, resumably, and that job
renders nothing), T1667_NEED (seconds that must be left before the clip starts).

Writes $T1667_ROOT/<arm>/: arm.json (timings first, a checkpoint), then frames.raw (planar I420, as the decoder
gives it), audio.f32 (float32 LE interleaved), `done` (one JSON line) last. A stop (deadline, stop file, signal)
before the clip ends writes `stopped`; the caches on disk stay. An arm whose `done` exists ends before the device
opens. No warm-up clip; between steps this file only appends one tuple to a list.
"""

import _thread
import faulthandler
import gc
import hashlib
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import ttnn  # noqa: F401  (must load before the pipeline's modules)
from loguru import logger

from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import reference_from_video_file
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ.get("T1667_ROOT", "/mnt/raid/smarton/fasth3-d30u08/out/t1667"))
ARM = os.environ.get("T1667_ARM", "")
SHA = os.environ.get("T1667_SHA", "")
DEADLINE = float(os.environ.get("T1667_DEADLINE", "0") or 0)
EX = Path(os.environ.get("T1667_EX", "/mnt/raid/smarton/fasth3-d30u08/in/t1667"))
ADAPTERS = Path(os.environ.get("T1667_ADAPTERS", "/mnt/raid/smarton/fasth3-d30u08/models/lightx2v-h3-turbo"))
BROKER_JOB = os.environ.get("T1667_BROKER_JOB", "")
COLLECT = os.environ.get("T1667_COLLECT") == "1"
BUILD = os.environ.get("T1667_BUILD", "1") != "0"
NEED = float(os.environ.get("T1667_NEED", "300") or 300)

SEED, FRAMES, WIDTH, HEIGHT = 44, 328, 1344, 768
NEW_RUNG = 212992
RUNGS = {"old": 240640, "new": NEW_RUNG}
ADAPTER_FILE = "minimax_h3_hyperflow_8step_v1.0.safetensors"
VIDEO_SHIFT, AUDIO_SHIFT, FORWARDS = 12.0, 3.0, 8  # served_source_config_20261110.json: shifts 12 / 3, nfe 8
PARTS = ("transformer_ref", "text_encoder", "vae", "audio_vae")
REF_W, REF_H, REF_MIN_S = 1920, 1080, 13.7
# switches read by name only (never the whole environment)
SWITCHES = ("MINIMAX_H3_DYNAMIC_LENGTH", "MINIMAX_H3_DIT_FSDP", "MINIMAX_H3_LOWRES_STEPS", "H3_SOL_ATTN",
            "MINIMAX_H3_VIDEO_SHIFT", "MINIMAX_H3_AUDIO_SHIFT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH",
            "MINIMAX_H3_REFERENCE_RESIZE_THREADS", "MINIMAX_H3_PROMPT_REUSE")  # fmt: skip
ATTRS = ("task", "dynamic_length", "bucket_denoise", "dit_fsdp", "video_shift", "audio_shift", "sp_factor",
         "tp_factor", "trace_audio")  # fmt: skip

# --- the stop path (as t1663's driver): a stop file or a signal raises KeyboardInterrupt in the main thread while
# the test body runs; the body writes `stopped` and the fixture closes the device. The deadline goes the same way.
_STOP = {"why": None, "hint": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1667_STOP_FILE") or (ROOT / "stop-request"))
RETRY_S = 0.5


def _term(signum, frame):
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = _STOP["hint"] or f"signal {signum}"
        DEADLINE = 1.0  # 0 means `no deadline`; 1.0 leaves no time at every deadline check
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:
            _STOP["at"].append(f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}")
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop():
    while True:
        hint = None
        if STOP_FILE.exists():
            hint = "stop file"
        elif DEADLINE and time.time() >= DEADLINE:
            hint = "the job's deadline"
        if hint and (_STOP["why"] is None or _STOP["armed"]):
            if _STOP["hint"] is None:
                _STOP["hint"] = hint
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:
                _thread.interrupt_main()
            time.sleep(RETRY_S)
        time.sleep(0.1)


if not COLLECT:
    for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(_s, _term)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1})
    faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
    threading.Thread(target=_watch_stop, name="t1667-stop", daemon=True).start()


def _out():
    return ROOT / ARM


def _append(name, rec):
    _out().mkdir(parents=True, exist_ok=True)
    with open(_out() / name, "a") as f:
        f.write(json.dumps({"t": time.strftime("%F %T"), "arm": ARM, "broker_job": BROKER_JOB, **rec}, default=str) + "\n")


def _write_json(path, rec):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(rec, indent=1, default=str) + "\n")
    os.replace(tmp, path)


def _load1():
    try:
        return float(Path("/proc/loadavg").read_text().split()[0])
    except Exception:
        return None


def _sha(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [_sha(y) for y in x]
    if torch.is_tensor(x):
        x = x.detach().float().cpu().contiguous().numpy()
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def _shape(x):
    if x is None:
        return None
    if isinstance(x, (list, tuple)):
        return [_shape(y) for y in x]
    return list(x.shape)


# --- the weight leaf (as t1663's driver): the tree's writer makes a leaf in one go; this one writes tensor by
# tensor into a staging folder, so a stop keeps what is written and the next job goes on from there.
cache = pm.cache
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if DEADLINE and time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1667 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1)}
        _append("setup.jsonl", rec)
        logger.info(f"T1667 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1667-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    t0, wrote, had, size = time.time(), 0, 0, 0
    for name, p in params:
        f = staging / f"{name}.tensorbin"
        if f.exists():
            had += 1
            continue
        if DEADLINE and time.time() + 10 > DEADLINE:
            rec = {"kind": "build stopped", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
                   "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1)}  # fmt: skip
            _append("setup.jsonl", rec)
            logger.info(f"T1667 {rec}")
            raise KeyboardInterrupt(
                f"T1667 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
            )
        tmp = part / f"{name}.tensorbin"
        tmp.unlink(missing_ok=True)
        p.save(tmp)
        size += tmp.stat().st_size
        os.rename(tmp, f)
        wrote += 1
    shutil.rmtree(part)
    manifest = {"format": c.CACHE_FORMAT}
    if key is not None:
        parameters = c._structure(tt_model)
        for name, spec in parameters.items():
            spec["bytes"] = (staging / f"{name}.tensorbin").stat().st_size
        manifest |= {"content_key": key, "parameters": parameters}
    (staging / c.CACHE_DICT_FILE).write_text(json.dumps(manifest, indent=2, sort_keys=True))
    try:
        os.rename(staging, cache_dir)
    except OSError:
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "resumable", "tensors": len(params), "had": had,
           "wrote": wrote, "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    _append("setup.jsonl", rec)
    logger.info(f"T1667 {rec}")


if BUILD and not COLLECT:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable


def _sections(events, t_call):
    """seconds of each section (summed over its Start/End pairs) and the marks, relative to the call's start"""
    open_at, total, marks = {}, {}, []
    for kind, what, t in events:
        if kind == "SectionStart":
            open_at[what] = t
            marks.append([str(what), "start", round(t - t_call, 3)])
        elif kind == "SectionEnd":
            marks.append([str(what), "end", round(t - t_call, 3)])
            if what in open_at:
                total[what] = total.get(what, 0.0) + t - open_at.pop(what)
    return total, marks


TIMING_STEPS = int(os.environ.get("T1667_TIMING_STEPS", "4"))


class _Enough(Exception):
    """Raised from the step event once an arm of the timing job has its steps: the call ends there."""


def _timing(mesh_device, pipeline, prompt, ref, out, tree_ladder):
    """T1667_ARM=timing: both rungs in one process of one job. The first TIMING_STEPS denoise steps of the same
    request, the old rung first, then the new one; the arm is switched by the pipeline's ladder, which is read at
    each call. Nothing is decoded: the step event ends the call. A row per arm is written as soon as it is read."""
    pat = r"packed sequence (\d+) -> bucket (\d+)"
    ladders = {"old": tuple(r for r in tree_ladder if r != NEW_RUNG), "new": tuple(tree_ladder)}
    draw0, rows = pm.draw_request_latents, []
    for arm in ("old", "new"):
        left = DEADLINE - time.time() if DEADLINE else None
        if rows and left is not None and left < rows[0]["whole_s"] + 25:
            why = f"arm new needs about {rows[0]['whole_s']:.0f} s, {left:.0f} s left: one arm only, send the job again"
            _write_json(out / "stopped", {"when": time.strftime("%F %T"), "note": why})
            logger.warning(f"T1667 timing stopped: {why}")
            return
        pipeline.bucket_ladder = ladders[arm]
        st, lines, events = {}, [], []

        def sink_fn(m):
            s = m.record["message"] if hasattr(m, "record") else str(m)
            if "T1667 " not in s and len(lines) < 60 and any(k in s for k in ("packed sequence", "ref2va", "bucket")):
                lines.append(s.rstrip()[:300])

        def draw(*a, **kw):
            res = draw0(*a, **kw)
            cond, video, audio = res
            st["noise_sha256"] = {"condition": _sha(cond), "video": _sha(video), "audio": _sha(audio)}
            return res

        def on_event(ev):
            kind = type(ev).__name__
            if kind == "DenoiseStep" or (kind == "SectionStart" and ev.name == "denoising"):
                ttnn.synchronize_device(mesh_device)  # a step's time is its execution, not its dispatch
            events.append((kind, getattr(ev, "name", None) or getattr(ev, "step", None), time.time()))
            if kind == "DenoiseStep" and sum(k == "DenoiseStep" for k, _, _ in events) >= TIMING_STEPS:
                raise _Enough()

        sink = logger.add(sink_fn, level="INFO")
        pm.draw_request_latents = draw
        entries0, load_start = mesh_device.num_program_cache_entries(), _load1()
        logger.info(f"T1667 timing {arm} starts: rung {RUNGS[arm]}, {TIMING_STEPS} steps, load {load_start}")
        t_call = time.time()
        try:
            pipeline(prompt, seed=SEED, on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH, references=[ref])
            raise RuntimeError(f"T1667 timing: arm {arm} ran a whole clip, the step event did not end the call")
        except _Enough:
            pass
        finally:
            pm.draw_request_latents = draw0
            logger.remove(sink)
        t_end = time.time()
        gc.collect()
        step_t = [t for kind, _, t in events if kind == "DenoiseStep"]
        den0 = next((t for kind, what, t in events if kind == "SectionStart" and what == "denoising"), None)
        steps = [] if den0 is None else [round(b - a, 3) for a, b in zip([den0] + step_t[:-1], step_t)]
        packed = [[int(g) for g in m.groups()] for s in lines for m in [re.search(pat, s)] if m]
        steady = steps[1:]
        why = []
        if len(steps) != TIMING_STEPS:
            why.append(f"{len(steps)} step times, {TIMING_STEPS} expected (denoising start seen: {den0 is not None})")
        if not packed or any(p[1] != RUNGS[arm] for p in packed):
            why.append(f"rung {packed}, the arm's is {RUNGS[arm]}")
        row = {"kind": "timing", "rung_arm": arm, "rung_expected": RUNGS[arm], "packed_lines": packed, "steps_s": steps,
               "step1_s": steps[0] if steps else None, "steady_n": len(steady),
               "steady_mean_s": round(sum(steady) / len(steady), 4) if steady else None,
               "before_denoise_s": None if den0 is None else round(den0 - t_call, 2), "whole_s": round(t_end - t_call, 2),
               "load1_start": load_start, "load1_end": _load1(),
               "program_cache_entries": [entries0, mesh_device.num_program_cache_entries()],
               "noise_sha256": st.get("noise_sha256"), "commit": SHA, "seed": SEED, "num_frames": FRAMES,
               "counts": not why, "why_not": why, "lines": lines[:12]}  # fmt: skip
        _append("rows.jsonl", row)
        logger.info(f"T1667 timing {arm}: " + json.dumps(row, default=str)[:1200])
        if why:
            raise RuntimeError(f"T1667 timing arm {arm} does not count: {why}")
        rows.append(row)
    old, new = rows
    same = old["packed_lines"][0][0] == new["packed_lines"][0][0] and old["noise_sha256"] == new["noise_sha256"]
    saving = round(old["steady_mean_s"] - new["steady_mean_s"], 4)
    keys = ("steps_s", "step1_s", "steady_mean_s", "steady_n", "packed_lines", "load1_start", "load1_end", "whole_s")
    done = {"kind": "timing", "commit": SHA, "broker_job": BROKER_JOB, "steps": TIMING_STEPS, "same_request": same,
            "saving_s_a_step": saving, "old": {k: old[k] for k in keys}, "new": {k: new[k] for k in keys}}  # fmt: skip
    _write_json(out / "done", done)
    logger.info("T1667 timing done: " + json.dumps(done, default=str))


def _run(mesh_device):
    out = _out()
    adapter = ADAPTERS / ADAPTER_FILE
    for p in (EX / "ref.mp4", EX / "prompt.txt", adapter):
        if not p.exists():
            raise RuntimeError(f"T1667 missing input: {p}")
    prompt = (EX / "prompt.txt").read_text().strip()
    if not prompt:
        raise RuntimeError("T1667 the prompt file is empty")

    # --- the reference file, decoded on the host before the pipeline is built (not part of the timed call)
    t0 = time.time()
    ref = reference_from_video_file(EX / "ref.mp4", with_audio=True)
    ref_file_s = round(time.time() - t0, 2)
    rshape = [int(v) for v in np.shape(ref.video)]
    ref_rec = {"file": str(EX / "ref.mp4"), "bytes": (EX / "ref.mp4").stat().st_size, "frames_shape": rshape,
               "fps": float(ref.fps), "seconds": round(rshape[0] / float(ref.fps), 3), "has_audio": bool(ref.has_audio),
               "audio_shape": None if ref.audio is None else [int(v) for v in np.shape(ref.audio)],
               "sample_rate": None if ref.audio is None else int(ref.sample_rate), "decode_s": ref_file_s}  # fmt: skip
    logger.info(f"T1667 reference {json.dumps(ref_rec)}")
    wrong = [w for w, bad in (
        (f"not {REF_W}x{REF_H}", len(rshape) != 4 or rshape[1:] != [REF_H, REF_W, 3]),
        ("no sound", not ref.has_audio),
        (f"shorter than {REF_MIN_S} s", ref_rec["seconds"] < REF_MIN_S)) if bad]  # fmt: skip
    if wrong:
        raise RuntimeError(f"T1667 the reference is not the rule's: {wrong}: {ref_rec}")

    # --- the pipeline; a transformer leaf that is not a cache hit is converted and written, and the job renders nothing
    cached, created, load0 = [], [], pm.cache.load_model

    def load(tt_model, **kw):
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not sub.startswith("transformer") or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            if BUILD:
                return get0()
            raise RuntimeError(f"T1667 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"] = get
        if not BUILD:
            kw["create_cache"] = False
        t1 = time.time()
        res = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        if BUILD and created and entry["cache"] == "miss":
            raise KeyboardInterrupt(f"T1667 {sub} was converted and written inside the clip: nothing rendered, the next job loads it as a cache hit")
        return res

    pm.cache.load_model = load
    tree_ladder = tuple(int(r) for r in pm.MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8)
    if NEW_RUNG not in tree_ladder or RUNGS["old"] not in tree_ladder:
        raise RuntimeError(f"T1667 the tree's 4x8 ref2va ladder is not the task's: {tree_ladder}")
    ladder_arg = {"bucket_ladder": tuple(r for r in tree_ladder if r != NEW_RUNG)} if ARM == "old" else {}
    t0 = time.time()
    pipeline = MiniMaxH3TurboPipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*PARTS), task="ref2va", vae_output_type="yuv420",
        warmup=False, lora_path=str(adapter), lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,
        **ladder_arg)  # fmt: skip
    created.append(True)
    build_s = round(time.time() - t0, 2)
    pipeline._warming_audio_trace, pipeline.trace_audio = True, False  # no warm-up here: the audio decode runs eagerly
    ladder = [int(r) for r in pipeline.bucket_ladder]
    setup = {"kind": "pipeline", "build_s": build_s, "cached": cached, "ladder": ladder, "ladder_arg": ARM == "old",
             "hyperflow": getattr(pipeline, "hyperflow", None) is not None,
             "attrs": {k: getattr(pipeline, k, "(no such attribute)") for k in ATTRS},
             "switches": {k: os.environ.get(k) for k in SWITCHES}, "adapter": str(adapter), "tree": SHA}  # fmt: skip
    try:
        setup["dit_weight_mode"] = str(pipeline._dit_weight_mode())
    except Exception as e:
        setup["dit_weight_mode"] = f"not read: {e!r}"
    _append("setup.jsonl", setup)
    logger.info("T1667 load " + json.dumps(setup, default=str)[:1500])
    wrong = [w for w, bad in (
        ("hyperflow contract", not setup["hyperflow"]),
        ("video shift", float(pipeline.video_shift) != VIDEO_SHIFT),
        ("audio shift", float(pipeline.audio_shift) != AUDIO_SHIFT),
        ("task", pipeline.task != "ref2va"),
        ("dynamic length is on", bool(pipeline.dynamic_length)),
        ("the arm's ladder", (NEW_RUNG in ladder) != (ARM != "old") or not set(tree_ladder) - {NEW_RUNG} <= set(ladder))) if bad]  # fmt: skip
    if wrong:
        raise RuntimeError(f"T1667 the loaded pipeline is not the rule's: {wrong}")
    built = [c["subfolder"] for c in cached if c.get("cache") == "miss"]
    if built:
        why = "the transformer leaf was converted and written in this job: nothing rendered, the next job loads it as a cache hit"
        _write_json(out / "stopped", {"when": time.strftime("%F %T"), "built": built, "build_s": build_s, "note": why})
        logger.warning(f"T1667 {ARM} stopped: {built} after {build_s} s: {why}")
        return
    left = DEADLINE - time.time() if DEADLINE else None
    if left is not None and left < NEED:
        why = f"the clip needs {NEED:.0f} s before the deadline, {left:.0f} s left after the load: nothing rendered, send the job again"
        _write_json(out / "stopped", {"when": time.strftime("%F %T"), "build_s": build_s, "note": why})
        logger.warning(f"T1667 {ARM} stopped: {why}")
        return

    if ARM == "timing":
        return _timing(mesh_device, pipeline, prompt, ref, out, tree_ladder)

    # --- the clip, once
    st, lines, events = {}, [], []
    must = ("packed sequence", "ref2va: reference prepare", "denoise breakdown", "program cache misses")
    keep = ("ref2va", "bucket", "hyperflow")

    def sink_fn(m):
        s = m.record["message"] if hasattr(m, "record") else str(m)
        if "T1667 " in s:
            return
        if (len(lines) < 200 and any(k in s for k in must)) or (len(lines) < 40 and any(k in s for k in keep)):
            lines.append(s.rstrip()[:300])

    draw0 = pm.draw_request_latents

    def draw(*a, **kw):
        res = draw0(*a, **kw)
        t1 = time.time()
        cond, video, audio = res
        st["noise_sha256"] = {"condition": _sha(cond), "video": _sha(video), "audio": _sha(audio)}
        st["noise_shapes"] = {"condition": _shape(cond), "video": _shape(video), "audio": _shape(audio)}
        st["noise_hash_s"] = round(time.time() - t1, 3)
        return res

    def on_event(ev):
        events.append((type(ev).__name__, getattr(ev, "name", None) or getattr(ev, "step", None), time.time()))

    if (out / "arm.json").exists():  # an earlier try of this arm that did not reach `done`
        os.replace(out / "arm.json", out / "arm.earlier.json")
    sink = logger.add(sink_fn, level="INFO")
    pm.draw_request_latents = draw
    try:
        entries0 = mesh_device.num_program_cache_entries()
        load1_start = _load1()
        logger.info(f"T1667 clip {ARM} starts: {'no deadline' if left is None else f'{left:.0f} s left'}, load {load1_start}")
        t_call = time.time()
        result = pipeline(prompt, seed=SEED, on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH, references=[ref])
        t_end = time.time()
        load1_end = _load1()
        entries1 = mesh_device.num_program_cache_entries()
    finally:
        pm.draw_request_latents = draw0
        logger.remove(sink)
    _STOP["armed"] = False  # the clip is in hand: a stop from here on does not cut the writes below

    # --- timings first (the checkpoint)
    whole = t_end - t_call
    sec, marks = _sections(events, t_call)
    step_t = [t for kind, _, t in events if kind == "DenoiseStep"]
    den0 = next((t for kind, what, t in events if kind == "SectionStart" and what == "denoising"), None)
    steps = [] if den0 is None else [round(b - a, 3) for a, b in zip([den0] + step_t[:-1], step_t)]
    mean28 = round(sum(steps[1:8]) / 7, 4) if len(steps) == FORWARDS else None
    pat = r"packed sequence (\d+) -> bucket (\d+)(?:, (\d+) rows/device, (\d+) condition rows)?"
    packed = [[None if g is None else int(g) for g in m.groups()] for s in lines for m in [re.search(pat, s)] if m]
    prep = next((float(m.group(1)) for s in lines for m in [re.search(r"ref2va: reference prepare ([0-9.]+) s", s)] if m), None)
    brk = next((s for s in lines if "denoise breakdown" in s), None)
    stages = {"whole_call": round(whole, 3), "build_s": build_s, "reference_file_decode": ref_file_s}
    for key, names in (("text_encode", ("encoder",)), ("reference_vae_encode", ("vae_encode",)), ("denoise", ("denoising",)),
                       ("audio_decode", ("audio",)), ("video_decode", ("vae",)), ("decode", ("audio", "vae"))):  # fmt: skip
        if all(n in sec for n in names):
            stages[key] = round(sum(sec[n] for n in names), 3)
    if prep is not None:
        stages["reference_prepare"] = prep
    known = [stages.get(k) for k in ("text_encode", "reference_vae_encode", "denoise", "decode", "reference_prepare")]
    if None not in known:
        stages["other"] = round(whole - sum(known), 3)
    if mean28 is not None:
        stages["first_step_extra_s"] = round(steps[0] - mean28, 3)
        stages["denoise_minus_steps"] = round(stages.get("denoise", sum(steps)) - sum(steps), 3)

    video = np.asarray(result.video)
    fmt = getattr(result, "video_format", None)
    if video.dtype == np.uint8 and video.ndim == 3 and fmt == "yuv420":
        pix_fmt, out_h, out_w = "yuv420p", video.shape[1] * 2 // 3, video.shape[2]
    elif video.dtype == np.uint8 and video.ndim == 4 and video.shape[-1] == 3:
        pix_fmt, out_h, out_w = "rgb24", video.shape[1], video.shape[2]
    else:
        pix_fmt, out_h, out_w = None, None, None
    audio = result.audio
    audio = audio.detach().float().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio, dtype=np.float32)
    audio = audio.reshape(-1, audio.shape[-1])  # (channels, samples)

    n = packed[0][0] if packed else None
    r = packed[0][1] if packed else None
    why = []
    if not packed:
        why.append("no `packed sequence N -> bucket R` line was logged")
    elif any(p[1] != RUNGS[ARM] for p in packed):
        why.append(f"rung {[p[1] for p in packed]}, the arm's is {RUNGS[ARM]}")
    if len(step_t) != FORWARDS:
        why.append(f"{len(step_t)} forwards, {FORWARDS} expected")
    if "noise_sha256" not in st:
        why.append("the start noise was not seen")
    if pix_fmt is None or (out_w, out_h) != (WIDTH, HEIGHT):
        why.append(f"output {list(video.shape)} {video.dtype} {fmt}, not {WIDTH}x{HEIGHT} uint8 frames")
    pair = None
    other = ROOT / ("new" if ARM == "old" else "old") / "arm.json"
    if other.exists() and (other.parent / "done").exists():
        try:
            o = json.loads(other.read_text())
            pair = {"other": o.get("arm"), "same_packed": o.get("packed") == n, "same_noise": o.get("noise_sha256") == st.get("noise_sha256"),
                    "same_commit": o.get("commit") == SHA,
                    "same_ladder_but_the_rung": sorted(set(o.get("ladder") or ()) - {NEW_RUNG}) == sorted(set(ladder) - {NEW_RUNG}), "same_prompt": o.get("prompt_sha") == hashlib.sha256(prompt.encode()).hexdigest()[:16]}  # fmt: skip
        except Exception as e:
            pair = {"other": "not read", "why": repr(e)}
    seq = getattr(pipeline, "last_seq_len", None)
    rec = {"arm": ARM, "commit": SHA, "broker_job": BROKER_JOB, "seed": SEED, "num_frames": FRAMES, "width": out_w or WIDTH,
           "height": out_h or HEIGHT, "fps": getattr(result, "fps", None), "packed": n, "rung": r, "N": n, "R": r,
           "rung_expected": RUNGS[ARM], "counts": not why, "why_not": why, "packed_lines": packed,
           "last_seq_len": None if seq is None else [int(seq.logical), int(seq.padded)],
           "steps": steps, "step_mean_2_8": mean28, "first_step_extra_s": stages.get("first_step_extra_s"),
           "stages": stages, "build_s": build_s, "denoise_breakdown": brk, "marks": marks,
           "load1_start": load1_start, "load1_end": load1_end,
           "program_cache_entries": {"before": int(entries0), "after": int(entries1),
                                     "by_section": dict(getattr(pipeline, "last_program_cache_misses", None) or {})},
           "noise_sha256": st.get("noise_sha256"), "noise_shapes": st.get("noise_shapes"), "noise_hash_s": st.get("noise_hash_s"),
           "pix_fmt": pix_fmt, "frames": int(video.shape[0]), "video_shape": [int(v) for v in video.shape],
           "audio_sr": int(result.sampling_rate), "audio_channels": int(audio.shape[0]), "audio_samples": int(audio.shape[1]),
           "prompt_sha": hashlib.sha256(prompt.encode()).hexdigest()[:16], "prompt_chars": len(prompt), "reference": ref_rec,
           "ladder": ladder, "dit_weight_mode": setup["dit_weight_mode"], "attrs": setup["attrs"], "switches": setup["switches"],
           "cached": cached, "pair": pair, "log": lines, "when": time.strftime("%F %T"),
           "notes": ["step 1 runs from the denoise section's start, so it holds the preamble; the pipeline's own split is in denoise_breakdown",
                     "no warm-up clip, the audio decode runs eagerly; reference_file_decode and build_s lie outside whole_call",
                     "the start noise is hashed once inside the call, before the denoise section: noise_hash_s"]}  # fmt: skip
    _write_json(out / "arm.json", rec)
    logger.info(f"T1667 timings {ARM}: packed {n} -> rung {r}, steps {steps}, mean 2-8 {mean28}, whole {whole:.1f} s, load {load1_start}/{load1_end}")
    logger.info(f"T1667 stages {ARM}: {json.dumps(stages)}")
    if pair is not None:
        logger.info(f"T1667 pair {ARM}: {json.dumps(pair)}")
    if why:
        raise RuntimeError(f"T1667 arm {ARM} does not count: {why}")

    # --- the clip's frames and sound, as the decoders gave them; `done` last
    t1 = time.time()
    tmp = out / "frames.raw.tmp"
    np.ascontiguousarray(video).tofile(tmp)
    os.replace(tmp, out / "frames.raw")
    tmp = out / "audio.f32.tmp"
    np.ascontiguousarray(audio.T).astype("<f4").tofile(tmp)
    os.replace(tmp, out / "audio.f32")
    sizes = {"frames_bytes": (out / "frames.raw").stat().st_size, "audio_bytes": (out / "audio.f32").stat().st_size,
             "write_s": round(time.time() - t1, 2)}  # fmt: skip
    _write_json(out / "arm.json", rec | {"outputs": sizes})
    done = {"arm": ARM, "commit": SHA, "packed": n, "rung": r, "step_mean_2_8": mean28, "frames": int(video.shape[0]),
            "pix_fmt": pix_fmt, **sizes, "when": time.strftime("%F %T")}  # fmt: skip
    (out / "done.tmp").write_text(json.dumps(done) + "\n")
    os.replace(out / "done.tmp", out / "done")
    logger.info(f"T1667 done {ARM}: {json.dumps(done)}")


@pytest.fixture(autouse=True)
def _stop_gate():
    """Runs before the device fixture: a finished arm or a stop that is already there opens nothing."""
    if COLLECT:
        yield
        return
    if ARM not in (*RUNGS, "timing"):
        pytest.fail(f"T1667_ARM must be old, new or timing, got {ARM!r}")
    if (_out() / "done").exists():
        logger.info(f"T1667 done already: arm {ARM} has its `done`; the device is not opened")
        pytest.skip(f"arm {ARM} is done already")
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        _out().mkdir(parents=True, exist_ok=True)
        (_out() / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1667 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1667 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1667(mesh_device):
    if COLLECT:
        return
    _out().mkdir(parents=True, exist_ok=True)
    (_out() / "stopped").unlink(missing_ok=True)
    load_was = pm.cache.load_model
    logger.info("T1667 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run(mesh_device)
        except KeyboardInterrupt as e:
            _STOP["armed"] = False
            (_out() / "stopped").write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"T1667 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
            pm.cache.load_model = load_was
    except KeyboardInterrupt as e:
        _STOP["armed"] = False
        (_out() / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1667 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1667 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1667 body ends: the fixture closes the device")


# READY1667
