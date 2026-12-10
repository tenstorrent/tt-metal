# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""FastH3 task 1689: the H3 ref2va 4x8 memory check of ltx-rt 54bc1bd94258, one arm a job, one process a job.

The pipeline is created with warmup=True under the served keys (MINIMAX_H3_DYNAMIC_LENGTH=0 from the job script,
the tree's defaults otherwise). Class-level wrappers replace the tree's ladder walk by a bind of every rung's
tables without a forward (the forced generation is ended right before its first forward by an exception the
tree's handlers do not catch), one row a rung in rungs.jsonl with the free device memory, and keep arm.json current.

arm `TOP`:  the serving ladder of 69 rungs (the tree's 18 and every multiple of 2048 from 24576 to 131072), all 69
            tables bound, every warm stage skipped, then ONE clip `top`: 362 frames, 1344x768, seed 44, three
            video+sound references of 123, 174 and 242 frames cut from ref.mp4, the default 8 forwards, rung
            326656. Free and largest free block a bank after the bind, before the clip, after each step and
            after the clip. An Out of Memory or any other error in the clip is the result: no retry. Only a
            request refused before its first step, or one that pads to another rung, gets one second try with
            the first two references and `_force_bucket` 326656, marked as the fallback.
arm `WARM`: the tree's 18 rungs, tables bound, then the tree's stages in the order prompt, audio, traces (vae is
            skipped: it passed in task 1682). The prompt warm writes one row an `encode_prompt` call to
            prompt.jsonl and cuts itself before the deadline; the audio decoder warm runs after it when the
            time is left; the trace capture runs only after an audio warm that ended ok in this job. No clip.

The stop path is task 1667's: a stop file, a signal or the deadline raises KeyboardInterrupt in the main thread,
the body writes `stopped`, the fixture closes the device, and the caches on disk stay.
"""
import functools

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
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_video
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ.get("T1689_ROOT", "/mnt/raid/smarton/fasth3-d30u08/out/t1689"))
ARM = os.environ.get("T1689_ARM", "")
SHA = os.environ.get("T1689_SHA", "")
DEADLINE = float(os.environ.get("T1689_DEADLINE", "0") or 0)
EX = Path(os.environ.get("T1689_EX", "/mnt/raid/smarton/fasth3-d30u08/in/t1689"))
ADAPTERS = Path(os.environ.get("T1689_ADAPTERS", "/mnt/raid/smarton/fasth3-d30u08/models/lightx2v-h3-turbo"))
BROKER_JOB = os.environ.get("T1689_BROKER_JOB", "")
COLLECT = os.environ.get("T1689_COLLECT") == "1"
BUILD = os.environ.get("T1689_BUILD", "1") != "0"
NEED = float(os.environ.get("T1689_NEED", "300") or 300)
# task 1689: the stages this job leaves out beside what its arm says (vae, audio, prompt, traces or all), the clip
# list as the plan names it (the arm decides: TOP runs `top`, WARM none), the seconds a clip needs at least, and
# what a stage took before (audio=<s>: the seconds the audio warm needs after the prompt warm)
SKIP = [x for x in os.environ.get("T1689_SKIP", "").split(",") if x]
CLIPS = [x for x in os.environ.get("T1689_CLIPS", "").split(",") if x]
CLIP_NEED = float(os.environ.get("T1689_CLIP_NEED", "0") or 0)
EST = {"vae": 172.0, "audio": 150.0, "prompt": 30.0, "traces": 60.0}
for _kv in os.environ.get("T1689_EST", "").split(","):
    if "=" in _kv:
        EST[_kv.split("=")[0]] = float(_kv.split("=")[1])
TOP_RUNG = 326656

# the clip `top`: 362 frames with these three references pack to 283,646 rows -> rung 326,656 (CPU check, pack/)
SEED, FRAMES, WIDTH, HEIGHT = 44, 362, 1344, 768
REF_FRAMES = (123, 174, 242)  # video+sound references cut from ref.mp4, each from frame 0
FALLBACK_REF_FRAMES = (123, 174)
FALLBACK = f"_force_bucket to {TOP_RUNG}"
NEW_RUNG = 212992
ADAPTER_FILE = "minimax_h3_hyperflow_8step_v1.0.safetensors"
VIDEO_SHIFT, AUDIO_SHIFT, FORWARDS = 12.0, 3.0, 8  # served_source_config_20261110.json: shifts 12 / 3, nfe 8
PARTS = ("transformer_ref", "text_encoder", "vae", "audio_vae")
# switches read by name only (never the whole environment)
SWITCHES = ("MINIMAX_H3_DYNAMIC_LENGTH", "MINIMAX_H3_DIT_FSDP", "MINIMAX_H3_LOWRES_STEPS", "H3_SOL_ATTN",
            "MINIMAX_H3_VIDEO_SHIFT", "MINIMAX_H3_AUDIO_SHIFT", "MINIMAX_H3_LORA_PATH", "MINIMAX_H3_LORA_STRENGTH",
            "MINIMAX_H3_REFERENCE_RESIZE_THREADS", "MINIMAX_H3_PROMPT_REUSE", "TT_DIT_WARM_BUILD_ONLY",
            "MINIMAX_H3_PROMPT_KEYFRAMES", "MINIMAX_H3_WARMUP_SKIP_DECODE_WARM")  # fmt: skip
ATTRS = ("task", "dynamic_length", "bucket_denoise", "dit_fsdp", "video_shift", "audio_shift", "sp_factor",
         "tp_factor", "trace_audio", "trace_denoise")  # fmt: skip

# --- the stop path (as t1663's driver): a stop file or a signal raises KeyboardInterrupt in the main thread while
# the test body runs; the body writes `stopped` and the fixture closes the device. The deadline goes the same way.
_STOP = {"why": None, "hint": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1689_STOP_FILE") or (ROOT / "stop-request"))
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
    threading.Thread(target=_watch_stop, name="t1689-stop", daemon=True).start()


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
            raise KeyboardInterrupt("T1689 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1)}
        _append("setup.jsonl", rec)
        logger.info(f"T1689 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1689-staging"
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
            logger.info(f"T1689 {rec}")
            raise KeyboardInterrupt(
                f"T1689 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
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
    logger.info(f"T1689 {rec}")


if BUILD and not COLLECT:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__


# --- task 1689: watch the warm-up, one row a rung
ARMS = ("TOP", "WARM")
DENSE = ARM == "TOP"  # the serving ladder of 69 rungs, no warm stage, then the clip `top`
WARM = ARM == "WARM"  # the tree's 18 rungs, then the stages prompt, audio, traces in this order; no clip
WANT_RUNGS = 69 if DENSE else 18
STAGE_ORDER = ("prompt", "audio", "traces")
CL = {"tri": None, "want": None, "t0": 0.0, "lines": []}
ST = {"dev": None, "rows": [], "ladder": None, "phase": None, "abort": False, "verdict": None, "walk_returned": False,
      "fitted": None, "after": {}, "cached": [], "t0": time.time(), "error": None, "tables_whole": False,
      "warmup_returned": False, "orig": {}, "stages": [], "clips": [], "tree_ladder": None, "deferred_audio": None}  # fmt: skip


def _proc_t0():
    """the epoch second this process started at (its start time in /proc), else the import of this file"""
    try:
        ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        age = time.clock_gettime(time.CLOCK_BOOTTIME) - ticks / os.sysconf("SC_CLK_TCK")
        if not 0.0 <= age < 3600.0:
            raise ValueError(age)
        return time.time() - age
    except Exception:
        return time.time()


PROC_T0 = _proc_t0()


class _Cut(Exception):
    """raised before a step of the clip, or before an item of the prompt warm: the next one would pass the deadline"""


class _WrongRung(Exception):
    """raised by the hook before the first step of a clip: the request padded to another rung than the one asked"""


class _TablesBound(Exception):
    """ends a forced generation right before its first forward (the tables phase). Not a RuntimeError, so the
    tree's Out-of-Memory handlers do not see it; the step loop's `finally` still releases what it holds."""


def _mem(collect=False):
    """free and allocated device DRAM, MB a bank (the tree's own reading, ttnn.get_memory_view)"""
    if collect:
        gc.collect()
    try:
        v = ttnn.get_memory_view(ST["dev"], ttnn.BufferType.DRAM)
    except Exception as e:
        return {"not_read": f"{type(e).__name__}: {e}"[:200]}
    out = {}
    for key, name in (("free_mb", "total_bytes_free_per_bank"), ("alloc_mb", "total_bytes_allocated_per_bank"),
                      ("total_mb", "total_bytes_per_bank"), ("largest_free_mb", "largest_contiguous_bytes_free_per_bank")):  # fmt: skip
        try:
            out[key] = round(float(getattr(v, name)) / 2**20, 1)
        except Exception as e:
            out[key] = f"not read: {type(e).__name__}"
    try:
        out["banks"] = int(v.num_banks)
    except Exception:
        pass
    return out


def _pick(rows, prefix):
    return sorted({r["rung"] for r in rows if str(r.get("result", "")).startswith(prefix)}, reverse=True)


def _tables_n():
    return len(_pick([r for r in ST["rows"] if r.get("phase") == "tables"], "tables bound"))


def _clip_summary():
    """the clip's record for arm.json: the last try of the clip, flat (every try is under `clips`)"""
    if not ST["clips"]:
        return None
    c = ST["clips"][-1]
    out = {"clip": c.get("clip"), "summary": c.get("result"), "tries": len(c["tries"]), "not_started": c.get("not_started")}
    if c["tries"]:
        t = c["tries"][-1]
        for k in ("request", "fallback", "reference_frames", "want_rung", "rung", "packed", "tables_bound_n", "result",
                  "oom", "error", "steps_ended", "steps_total", "failed_step_index", "failed_where", "steps", "step_s",
                  "tightest_after_a_step", "mem_before", "mem_after", "s"):  # fmt: skip
            out[k] = t.get(k)
    return out


def _verdict():
    rows, ladder = ST["rows"], ST["ladder"] or []
    tables = [r for r in rows if r.get("phase") == "tables"]
    forced = [r for r in rows if r.get("phase") != "tables"]
    frees = [r["mem"]["free_mb"] for r in rows if isinstance(r.get("mem"), dict) and isinstance(r["mem"].get("free_mb"), float)]
    bind = ST["after"].get("tables phase") or {}
    bmem = bind.get("mem") if isinstance(bind.get("mem"), dict) else {}
    rec = {"task": 1689, "arm": ARM, "commit": SHA, "broker_job": BROKER_JOB, "verdict": ST["verdict"],
           "ladder_rungs": len(ladder), "tables_bound_n": 0, "forced_bound_n": 0,
           "mem_after_bind": {"free_mb": bmem.get("free_mb"), "largest_free_mb": bmem.get("largest_free_mb"),
                              "since_start_s": bind.get("since_start_s")} if bind else None,
           "clip": _clip_summary(), "peak_inside_forward": "not read", "stages": ST["stages"], "load1": _load1(),
           "tables_bound": _pick(tables, "tables bound"), "tables_skipped": _pick(tables, "skipped"),
           "forced_bound": _pick(forced, "bound"), "forced_skipped": _pick(forced, "skipped"),
           "tables_whole": ST["tables_whole"], "first_error": ST["error"], "walk_returned": ST["walk_returned"],
           "fitted": ST["fitted"], "warmup_returned": ST["warmup_returned"], "after_walk": ST["after"],
           "min_free_mb_a_bank": min(frees) if frees else None, "clips": ST["clips"],
           "skip": SKIP, "clips_asked": CLIPS, "clip_need_s": CLIP_NEED, "est": EST, "ladder": ladder,
           "tree_ladder": ST["tree_ladder"], "cached": ST["cached"], "rows": rows}  # fmt: skip
    rec["forced_bound_n"], rec["tables_bound_n"] = len(rec["forced_bound"]), len(rec["tables_bound"])
    _out().mkdir(parents=True, exist_ok=True)
    _write_json(_out() / "arm.json", rec)
    return rec


def _row(rec):
    rec = {"t": time.strftime("%F %T"), "epoch": round(time.time(), 1), "arm": ARM, "broker_job": BROKER_JOB,
           "commit": SHA[:12], "phase": ST["phase"], "since_start_s": round(time.time() - ST["t0"], 1), **rec}  # fmt: skip
    line = json.dumps(rec, default=str)
    _out().mkdir(parents=True, exist_ok=True)
    with open(_out() / "rungs.jsonl", "a") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())
    logger.info("T1689 rung " + line[:900])
    ST["rows"].append(rec)
    _verdict()


def _done(verdict):
    ST["verdict"] = verdict
    rec = _verdict()
    line = {"arm": ARM, "verdict": verdict, "job": BROKER_JOB, "commit": SHA, "ladder_n": rec["ladder_rungs"],
            "forced_bound_n": rec["forced_bound_n"], "tables_bound_n": rec["tables_bound_n"],
            "failed": ST["error"] is not None}  # fmt: skip
    tmp = _out() / "done.tmp"
    tmp.write_text(json.dumps(line) + "\n")
    os.replace(tmp, _out() / "done")
    logger.info(f"T1689 done: {verdict}")


def _fail(rung, t1, e, what):
    msg = f"{type(e).__name__}: {e}"
    oom = "out of memory" in msg.lower()
    ST["error"] = {"rung": rung, "phase": ST["phase"], "what": what, "oom": oom, "error": msg[:1500]}
    _row({"rung": rung, "result": "error", "what": what, "oom": oom, "error": msg[:600],
          "s": round(time.time() - t1, 1), "mem": _mem()})  # fmt: skip
    _done(f"{'clip top: NOT RUN; ' if DENSE else ''}rung {rung} FAILS ({what}, phase {ST['phase']}): "
          f"{'Out of Memory' if oom else msg[:200]}")  # fmt: skip


def _brief(request):
    if not isinstance(request, dict):
        return str(type(request).__name__)
    return {"num_frames": request.get("num_frames"), "keys": sorted(map(str, request))}


# --- the warm stages after the tables: one record a call in arm.json (`stages`) and in setup.jsonl
def _last(short):
    return next((r for r in reversed(ST["stages"]) if r["stage"] == short), None)


def _skip_why(short):
    """why this stage does not run in this job, or None (asked before the stage's own record is made)"""
    if DENSE:
        return "skipped: arm TOP runs no warm stage"
    if short == "vae":
        return "skipped: passed in task 1682"
    if "all" in SKIP or short in SKIP:
        return "skipped: on this job's skip list"
    if short == "audio":
        res, need = (_last("prompt") or {}).get("result", "not run"), EST["audio"]
        left = round(DEADLINE - time.time(), 1) if DEADLINE else None
        if res != "ok" or (left is not None and left < need):
            return (f"skipped: no time left after the prompt warm ({left} s left, needs {need:.0f})"
                    + ("" if res == "ok" else f"; the prompt warm: {res}"))  # fmt: skip
    if short == "traces" and (_last("audio") or {}).get("result") != "ok":
        return "skipped: the audio decoder warm did not run in this job, and the audio capture needs it"
    return None


def _close(rec, **kw):
    rec.update(kw)
    _verdict()
    _append("setup.jsonl", {"kind": "stage", **rec})
    logger.info(f"T1689 stage {rec['stage']} {rec.get('result')}: {json.dumps(rec, default=str)[:400]}")


def _stage(short, call, why=None):
    """one call of a stage: skipped, ok, cut (the deadline) or error. `call(rec)` runs the tree's function."""
    why = why or _skip_why(short)
    rec = {"stage": short, "call": 1 + sum(r["stage"] == short for r in ST["stages"]),
           "start_since_start_s": round(time.time() - ST["t0"], 1), "mem_before": _mem()}  # fmt: skip
    ST["stages"].append(rec)
    if why:
        _close(rec, result=why, s=0.0)
        return None
    rec["result"] = "running"
    _verdict()
    t1 = time.time()
    logger.info(f"T1689 stage start {short} call {rec['call']}")
    try:
        res = call(rec)
    except KeyboardInterrupt:  # the job's stop: no device call from here
        _close(rec, result="cut", s=round(time.time() - t1, 1))
        raise
    except _Cut as e:  # the stage ended itself before the deadline; the warm-up goes on to its end
        _close(rec, result=f"cut: {e}", s=round(time.time() - t1, 1), mem=_mem())
        return None
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        _close(rec, result="error", error=msg[:600], oom="out of memory" in msg.lower(),
               s=round(time.time() - t1, 1), mem=_mem())  # fmt: skip
        raise
    _close(rec, result="ok", s=round(time.time() - t1, 1), mem=_mem(), end_since_start_s=round(time.time() - ST["t0"], 1))
    return res


def _prompt_rows(pipe, rec, run):
    """the tree's prompt warm, unchanged, with one row an `encode_prompt` call in prompt.jsonl; an item that would
    pass the deadline is not started (the stage is then `cut: items done N of <all>`)"""
    cls = type(pipe)
    own, enc0 = cls.__dict__.get("encode_prompt"), cls.encode_prompt
    try:
        total = len(pipe.vision_patch_ladder)
    except Exception:
        total = None
    state = {"n": 0, "last": 0.0}
    rec.update(items_done=0, items_total=total)

    @functools.wraps(enc0)
    def enc(self, *a, **k):
        if DEADLINE and time.time() + max(state["last"] * 1.2, 5.0) + 5.0 > DEADLINE:
            raise _Cut(f"items done {state['n']} of {total}")
        pads = (getattr(self, "_force_vision_pad", None), getattr(self, "_force_prompt_pad", None))
        t1 = time.time()
        res = enc0(self, *a, **k)
        state["last"] = time.time() - t1
        state["n"] += 1
        rec["items_done"] = state["n"]
        try:
            m = _mem()
            _append("prompt.jsonl", {"item": state["n"], "of": total, "force_vision_pad": pads[0],
                                     "force_prompt_pad": pads[1], "s": round(state["last"], 2),
                                     "since_process_start_s": round(time.time() - PROC_T0, 1),
                                     "since_start_s": round(time.time() - ST["t0"], 1), "free_mb": m.get("free_mb"),
                                     "largest_free_mb": m.get("largest_free_mb"),
                                     "load1": round(os.getloadavg()[0], 2)})  # fmt: skip
            _verdict()
        except Exception as e:  # a row that is not written never ends the warm
            logger.warning(f"T1689 prompt item {state['n']}: its row was not written: {type(e).__name__}: {e}")
        return res

    cls.encode_prompt = enc
    try:
        return run()
    finally:
        if own is not None:
            cls.encode_prompt = own
        else:
            del cls.encode_prompt


def _deferred_audio():
    """arm WARM: the audio decoder warm the tree asked for before the prompt warm, run now, the tree's way
    (build-only under TT_DIT_WARM_BUILD_ONLY=1, eagerly once more if that raises: a second record)"""
    call, ST["deferred_audio"] = ST["deferred_audio"], None
    if call is None:
        return _stage("audio", None, why="skipped: the tree did not call the audio decoder warm")

    def run():
        return _stage("audio", lambda rec: call())

    return pm.cache.warm_stage(run, run, name="audio decode")


def _stage_words():
    out = []
    for short in (*STAGE_ORDER, "vae"):
        r = _last(short)
        if r is None:
            out.append(f"{short} not reached")
            continue
        res = str(r.get("result"))
        if res.startswith("skipped"):
            out.append(f"{short} {res}")
            continue
        w = f"{short} {res} in {r.get('s')} s"
        if short == "prompt" and "items done" not in res:
            w += f", items done {r.get('items_done')} of {r.get('items_total')}"
        if res == "error":
            w += f" ({'Out of Memory' if r.get('oom') else str(r.get('error'))[:160]})"
        out.append(w)
    return "; ".join(out)


def _install(cls):
    names = ("_run_forced_fit", "_warm_denoise_buckets", "_before_step", "_warm_vae_decode", "_warm_audio_decode",
             "_warm_prompt_encoder", "_capture_traces")  # fmt: skip
    ST["orig"] = {n: (n in cls.__dict__, cls.__dict__.get(n)) for n in names}
    fit0, walk0, step0, forced0 = cls._run_forced_fit, cls._warm_denoise_buckets, cls._before_step, cls._run_forced

    @functools.wraps(fit0)
    def fit(self, rung, prompt, generation_kwargs, *, shrink):
        t1 = time.time()
        logger.info(f"T1689 rung start {rung} phase {ST['phase']} shrink {shrink} frames {generation_kwargs.get('num_frames')}")
        try:
            res = fit0(self, rung, prompt, generation_kwargs, shrink=shrink)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            _fail(rung, t1, e, "forced generation")
            raise
        bucket = self._buckets.get(rung)
        _row({"rung": rung, "result": "bound" if res is not None else "skipped: the shortest request does not fit",
              "s": round(time.time() - t1, 1), "frames": None if res is None else res.get("num_frames"),
              "warm": bool(getattr(bucket, "warm", False)), "buckets": len(self._buckets), "mem": _mem()})  # fmt: skip
        return res

    @functools.wraps(step0)
    def before_step(self, *a, **k):
        if ST["abort"]:
            raise _TablesBound()
        tri = CL["tri"]
        if tri is not None:
            now = time.time()
            if "rung" not in tri:
                seq, rung, packed = getattr(self, "last_seq_len", None), None, None
                for line in CL["lines"]:
                    m = re.search(r"packed sequence (\d+) -> bucket (\d+)", line)
                    if m:
                        packed, rung = int(m.group(1)), int(m.group(2))
                if rung is None and seq is not None:
                    try:
                        rung, packed = int(seq[0]), int(seq[1])
                    except Exception:
                        rung = None
                tri.update(rung=rung, packed=packed, last_seq_len=str(seq), first_step_at_s=round(now - CL["t0"], 2),
                           mem_first_step=_mem())  # fmt: skip
                logger.info(f"T1689 clip first step: rung {rung} packed {packed} want {CL['want']}")
                if CL["want"] and rung is not None and rung != CL["want"]:
                    raise _WrongRung(f"padded to {rung} (packed {packed}), asked {CL['want']}")
            if DEADLINE:
                ts = [tri["first_step_at_s"]] + [x["t"] for x in tri["steps"]]
                per = ts[-1] - ts[-2] if len(ts) > 1 else 0.0
                if now + per * 1.1 + 3.0 > DEADLINE:
                    raise _Cut(f"{len(tri['steps'])} forwards ran; the next one ({per:.1f} s) would pass the deadline")
            tri["steps_started"] = tri.get("steps_started", 0) + 1
        return step0(self, *a, **k)

    @functools.wraps(walk0)
    def walk(self, prompt, generation_kwargs, overrides):
        ST["tree_ladder"] = sorted(int(r) for r in self.bucket_ladder)
        if DENSE:
            # the serving worker's ladder (ltx-server worker.py, h3_dense_ladder): every multiple of 2048 from 24576
            # to 131072 beside the tree's rungs
            self.bucket_ladder = tuple(sorted(set(ST["tree_ladder"]) | set(range(24576, 131072 + 1, 2048))))
        ladder = [int(r) for r in self.bucket_ladder]
        ST["ladder"] = ladder
        attrs = {a: getattr(self, a, None) for a in ("task", "dynamic_length", "bucket_denoise")}
        _append("setup.jsonl", {"kind": "walk starts", "ladder": ladder, "ladder_n": len(ladder), **attrs,
                                "override_rungs": sorted(int(r) for r in overrides), "cached": ST["cached"],
                                "base_frames": generation_kwargs.get("num_frames"), "mem": _mem(),
                                "since_start_s": round(time.time() - ST["t0"], 1)})  # fmt: skip
        logger.info(f"T1689 walk starts: arm {ARM}, {len(ladder)} rungs {sorted(ladder, reverse=True)}, {attrs}")
        if attrs["task"] != "ref2va" or attrs["dynamic_length"] or not attrs["bucket_denoise"]:
            raise RuntimeError(f"T1689 not the served configuration (ref2va, bucketed): {attrs}")
        if len(ladder) != WANT_RUNGS or NEW_RUNG not in ladder or TOP_RUNG not in ladder:
            raise RuntimeError(f"T1689 not the ladder this arm asks for ({WANT_RUNGS} rungs): {len(ladder)} rungs {ladder}")
        # both arms bind each rung's tables without a forward
        ST["phase"] = "tables"
        shrunk, req = generation_kwargs, {}
        for rung in sorted(self.bucket_ladder, reverse=True):
            shrink = rung not in overrides
            kwargs = dict(overrides.get(rung, shrunk))
            t1, result, tries = time.time(), None, 0
            logger.info(f"T1689 rung start {rung} phase tables shrink {shrink} frames {kwargs.get('num_frames')}")
            while result is None:
                tries += 1
                ST["abort"] = True
                try:
                    forced0(self, rung, prompt, kwargs)
                    result = "ran whole: the hook before the first forward did not fire"
                except _TablesBound:
                    result = "tables bound"
                except KeyboardInterrupt:
                    raise
                except ValueError as e:
                    ST["abort"] = False
                    if not shrink or "smaller than the packed length" not in str(e):
                        _fail(rung, t1, e, "tables")
                        raise
                    frames = kwargs.get("num_frames") or 124
                    if frames <= 5:
                        result = "skipped: the shortest request does not fit"
                    else:
                        kwargs["num_frames"] = max(5, frames // 2)
                except Exception as e:
                    ST["abort"] = False
                    _fail(rung, t1, e, "tables")
                    raise
                finally:
                    ST["abort"] = False
            state = self._buckets.get(rung)
            held = None if state is None else [k for k in ("rope_cos", "adaln", "tsi", "assembly_idx", "adaln_expanded")
                                               if getattr(state, k, None) is not None]  # fmt: skip
            _row({"rung": rung, "result": result, "s": round(time.time() - t1, 1), "tries": tries,
                  "frames": kwargs.get("num_frames"), "held": held, "buckets": len(self._buckets),
                  "mem": _mem(collect=True)})  # fmt: skip
            if not result.startswith("skipped"):
                req[rung] = (dict(kwargs), shrink)
                if shrink:
                    shrunk = kwargs
        ST["tables_whole"] = True
        ST["after"]["tables phase"] = {"since_start_s": round(time.time() - ST["t0"], 1), "mem": _mem(collect=True),
                                       "tables_bound_n": _tables_n()}  # fmt: skip
        ST["phase"] = "after tables"
        _append("setup.jsonl", {"kind": "mem", "where": "after the bind", **ST["after"]["tables phase"]})
        logger.info(f"T1689 tables phase whole: {json.dumps(ST['after']['tables phase'])}")
        ST["walk_returned"], ST["fitted"] = True, {int(r): _brief(q) for r, (q, _) in req.items()}
        ST["verdict"] = f"tables of {len(req)} of {len(ladder)} rungs bound in one process, no forced generation"
        _verdict()
        return {rung: kw for rung, (kw, _) in req.items()}

    def make_vae(f0):
        def vae(self, *a, **k):
            return _stage("vae", lambda rec: f0(self, *a, **k))

        return vae

    def make_audio(f0):
        def audio(self, *a, **k):
            if not WARM:
                return _stage("audio", lambda rec: f0(self, *a, **k))
            # arm WARM: the tree asks for this warm before the prompt warm; the call is kept and runs after it
            ST["deferred_audio"] = lambda: f0(self, *a, **k)
            _append("setup.jsonl", {"kind": "audio warm kept for after the prompt warm",
                                    "since_start_s": round(time.time() - ST["t0"], 1)})  # fmt: skip
            logger.info("T1689 stage audio: kept, it runs after the prompt warm")
            return None

        return audio

    def make_prompt(f0):
        def prompt(self, *a, **k):
            return _stage("prompt", lambda rec: _prompt_rows(self, rec, lambda: f0(self, *a, **k)))

        return prompt

    def make_traces(f0):
        def traces(self, *a, **k):
            if WARM:
                try:
                    _deferred_audio()
                except KeyboardInterrupt:
                    raise
                except Exception:
                    _stage("traces", None, why="skipped: the audio decoder warm raised")
                    raise
            return _stage("traces", lambda rec: f0(self, *a, **k))

        return traces

    cls._run_forced_fit, cls._warm_denoise_buckets, cls._before_step = fit, walk, before_step
    for name, make in zip(names[3:], (make_vae, make_audio, make_prompt, make_traces)):
        if hasattr(cls, name):
            f0 = getattr(cls, name)
            setattr(cls, name, functools.wraps(f0)(make(f0)))


def _restore(cls):
    for name, (own, f0) in ST["orig"].items():
        if own:
            setattr(cls, name, f0)
        elif name in cls.__dict__:
            delattr(cls, name)
    ST["orig"] = {}


# --- arm TOP: the clip `top`
def _outputs(tri, result):
    """a small summary of what the clip returned (nothing is written to a file)"""
    video = np.asarray(result.video)
    fmt = getattr(result, "video_format", None)
    per = WIDTH * HEIGHT * 3 // 2 if fmt == "yuv420" else WIDTH * HEIGHT * 3
    sub = video[::8].astype(np.float32)
    tri["video"] = {"shape": list(video.shape), "dtype": str(video.dtype), "format": fmt, "bytes": int(video.nbytes),
                    "frames_out": round(video.nbytes / per, 3), "frames_asked": tri["frames"],
                    "finite": bool(np.isfinite(sub).all()), "mean": round(float(sub.mean()), 2),
                    "std": round(float(sub.std()), 2)}  # fmt: skip
    del sub
    audio = result.audio
    audio = audio.detach().float().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio, dtype=np.float32)
    audio = audio.reshape(-1, audio.shape[-1])
    tri["audio"] = {"shape": list(audio.shape), "finite": bool(np.isfinite(audio).all()),
                    "abs_max": round(float(np.abs(audio).max()), 4), "rms": round(float(np.sqrt((audio**2).mean())), 5),
                    "rate": getattr(result, "audio_sampling_rate", None) or getattr(result, "sampling_rate", None)}  # fmt: skip


def _references(decoded, lengths):
    """video+sound references cut from the decoded file, each from frame 0 (24 fps: n frames = n * rate // 24 samples)"""
    frames, fps, (wav, sr) = decoded
    refs, info = [], []
    for n in lengths:
        video, audio = frames[0:n], wav[:, 0 : n * sr // 24]
        refs.append(MiniMaxH3Reference(video=video, fps=fps, audio=audio, sample_rate=sr))
        info.append({"frames": int(video.shape[0]), "video_shape": list(video.shape), "samples": int(audio.shape[-1]),
                     "sample_rate": int(sr), "fps": float(fps)})  # fmt: skip
    return refs, info


def _sum_up(tri):
    """what a try's step rows say (host arithmetic only, no device call)"""
    steps = tri["steps"]
    free = [x["free_mb"] for x in steps if isinstance(x.get("free_mb"), float)]
    big = [x["largest_free_mb"] for x in steps if isinstance(x.get("largest_free_mb"), float)]
    ts = [tri.get("first_step_at_s")] + [x["t"] for x in steps]
    tri["step_s"] = [round(b - a, 2) for a, b in zip(ts, ts[1:])] if ts[0] is not None else []
    tri["tightest_after_a_step"] = {"free_mb": min(free) if free else None, "largest_free_mb": min(big) if big else None,
                                    "note": "read after each step; the peak inside a forward is not read"}  # fmt: skip
    ended, started = len(steps), int(tri.get("steps_started", 0))
    total = steps[-1]["total"] if steps else FORWARDS
    tri.update(steps_ended=ended, steps_started=started, steps_total=total)
    if tri["result"] != "ok":
        # the step index of the failure: how many steps had ended when it came
        tri["failed_step_index"] = ended
        tri["failed_where"] = ("before the first step" if started == 0 else
                               f"inside step {started} of {total}" if started > ended else
                               f"after step {ended} of {total}")  # fmt: skip


def _clip_words(rec):
    """the clip's result in one sentence; it leads the `done` line"""
    if not rec["tries"]:
        return rec.get("not_started") or "not started"
    t = rec["tries"][-1]
    tight = t.get("tightest_after_a_step") or {}
    what = "ok" if t["result"] == "ok" else "OUT OF MEMORY" if t.get("oom") else str(t["result"]).upper()
    s = (f"{what} on rung {t.get('rung')} (packed {t.get('packed')}), {t.get('tables_bound_n')} tables bound, "
         f"{t.get('steps_ended')} of {t.get('steps_total')} steps ended")  # fmt: skip
    if t["result"] != "ok":
        s += f", it ended {t.get('failed_where')}"
    s += (f", tightest after a step: free {tight.get('free_mb')} MB, largest free block {tight.get('largest_free_mb')} "
          f"MB a bank, step s {t.get('step_s')}, {t.get('s')} s in all")  # fmt: skip
    if t.get("fallback"):
        s = f"FALLBACK ({t['fallback']}, references of {t.get('reference_frames')} frames): " + s
    if t["result"] != "ok":
        s += f"; {str(t.get('error', ''))[:200]}"
    if len(rec["tries"]) > 1:
        first = rec["tries"][0]
        s += f"; the first request: {first.get('result')} ({str(first.get('error', ''))[:160]})"
    if rec.get("not_started"):
        s += f"; {rec['not_started']}"
    return s


def _try(pipeline, rec, prompt, decoded, lengths, words, force):
    """one call of the pipeline for the clip `top`. Every outcome but the job's stop is written to its row and
    returned, none is tried again here."""
    left = DEADLINE - time.time() if DEADLINE else None
    tri = {"request": words, "frames": FRAMES, "width": WIDTH, "height": HEIGHT, "seed": SEED,
           "reference_frames": list(lengths), "want_rung": TOP_RUNG, "tables_bound_n": _tables_n(), "steps": [],
           "events": [], "load1_start": _load1(), "mem_before": _mem(collect=True),
           "left_s_at_start": None if left is None else round(left, 1), "result": "running",
           "start_since_start_s": round(time.time() - ST["t0"], 1)}  # fmt: skip
    if force:
        tri["fallback"] = FALLBACK
    rec["tries"].append(tri)
    _verdict()
    _append("setup.jsonl", {"kind": "mem", "where": "before the clip", "request": words, "mem": tri["mem_before"],
                            "since_start_s": tri["start_since_start_s"]})  # fmt: skip
    refs, tri["references"] = _references(decoded, lengths)
    draw0 = pm.draw_request_latents

    def draw(*a, **kw):
        res = draw0(*a, **kw)
        try:
            _, v, au = res
            tri["noise_sha256"] = {"video": _sha(v), "audio": _sha(au)}
        except Exception as e:
            tri["noise_sha256"] = f"not read: {type(e).__name__}"
        return res

    def on_event(ev):
        t, kind = round(time.time() - CL["t0"], 2), type(ev).__name__
        if kind != "DenoiseStep":
            tri["events"].append([kind, str(getattr(ev, "name", "")), t])
            return
        m = _mem()
        row = {"step": int(ev.step), "total": int(ev.total), "t": t, "free_mb": m.get("free_mb"),
               "largest_free_mb": m.get("largest_free_mb")}  # fmt: skip
        tri["steps"].append(row)
        logger.info(f"T1689 clip top step {ev.step}/{ev.total} at {t} s free {m.get('free_mb')} "
                    f"largest {m.get('largest_free_mb')}")  # fmt: skip
        try:
            _append("setup.jsonl", {"kind": "clip step", "rung": tri.get("rung"), "fallback": tri.get("fallback"), **row})
            _verdict()
        except Exception as e:  # a row that is not written never ends the clip
            logger.warning(f"T1689 clip top step {ev.step}: its row was not written: {type(e).__name__}: {e}")

    logger.info(f"T1689 clip top starts: {words}; {tri['left_s_at_start']} s left")
    CL.update(tri=tri, want=TOP_RUNG, t0=time.time(), lines=[])
    pm.draw_request_latents = draw
    _STOP["armed"] = True
    result, stopped = None, False
    try:
        if force:
            pipeline._force_bucket = TOP_RUNG
        result = pipeline(prompt, seed=SEED, on_event=on_event, num_frames=FRAMES, height=HEIGHT, width=WIDTH,
                          references=refs)  # fmt: skip
        tri["result"] = "ok"
    except KeyboardInterrupt:
        _STOP["armed"] = False  # caught outside the tree's code: no second raise while the record is written
        stopped = True
        tri.update(result="cut by the job's stop", s=round(time.time() - CL["t0"], 2))
        raise
    except _WrongRung as e:
        tri.update(result="wrong rung", error=str(e))
    except _Cut as e:
        tri.update(result="cut", error=str(e))
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        oom = "out of memory" in msg.lower()
        refused = isinstance(e, ValueError) and not oom and "rung" not in tri
        tri.update(result="refused before the first step" if refused else "error", error=msg[:800], oom=oom,
                   arena_caps="exceeds the arena caps" in msg)  # fmt: skip
    finally:
        if force:
            pipeline._force_bucket = None
        pm.draw_request_latents = draw0
        CL["tri"] = None
        tri.setdefault("s", round(time.time() - CL["t0"], 2))
        tri["load1_end"] = _load1()
        tri["lines"] = [x[:200] for x in CL["lines"][:8]]
        _sum_up(tri)
        if stopped:  # no device call after a stop: what the step rows say goes to arm.json as it is
            rec["result"] = _clip_words(rec)
            _verdict()
    _STOP["armed"] = False  # what was read is written before a stop is taken
    tri["mem_after"] = _mem()
    _append("setup.jsonl", {"kind": "mem", "where": "after the clip", "result": tri["result"], "mem": tri["mem_after"],
                            "since_start_s": round(time.time() - ST["t0"], 1)})  # fmt: skip
    if result is not None:
        try:
            _outputs(tri, result)
        except Exception as e:
            tri["outputs_error"] = f"{type(e).__name__}: {e}"[:300]
        del result
    gc.collect()
    tri["mem_after_collect"] = _mem()
    _verdict()
    logger.info(f"T1689 clip top try ends: {tri['result']}, rung {tri.get('rung')}, {tri['steps_ended']} steps ended, "
                f"{str(tri.get('error', ''))[:300]}")  # fmt: skip
    return tri


def _top_clip(pipeline, head):
    rec = {"clip": "top", "want_rung": TOP_RUNG, "tries": [], "result": "running"}
    ST["clips"].append(rec)

    def end():
        rec["result"] = _clip_words(rec)
        bind = (ST["after"].get("tables phase") or {}).get("mem") or {}
        _done(f"clip top: {rec['result']}; after the bind: free {bind.get('free_mb')} MB, largest free block "
              f"{bind.get('largest_free_mb')} MB a bank; the peak inside a forward is not read; {head}")  # fmt: skip

    if not ST["tables_whole"]:
        rec["not_started"] = "NOT RUN: the tables phase did not end"
        return end()
    for f in ("ref.mp4", "prompt.txt"):
        if not (EX / f).is_file():
            raise RuntimeError(f"T1689 the clip input is missing: {EX / f}")
    prompt = (EX / "prompt.txt").read_text().strip()
    traced = any(r["stage"] == "traces" and r["result"] == "ok" for r in ST["stages"])
    if not traced:  # as task 1667 ran its clip: the audio decoder untraced, its buffers kept as for a trace
        pipeline._warming_audio_trace, pipeline.trace_audio = True, False
    t1 = time.time()
    try:  # the file is decoded once; every reference is a cut of it
        decoded = decode_reference_video(EX / "ref.mp4")
        frames, fps, sound = decoded
        if sound is None:
            raise ValueError("the reference file has no sound")
        if len(frames) < max(REF_FRAMES):
            raise ValueError(f"the reference file has {len(frames)} frames, {max(REF_FRAMES)} are needed")
    except KeyboardInterrupt:
        raise
    except Exception as e:
        rec["not_started"] = f"NOT RUN: the reference did not decode: {type(e).__name__}: {e}"[:300]
        return end()
    ST["after"]["clips start"] = {"since_start_s": round(time.time() - ST["t0"], 1), "mem": _mem(collect=True),
                                  "audio_trace_captured": traced, "trace_audio": bool(getattr(pipeline, "trace_audio", None)),
                                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
                                  "reference": {"frames": int(len(frames)), "shape": _shape(frames), "fps": float(fps),
                                                "sound_shape": _shape(sound[0]), "sample_rate": int(sound[1]),
                                                "decode_s": round(time.time() - t1, 1)}}  # fmt: skip
    _verdict()
    need = CLIP_NEED or 150.0
    asks = ((REF_FRAMES, False, f"{FRAMES} frames, {WIDTH}x{HEIGHT}, seed {SEED}, three video+sound references of "
                                f"123, 174 and 242 frames, {FORWARDS} forwards"),
            (FALLBACK_REF_FRAMES, True, f"the fallback ({FALLBACK}): {FRAMES} frames, {WIDTH}x{HEIGHT}, seed {SEED}, two "
                                        f"video+sound references of 123 and 174 frames, {FORWARDS} forwards"))  # fmt: skip
    sink = logger.add(lambda m: CL["lines"].append(m.record["message"].rstrip()) if CL["tri"] is not None
                      and "packed sequence" in m.record["message"] else None, level="INFO")  # fmt: skip
    try:
        for lengths, force, words in asks:
            left = DEADLINE - time.time() if DEADLINE else 1e9
            if left < need:
                rec["not_started"] = (f"{'the fallback was not started' if force else 'NOT RUN'}: {left:.0f} s left, "
                                      f"it needs {need:.0f} s at least")  # fmt: skip
                break
            tri = _try(pipeline, rec, prompt, decoded, lengths, words, force)
            # an Out of Memory or any other error is the result. Only a request that never reached a step on the
            # asked rung (refused, or padded to another rung) is followed by the fallback, once.
            if tri["result"] not in ("wrong rung", "refused before the first step"):
                break
    finally:
        logger.remove(sink)
    end()


def _stop_note():
    """what the arm had when the stop came, for the `stopped` file; arm.json is written once more (no device call)"""
    try:
        out = [f"{_tables_n()} tables bound"]
        for c in ST["clips"]:
            out.append(f"clip {c.get('clip')}: {c.get('result')}")
        if WARM and ST["stages"]:
            out.append(_stage_words())
        _verdict()
        return "; " + "; ".join(out)
    except Exception:
        return ""


def _run(mesh_device):
    ST["dev"], ST["t0"] = mesh_device, time.time()
    adapter = ADAPTERS / ADAPTER_FILE
    if not adapter.is_file():
        raise RuntimeError(f"T1689 the adapter file is missing: {adapter}")
    switches = {k: os.environ.get(k) for k in (*SWITCHES, "MINIMAX_H3_DRAM_PROBE")}
    _append("setup.jsonl", {"kind": "start", "commit": SHA, "switches": switches, "mem": _mem(), "load1": _load1(),
                            "skip": SKIP, "clips": CLIPS, "est": EST, "clip_need_s": CLIP_NEED,
                            "since_process_start_s": round(time.time() - PROC_T0, 1),
                            "deadline_in_s": round(DEADLINE - time.time(), 1) if DEADLINE else None})  # fmt: skip
    cached, load0 = ST["cached"], pm.cache.load_model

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
            raise RuntimeError(f"T1689 the cached weights of {sub} did not load as a cache hit: nothing converted")

        kw["get_torch_state_dict"] = get
        if not BUILD:
            kw["create_cache"] = False
        t1 = time.time()
        res = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        return res

    pm.cache.load_model = load
    _install(MiniMaxH3TurboPipeline)
    t1 = time.time()
    try:
        pipeline = MiniMaxH3TurboPipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir(*PARTS), task="ref2va", vae_output_type="yuv420",
            warmup=True, lora_path=str(adapter), lora_strength=1.0, video_shift=VIDEO_SHIFT, audio_shift=AUDIO_SHIFT,
        )  # fmt: skip
    except KeyboardInterrupt:
        raise
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        oom = "out of memory" in msg.lower()
        _append("setup.jsonl", {"kind": "create_pipeline raised", "error": msg[:1500], "oom": oom,
                                "s": round(time.time() - t1, 1), "mem": _mem()})  # fmt: skip
        if ST["verdict"] is None:  # it raised before the walk: arm.json says why (no `done`: the arm has no result)
            ST["error"] = {"rung": None, "phase": ST["phase"], "what": "create_pipeline, before the walk", "oom": oom,
                           "error": msg[:1500]}  # fmt: skip
            try:
                _verdict()
            except Exception:
                pass
            raise
        ST["after"]["raised"] = {"error": msg[:1500], "oom": oom, "since_start_s": round(time.time() - ST["t0"], 1)}
        if ST["error"] is None:  # the tables' verdict was a pass: say what came after it
            _done(f"{'clip top: NOT RUN; ' if DENSE else ''}the warm-up RAISED after the tables: "
                  f"{'Out of Memory' if oom else msg[:200]}; stages: {_stage_words()}; {ST['verdict']}")  # fmt: skip
        else:
            _verdict()
        logger.warning(f"T1689 the warm-up raised after a verdict was written: {msg[:300]}")
        return
    ST["warmup_returned"] = True
    ST["after"]["warm-up returned"] = {"s": round(time.time() - t1, 1), "mem": _mem()}
    _append("setup.jsonl", {"kind": "pipeline", "warmup_returned": True, "cached": cached,
                            "attrs": {a: getattr(pipeline, a, None) for a in ATTRS}, **ST["after"]["warm-up returned"]})  # fmt: skip
    tables = ST["verdict"] or "no walk ran"
    if DENSE:
        _top_clip(pipeline, f"{tables}; every warm stage skipped")
        return
    whole = all((_last(s) or {}).get("result") == "ok" for s in STAGE_ORDER)
    _done(f"the tree's warm-up {'ENDED' if whole else 'did NOT end'}: {_stage_words()}; {tables}")


@pytest.fixture(autouse=True)
def _stop_gate():
    if COLLECT:
        yield
        return
    if ARM not in ARMS:
        pytest.fail(f"T1689_ARM must be one of {ARMS}, got {ARM!r}")
    if (_out() / "done").exists():
        logger.info(f"T1689 done already: arm {ARM} has its `done`; the device is not opened")
        pytest.skip(f"arm {ARM} is done already")
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        _out().mkdir(parents=True, exist_ok=True)
        (_out() / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1689 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1689 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1689(mesh_device):
    if COLLECT:
        return
    _out().mkdir(parents=True, exist_ok=True)
    (_out() / "stopped").unlink(missing_ok=True)
    load_was = pm.cache.load_model
    logger.info("T1689 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run(mesh_device)
        except KeyboardInterrupt as e:
            _STOP["armed"] = False
            (_out() / "stopped").write_text(f"{type(e).__name__}: {e}{_stop_note()}\n")
            logger.warning(f"T1689 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
            pm.cache.load_model = load_was
            _restore(MiniMaxH3TurboPipeline)
    except KeyboardInterrupt as e:
        _STOP["armed"] = False
        (_out() / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1689 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1689 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1689 body ends: the fixture closes the device")


# READY1689
