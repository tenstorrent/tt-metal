# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""FastH3 task 1679, cell "warmup-18": the H3 ref2va 4x8 warm-up as serving runs it, one process a job.

The pipeline is created with warmup=True (the tree's own warm-up, MINIMAX_H3_DYNAMIC_LENGTH=0 from the job script,
the tree's defaults otherwise). This file only watches: class-level wrappers write one row a rung to rungs.jsonl
(rung, bound or error, seconds, free device memory) and keep arm.json current.

arm `walk`:   the tree's ladder walk untouched (largest rung first, each rung one forced short generation).
              `done` when the walk returned (every rung bound or skipped) or a rung raised (the rung is named).
arm `tables`: phase 1 binds every rung's tables in one process without a forward (the forced generation is ended
              right before its first forward by an exception the tree's handlers do not catch), with free memory
              after each; phase 2 is the tree's walk again with all tables resident, so the top rung's forced
              generation runs at the fullest table state. `done` when phase 1 is whole and the top rung ran.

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
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import reference_from_video_file
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_turbo import MiniMaxH3TurboPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ.get("T1679_ROOT", "/mnt/raid/smarton/fasth3-d30u08/out/t1679"))
ARM = os.environ.get("T1679_ARM", "")
SHA = os.environ.get("T1679_SHA", "")
DEADLINE = float(os.environ.get("T1679_DEADLINE", "0") or 0)
EX = Path(os.environ.get("T1679_EX", "/mnt/raid/smarton/fasth3-d30u08/in/t1679"))
ADAPTERS = Path(os.environ.get("T1679_ADAPTERS", "/mnt/raid/smarton/fasth3-d30u08/models/lightx2v-h3-turbo"))
BROKER_JOB = os.environ.get("T1679_BROKER_JOB", "")
COLLECT = os.environ.get("T1679_COLLECT") == "1"
BUILD = os.environ.get("T1679_BUILD", "1") != "0"
NEED = float(os.environ.get("T1679_NEED", "300") or 300)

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
STOP_FILE = Path(os.environ.get("T1679_STOP_FILE") or (ROOT / "stop-request"))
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
    threading.Thread(target=_watch_stop, name="t1679-stop", daemon=True).start()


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
            raise KeyboardInterrupt("T1679 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1)}
        _append("setup.jsonl", rec)
        logger.info(f"T1679 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1679-staging"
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
            logger.info(f"T1679 {rec}")
            raise KeyboardInterrupt(
                f"T1679 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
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
    logger.info(f"T1679 {rec}")


if BUILD and not COLLECT:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__


# --- task 1679: watch the warm-up, one row a rung
ARMS = ("walk", "tables", "up")
FORCED = ("walk", "walk after tables", "up after tables")  # phases whose rows are whole forced generations
ST = {"dev": None, "rows": [], "ladder": None, "phase": None, "abort": False, "verdict": None, "walk_returned": False,
      "fitted": None, "after": {}, "cached": [], "t0": time.time(), "error": None, "tables_whole": False,
      "warmup_complete": False, "orig": {}, "earlier": None}  # fmt: skip


class _TablesBound(Exception):
    """ends a forced generation right before its first forward (arm tables, phase 1). Not a RuntimeError, so the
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


def _earlier(arm, phase):
    """rungs that a forced generation bound in an earlier job of `arm` (its rungs.jsonl on this box)"""
    out = set()
    try:
        for line in (ROOT / arm / "rungs.jsonl").read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("phase") == phase and r.get("result") == "bound" and r.get("commit") == SHA[:12]:
                out.add(int(r["rung"]))
    except OSError:
        pass
    return out


def _pick(rows, prefix):
    return sorted({r["rung"] for r in rows if str(r.get("result", "")).startswith(prefix)}, reverse=True)


def _verdict():
    rows, ladder = ST["rows"], ST["ladder"] or []
    forced = [r for r in rows if r.get("phase") in FORCED]
    tables = [r for r in rows if r.get("phase") == "tables"]
    frees = [r["mem"]["free_mb"] for r in rows if isinstance(r.get("mem"), dict) and isinstance(r["mem"].get("free_mb"), float)]
    rec = {"task": 1679, "arm": ARM, "commit": SHA, "broker_job": BROKER_JOB, "ladder": ladder, "ladder_rungs": len(ladder),
           "forced_bound": _pick(forced, "bound"), "forced_skipped": _pick(forced, "skipped"),
           "tables_bound": _pick(tables, "tables bound"), "tables_skipped": _pick(tables, "skipped"),
           "tables_whole": ST["tables_whole"], "first_error": ST["error"], "walk_returned": ST["walk_returned"],
           "fitted": ST["fitted"], "warmup_complete": ST["warmup_complete"], "after_walk": ST["after"],
           "min_free_mb_a_bank": min(frees) if frees else None, "verdict": ST["verdict"],
           "measured_in_earlier_jobs": ST.get("earlier"), "rows": rows}  # fmt: skip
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
    logger.info("T1679 rung " + line[:900])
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
    logger.info(f"T1679 done: {verdict}")


def _fail(rung, t1, e, what):
    msg = f"{type(e).__name__}: {e}"
    oom = "out of memory" in msg.lower()
    ST["error"] = {"rung": rung, "phase": ST["phase"], "what": what, "oom": oom, "error": msg[:1500]}
    _row({"rung": rung, "result": "error", "what": what, "oom": oom, "error": msg[:600],
          "s": round(time.time() - t1, 1), "mem": _mem()})  # fmt: skip
    _done(f"rung {rung} FAILS ({what}, phase {ST['phase']}): {'Out of Memory' if oom else msg[:200]}")


def _brief(request):
    if not isinstance(request, dict):
        return str(type(request).__name__)
    return {"num_frames": request.get("num_frames"), "keys": sorted(map(str, request))}


def _install(cls):
    names = ("_run_forced_fit", "_warm_denoise_buckets", "_before_step", "_warm_vae_decode", "_capture_traces",
             "_warm_prompt_encoder")  # fmt: skip
    ST["orig"] = {n: (n in cls.__dict__, cls.__dict__.get(n)) for n in names}
    fit0, walk0, step0, forced0 = cls._run_forced_fit, cls._warm_denoise_buckets, cls._before_step, cls._run_forced

    @functools.wraps(fit0)
    def fit(self, rung, prompt, generation_kwargs, *, shrink):
        t1 = time.time()
        logger.info(f"T1679 rung start {rung} phase {ST['phase']} shrink {shrink} frames {generation_kwargs.get('num_frames')}")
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
        if ARM == "tables" and ST["tables_whole"] and res is not None and rung == max(ST["ladder"]):
            n = len(_pick([r for r in ST["rows"] if r.get("phase") == "tables"], "tables bound"))
            _done(f"tables of {n} of {len(ST['ladder'])} rungs bound in one process, then the top rung {rung} ran "
                  f"its forced generation with all of them resident")  # fmt: skip
        return res

    @functools.wraps(step0)
    def before_step(self, *a, **k):
        if ST["abort"]:
            raise _TablesBound()
        return step0(self, *a, **k)

    @functools.wraps(walk0)
    def walk(self, prompt, generation_kwargs, overrides):
        ladder = [int(r) for r in self.bucket_ladder]
        ST["ladder"] = ladder
        attrs = {a: getattr(self, a, None) for a in ("task", "dynamic_length", "bucket_denoise")}
        _append("setup.jsonl", {"kind": "walk starts", "ladder": ladder, "ladder_n": len(ladder), **attrs,
                                "override_rungs": sorted(int(r) for r in overrides), "cached": ST["cached"],
                                "base_frames": generation_kwargs.get("num_frames"), "mem": _mem(),
                                "since_start_s": round(time.time() - ST["t0"], 1)})  # fmt: skip
        logger.info(f"T1679 walk starts: arm {ARM}, {len(ladder)} rungs {sorted(ladder, reverse=True)}, {attrs}")
        if attrs["task"] != "ref2va" or attrs["dynamic_length"] or not attrs["bucket_denoise"]:
            raise RuntimeError(f"T1679 not the served configuration (ref2va, bucketed): {attrs}")
        if NEW_RUNG not in ladder or len(ladder) < 18:
            raise RuntimeError(f"T1679 not the ladder with the new rung: {len(ladder)} rungs {ladder}")
        if any(c.get("cache") == "miss" for c in ST["cached"]):
            raise KeyboardInterrupt("T1679 a transformer leaf was converted and written in this job: no rung run, "
                                    "the next job loads it as a cache hit")  # fmt: skip
        if ARM in ("tables", "up"):
            ST["phase"] = "tables"
            shrunk, req = generation_kwargs, {}
            for rung in sorted(self.bucket_ladder, reverse=True):
                shrink = rung not in overrides
                kwargs = dict(overrides.get(rung, shrunk))
                t1, result, tries = time.time(), None, 0
                logger.info(f"T1679 rung start {rung} phase tables shrink {shrink} frames {kwargs.get('num_frames')}")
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
            ST["after"]["tables phase"] = {"since_start_s": round(time.time() - ST["t0"], 1), "mem": _mem(collect=True)}
            _verdict()
            logger.info(f"T1679 tables phase whole: {json.dumps(ST['after']['tables phase'])}")
        if ARM == "up":
            # the rungs no earlier job bound by a forced generation, smallest first, every rung's tables resident
            ST["phase"] = "up after tables"
            top, mine = _earlier("tables", "walk after tables"), _earlier("up", "up after tables")
            ST["earlier"] = {"arm tables, from the top": sorted(top, reverse=True), "arm up, from the bottom": sorted(mine)}
            logger.info(f"T1679 up: bound in earlier jobs {json.dumps(ST['earlier'])}")
            for rung in sorted(ladder):
                if rung in top or rung in mine or rung not in req:
                    continue
                kwargs, shrink = req[rung]
                fit(self, rung, prompt, kwargs, shrink=shrink)
            here = _pick([r for r in ST["rows"] if r.get("phase") == "up after tables"], "bound")
            left = [r for r in sorted(ladder, reverse=True) if r not in top and r not in mine and r not in here]
            _done(f"with every rung's tables resident, forced generations bound {len(top)} rungs from the top (arm tables), "
                  f"{len(mine)} in earlier up jobs and {len(here)} in this job, of {len(ladder)}; left without one: {left}")  # fmt: skip
            raise KeyboardInterrupt("T1679 arm up is whole: its `done` is written, nothing else to run")
        ST["phase"] = "walk" if ARM == "walk" else "walk after tables"
        fitted = walk0(self, prompt, generation_kwargs, overrides)
        ST["walk_returned"], ST["fitted"] = True, {int(r): _brief(q) for r, q in fitted.items()}
        ST["after"]["walk"] = {"since_start_s": round(time.time() - ST["t0"], 1), "mem": _mem()}
        missing = [r for r in sorted(ladder, reverse=True) if r not in fitted]
        _done(f"the tree's walk returned ({ST['phase']}): {len(fitted)} of {len(ladder)} rungs bound, not bound: {missing}")
        return fitted

    def stage(name):
        f0 = getattr(cls, name)

        @functools.wraps(f0)
        def f(self, *a, **k):
            t1, rec = time.time(), {"mem_before": _mem()}
            ST["after"][name] = rec
            logger.info(f"T1679 stage start {name}")
            try:
                res = f0(self, *a, **k)
            except KeyboardInterrupt:
                raise
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                rec.update(result="error", error=msg[:600], oom="out of memory" in msg.lower(),
                           s=round(time.time() - t1, 1), mem=_mem())  # fmt: skip
                _verdict()
                raise
            rec.update(result="ok", s=round(time.time() - t1, 1), mem=_mem())
            _verdict()
            logger.info(f"T1679 stage {name} ok {json.dumps(rec)[:400]}")
            return res

        setattr(cls, name, f)

    cls._run_forced_fit, cls._warm_denoise_buckets, cls._before_step = fit, walk, before_step
    for name in names[3:]:
        if hasattr(cls, name):
            stage(name)


def _restore(cls):
    for name, (own, f0) in ST["orig"].items():
        if own:
            setattr(cls, name, f0)
        elif name in cls.__dict__:
            delattr(cls, name)
    ST["orig"] = {}


def _run(mesh_device):
    ST["dev"], ST["t0"] = mesh_device, time.time()
    adapter = ADAPTERS / ADAPTER_FILE
    if not adapter.is_file():
        raise RuntimeError(f"T1679 the adapter file is missing: {adapter}")
    switches = {k: os.environ.get(k) for k in (*SWITCHES, "MINIMAX_H3_DRAM_PROBE")}
    _append("setup.jsonl", {"kind": "start", "commit": SHA, "switches": switches, "mem": _mem(), "load1": _load1(),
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
            raise RuntimeError(f"T1679 the cached weights of {sub} did not load as a cache hit: nothing converted")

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
        if ST["verdict"] is None:
            raise
        ST["after"]["raised"] = {"error": msg[:1500], "oom": oom, "since_start_s": round(time.time() - ST["t0"], 1)}
        if ST["error"] is None:  # the rungs' verdict was a pass: say what came after it
            _done(f"{ST['verdict']}; AFTER it the warm-up raised: {'Out of Memory' if oom else msg[:200]}")
        else:
            _verdict()
        logger.warning(f"T1679 the warm-up raised after a verdict was written: {msg[:300]}")
        return
    ST["warmup_complete"] = True
    ST["after"]["warm-up returned"] = {"s": round(time.time() - t1, 1), "mem": _mem()}
    _append("setup.jsonl", {"kind": "pipeline", "warmup_complete": True, "cached": cached,
                            "attrs": {a: getattr(pipeline, a, None) for a in ATTRS}, **ST["after"]["warm-up returned"]})  # fmt: skip
    _done(f"{ST['verdict'] or 'no walk ran'}; the whole warm-up returned")


@pytest.fixture(autouse=True)
def _stop_gate():
    if COLLECT:
        yield
        return
    if ARM not in ARMS:
        pytest.fail(f"T1679_ARM must be one of {ARMS}, got {ARM!r}")
    if (_out() / "done").exists():
        logger.info(f"T1679 done already: arm {ARM} has its `done`; the device is not opened")
        pytest.skip(f"arm {ARM} is done already")
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        _out().mkdir(parents=True, exist_ok=True)
        (_out() / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1679 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1679 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1679(mesh_device):
    if COLLECT:
        return
    _out().mkdir(parents=True, exist_ok=True)
    (_out() / "stopped").unlink(missing_ok=True)
    load_was = pm.cache.load_model
    logger.info("T1679 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run(mesh_device)
        except KeyboardInterrupt as e:
            _STOP["armed"] = False
            (_out() / "stopped").write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"T1679 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
            pm.cache.load_model = load_was
            _restore(MiniMaxH3TurboPipeline)
    except KeyboardInterrupt as e:
        _STOP["armed"] = False
        (_out() / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1679 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1679 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1679 body ends: the fixture closes the device")


# READY1679
