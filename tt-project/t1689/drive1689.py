# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""FastH3 task 1689, cell "warmup-18": the H3 ref2va 4x8 warm-up as serving runs it, one process a job.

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
# task 1689: the stages of the tree's warm-up after the walk that this job leaves out (vae, audio, prompt, traces
# or all), the clips it runs after the warm-up (b1, b2, b3), the seconds the clips need, and what a stage took before
SKIP = [x for x in os.environ.get("T1689_SKIP", "").split(",") if x]
CLIPS = [x for x in os.environ.get("T1689_CLIPS", "").split(",") if x]
CLIP_NEED = float(os.environ.get("T1689_CLIP_NEED", "0") or 0)
EST = {"vae": 172.0, "audio": 150.0, "prompt": 30.0, "traces": 60.0}
for _kv in os.environ.get("T1689_EST", "").split(","):
    if "=" in _kv:
        EST[_kv.split("=")[0]] = float(_kv.split("=")[1])
T1667 = Path(os.environ.get("T1689_T1667", "/mnt/raid/smarton/fasth3-d30u08/out/t1667/new"))
TOP_RUNG = 326656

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
ARMS = ("A", "A2", "A3", "B1", "B2", "C", "C68")
KIND = ARM[:1]
CL = {"tri": None, "want": None, "t0": 0.0, "lines": []}
FORCED = ("walk", "walk after tables", "up after tables")  # phases whose rows are whole forced generations
ST = {"dev": None, "rows": [], "ladder": None, "phase": None, "abort": False, "verdict": None, "walk_returned": False,
      "fitted": None, "after": {}, "cached": [], "t0": time.time(), "error": None, "tables_whole": False,
      "warmup_complete": False, "orig": {}, "earlier": None, "stages": [], "clips": [], "tree_ladder": None}  # fmt: skip


class _Cut(Exception):
    """raised by the hook before a step of a clip: the next forward would pass the job's deadline"""


class _WrongRung(Exception):
    """raised by the hook before the first step of a clip: the request padded to another rung than the one asked"""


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
    rec = {"task": 1689, "arm": ARM, "commit": SHA, "broker_job": BROKER_JOB, "ladder": ladder, "ladder_rungs": len(ladder),
           "forced_bound": _pick(forced, "bound"), "forced_skipped": _pick(forced, "skipped"),
           "tables_bound": _pick(tables, "tables bound"), "tables_skipped": _pick(tables, "skipped"),
           "tables_whole": ST["tables_whole"], "first_error": ST["error"], "walk_returned": ST["walk_returned"],
           "fitted": ST["fitted"], "warmup_complete": ST["warmup_complete"], "after_walk": ST["after"],
           "min_free_mb_a_bank": min(frees) if frees else None, "verdict": ST["verdict"],
           "measured_in_earlier_jobs": ST.get("earlier"), "stages": ST["stages"], "clips": ST["clips"],
           "skip": SKIP, "clips_asked": CLIPS, "clip_need_s": CLIP_NEED, "est": EST, "tree_ladder": ST["tree_ladder"],
           "cached": ST["cached"], "load1": _load1(), "rows": rows}  # fmt: skip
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
    _done(f"rung {rung} FAILS ({what}, phase {ST['phase']}): {'Out of Memory' if oom else msg[:200]}")


def _brief(request):
    if not isinstance(request, dict):
        return str(type(request).__name__)
    return {"num_frames": request.get("num_frames"), "keys": sorted(map(str, request))}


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
        if ARM == "tables" and ST["tables_whole"] and res is not None and rung == max(ST["ladder"]):
            n = len(_pick([r for r in ST["rows"] if r.get("phase") == "tables"], "tables bound"))
            _done(f"tables of {n} of {len(ST['ladder'])} rungs bound in one process, then the top rung {rung} ran "
                  f"its forced generation with all of them resident")  # fmt: skip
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
        return step0(self, *a, **k)

    @functools.wraps(walk0)
    def walk(self, prompt, generation_kwargs, overrides):
        ST["tree_ladder"] = sorted(int(r) for r in self.bucket_ladder)
        if KIND == "C":
            # the serving worker's ladder (ltx-server worker.py, h3_dense_ladder): every multiple of 2048 from 24576
            # to 131072 beside the tree's rungs; C68 is the control without the new rung
            keep = set(ST["tree_ladder"]) | set(range(24576, 131072 + 1, 2048))
            if ARM == "C68":
                keep.discard(NEW_RUNG)
            self.bucket_ladder = tuple(sorted(keep))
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
        want_n = {"C": 69, "C68": 68}.get(ARM, 18)
        if len(ladder) != want_n or (NEW_RUNG in ladder) == (ARM == "C68") or TOP_RUNG not in ladder:
            raise RuntimeError(f"T1689 not the ladder this arm asks for ({want_n} rungs): {len(ladder)} rungs {ladder}")
        if True:  # every arm of task 1689 binds each rung's tables without a forward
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
            ST["after"]["tables phase"] = {"since_start_s": round(time.time() - ST["t0"], 1), "mem": _mem(collect=True)}
            _verdict()
            logger.info(f"T1689 tables phase whole: {json.dumps(ST['after']['tables phase'])}")
        ST["walk_returned"], ST["fitted"] = True, {int(r): _brief(q) for r, (q, _) in req.items()}
        ST["verdict"] = f"tables of {len(req)} of {len(ladder)} rungs bound in one process, no forced generation"
        _verdict()
        return {rung: kw for rung, (kw, _) in req.items()}

    short_of = {"_warm_vae_decode": "vae", "_warm_audio_decode": "audio", "_warm_prompt_encoder": "prompt",
                "_capture_traces": "traces"}  # fmt: skip

    def stage(name):
        f0, short = getattr(cls, name), short_of[name]

        @functools.wraps(f0)
        def f(self, *a, **k):
            mine = [r for r in ST["stages"] if r["stage"] == short]
            rec = {"stage": short, "call": len(mine) + 1, "start_since_start_s": round(time.time() - ST["t0"], 1),
                   "mem_before": _mem()}  # fmt: skip
            ST["stages"].append(rec)
            audio = [r for r in ST["stages"] if r["stage"] == "audio"]
            why, est = None, EST.get(short, 0.0)
            if "all" in SKIP or short in SKIP:
                why = "skipped: on this job's skip list"
            elif short == "traces" and not (audio and audio[-1].get("result") == "ok"):
                why = "skipped: the audio decoder warm did not run in this job, and the audio capture needs it"
            elif CLIPS and DEADLINE and time.time() + est > DEADLINE - CLIP_NEED:
                why = (f"skipped: no room before the clips (it took {est} s before; "
                       f"{round(DEADLINE - CLIP_NEED - time.time(), 1)} s were left for stages)")  # fmt: skip
            if why:
                rec.update(result=why, s=0.0)
                _verdict()
                logger.info(f"T1689 stage {short} {why}")
                return None
            rec["result"] = "running"
            _verdict()
            t1 = time.time()
            logger.info(f"T1689 stage start {short} call {rec['call']}")
            try:
                res = f0(self, *a, **k)
            except KeyboardInterrupt:
                rec.update(result="cut", s=round(time.time() - t1, 1))
                _verdict()
                raise
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                rec.update(result="error", error=msg[:600], oom="out of memory" in msg.lower(),
                           s=round(time.time() - t1, 1), mem=_mem())  # fmt: skip
                _verdict()
                raise
            rec.update(result="ok", s=round(time.time() - t1, 1), mem=_mem(),
                       end_since_start_s=round(time.time() - ST["t0"], 1))  # fmt: skip
            _verdict()
            logger.info(f"T1689 stage {short} ok {json.dumps(rec)[:400]}")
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


def _variants(name):
    """the requests of a clip, tried in this order: (words, frames, references), and the rung it must pad to"""
    if name == "b1":
        return TOP_RUNG, [("two video+audio references (the same file twice), 328 frames", 328, ("va", "va")),
                          ("one video+audio and one video-only reference, 328 frames", 328, ("va", "v")),
                          ("two video+audio references, 311 frames", 311, ("va", "va"))]  # fmt: skip
    if name == "b2":
        return NEW_RUNG, [("task 1667's request: one full-length video+audio reference, 328 frames", 328, ("va",))]
    return None, [("one video+audio reference, 96 frames (4 s)", 96, ("va",)),
                  ("one video+audio reference, 90 frames", 90, ("va",))]  # fmt: skip


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def _find(obj, key):
    if isinstance(obj, dict):
        if key in obj:
            return obj[key]
        for v in obj.values():
            r = _find(v, key)
            if r is not None:
                return r
    return None


def _outputs(tri, result, name):
    video = np.asarray(result.video)
    fmt = getattr(result, "video_format", None)
    per = WIDTH * HEIGHT * 3 // 2 if fmt == "yuv420" else WIDTH * HEIGHT * 3
    sub = video[::8].astype(np.float32)
    tri["video"] = {"shape": list(video.shape), "dtype": str(video.dtype), "format": fmt, "bytes": int(video.nbytes),
                    "frames_out": round(video.nbytes / per, 3), "frames_asked": tri["frames"],
                    "mean": round(float(sub.mean()), 2), "std": round(float(sub.std()), 2),
                    "frame_to_frame_std_of_mean": round(float(sub.reshape(sub.shape[0], -1).mean(axis=1).std()), 3)}  # fmt: skip
    del sub
    audio = result.audio
    audio = audio.detach().float().cpu().numpy() if torch.is_tensor(audio) else np.asarray(audio, dtype=np.float32)
    audio = audio.reshape(-1, audio.shape[-1])
    tri["audio"] = {"shape": list(audio.shape), "finite": bool(np.isfinite(audio).all()),
                    "abs_max": round(float(np.abs(audio).max()), 4), "rms": round(float(np.sqrt((audio**2).mean())), 5),
                    "rate": getattr(result, "audio_sampling_rate", None) or getattr(result, "sampling_rate", None)}  # fmt: skip
    _verdict()
    vb = np.ascontiguousarray(video)
    ab = np.ascontiguousarray(audio.T).astype("<f4")
    tri["sha256"] = {"frames": hashlib.sha256(vb.data).hexdigest(), "audio": hashlib.sha256(ab.tobytes()).hexdigest()}
    _verdict()
    if name != "b2":
        return
    cmp = {"against": str(T1667)}
    tri["against_1667"] = cmp
    try:
        f0, a0 = T1667 / "frames.raw", T1667 / "audio.f32"
        cmp["frames_bytes"] = [int(vb.nbytes), f0.stat().st_size]
        cmp["audio_bytes"] = [int(ab.nbytes), a0.stat().st_size]
        cmp["audio_equal"] = ab.nbytes == a0.stat().st_size and _file_sha(a0) == tri["sha256"]["audio"]
        cmp["frames_equal"] = vb.nbytes == f0.stat().st_size and _file_sha(f0) == tri["sha256"]["frames"]
        try:
            cmp["noise_1667"] = _find(json.loads((T1667 / "arm.json").read_text()), "noise_sha256")
        except Exception as e:
            cmp["noise_1667"] = f"not read: {type(e).__name__}"
        if not cmp["frames_equal"] and vb.nbytes == f0.stat().st_size:
            old = np.memmap(f0, dtype=np.uint8, mode="r").reshape(vb.shape)
            d = vb[::8].astype(np.float32) - np.asarray(old[::8], dtype=np.float32)
            mse = float((d**2).mean())
            cmp["psnr_db_every_8th_frame"] = None if mse == 0 else round(10 * float(np.log10(255.0**2 / mse)), 2)
            cmp["max_abs_diff"] = int(np.abs(d).max())
            cmp["share_bytes_equal"] = round(float((d == 0).mean()), 4)
        if not cmp["audio_equal"] and ab.nbytes == a0.stat().st_size:
            olda = np.fromfile(a0, dtype="<f4").reshape(ab.shape)
            cmp["audio_max_abs_diff"] = round(float(np.abs(ab - olda).max()), 5)
    except Exception as e:
        cmp["error"] = f"{type(e).__name__}: {e}"[:300]
    _verdict()


def _clip(pipeline, name, prompt, refs):
    want, variants = _variants(name)
    rec = {"clip": name, "want_rung": want, "tries": [], "result": "running"}
    ST["clips"].append(rec)
    for words, frames, kinds in variants:
        for k in kinds:
            if k not in refs:
                refs[k] = reference_from_video_file(EX / "ref.mp4", with_audio=(k == "va"))
        left = DEADLINE - time.time() if DEADLINE else None
        tri = {"request": words, "frames": frames, "width": WIDTH, "height": HEIGHT, "seed": SEED, "steps": [],
               "events": [], "load1_start": _load1(), "mem_before": _mem(collect=True),
               "left_s_at_start": None if left is None else round(left, 1), "result": "running",
               "start_since_start_s": round(time.time() - ST["t0"], 1)}  # fmt: skip
        rec["tries"].append(tri)
        _verdict()
        draw0 = pm.draw_request_latents

        def draw(*a, _tri=tri, **kw):
            res = draw0(*a, **kw)
            try:
                _, v, au = res
                _tri["noise_sha256"] = {"video": _sha(v), "audio": _sha(au)}
            except Exception as e:
                _tri["noise_sha256"] = f"not read: {type(e).__name__}"
            return res

        def on_event(ev, _tri=tri):
            t, kind = round(time.time() - CL["t0"], 2), type(ev).__name__
            if kind == "DenoiseStep":
                m = _mem()
                _tri["steps"].append({"step": int(ev.step), "total": int(ev.total), "t": t, "free_mb": m.get("free_mb"),
                                      "largest_free_mb": m.get("largest_free_mb")})  # fmt: skip
                logger.info(f"T1689 clip {name} step {ev.step}/{ev.total} at {t} s free {m.get('free_mb')} "
                            f"largest {m.get('largest_free_mb')}")  # fmt: skip
            else:
                _tri["events"].append([kind, str(getattr(ev, "name", "")), t])

        logger.info(f"T1689 clip {name} starts: {words}; {tri['left_s_at_start']} s left")
        CL.update(tri=tri, want=want, t0=time.time(), lines=[])
        pm.draw_request_latents = draw
        _STOP["armed"] = True
        result = None
        try:
            result = pipeline(prompt, seed=SEED, on_event=on_event, num_frames=frames, height=HEIGHT, width=WIDTH,
                              references=[refs[k] for k in kinds])  # fmt: skip
        except KeyboardInterrupt:
            tri.update(result="cut by the job's stop", s=round(time.time() - CL["t0"], 2))
            rec["result"] = f"cut by the job's stop after {len(tri['steps'])} forwards"
            CL["tri"] = None
            _verdict()
            raise
        except _WrongRung as e:
            tri.update(result="wrong rung", error=str(e))
        except _Cut as e:
            tri.update(result="cut", error=str(e))
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            refused = isinstance(e, ValueError) and "rung" not in tri
            tri.update(result="refused before the first step" if refused else "error", error=msg[:800],
                       oom="out of memory" in msg.lower())  # fmt: skip
        finally:
            pm.draw_request_latents = draw0
            CL["tri"] = None
            tri.setdefault("s", round(time.time() - CL["t0"], 2))
            tri["load1_end"] = _load1()
            tri["lines"] = [x[:200] for x in CL["lines"][:8]]
        _STOP["armed"] = False  # what was read is written before a stop is taken
        tri["mem_after"] = _mem()
        free = [x["free_mb"] for x in tri["steps"] if isinstance(x.get("free_mb"), float)]
        big = [x["largest_free_mb"] for x in tri["steps"] if isinstance(x.get("largest_free_mb"), float)]
        ts = [tri.get("first_step_at_s")] + [x["t"] for x in tri["steps"]]
        tri["step_s"] = [round(b - a, 2) for a, b in zip(ts, ts[1:])] if ts[0] is not None else []
        tri["tightest_after_a_step"] = {"free_mb": min(free) if free else None, "largest_free_mb": min(big) if big else None,
                                        "note": "read after each step; the peak inside a forward is not read"}  # fmt: skip
        n = len(tri["steps"])
        if result is not None:
            tri["result"] = "ok"
            try:
                _outputs(tri, result, name)
            except Exception as e:
                tri["outputs_error"] = f"{type(e).__name__}: {e}"[:300]
            del result
        gc.collect()
        _verdict()
        if tri["result"] in ("wrong rung", "refused before the first step"):
            continue
        tight = tri["tightest_after_a_step"]
        rec["result"] = (f"{tri['result']}: rung {tri.get('rung')}, {n} forwards, {tri['s']} s, tightest free "
                         f"{tight['free_mb']} MB and largest free block {tight['largest_free_mb']} MB a bank"
                         + (f", {tri.get('error', '')[:160]}" if tri["result"] != "ok" else ""))  # fmt: skip
        _verdict()
        return tri
    rec["result"] = "no request of the list ran: " + "; ".join(f"{t['request']}: {t['result']} {t.get('error', '')[:120]}"
                                                               for t in rec["tries"])  # fmt: skip
    _verdict()
    return None


def _clips(pipeline, head):
    for f in ("ref.mp4", "prompt.txt"):
        if not (EX / f).is_file():
            raise RuntimeError(f"T1689 the clip input is missing: {EX / f}")
    prompt = (EX / "prompt.txt").read_text().strip()
    traced = any(r["stage"] == "traces" and r["result"] == "ok" for r in ST["stages"])
    if not traced:  # as task 1667 ran its clip: the audio decoder untraced, its buffers kept as for a trace
        pipeline._warming_audio_trace, pipeline.trace_audio = True, False
    ST["after"]["clips start"] = {"since_start_s": round(time.time() - ST["t0"], 1), "mem": _mem(collect=True),
                                  "audio_trace_captured": traced, "trace_audio": bool(getattr(pipeline, "trace_audio", None)),
                                  "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16]}  # fmt: skip
    least = {"b1": 150.0, "b2": 120.0, "b3": 45.0}
    refs = {}
    sink = logger.add(lambda m: CL["lines"].append(m.record["message"].rstrip()) if CL["tri"] is not None
                      and "packed sequence" in m.record["message"] else None, level="INFO")  # fmt: skip
    try:
        for name in CLIPS:
            left = DEADLINE - time.time() if DEADLINE else 1e9
            if left < least.get(name, 60.0):
                ST["clips"].append({"clip": name, "tries": [],
                                    "result": f"not started: {left:.0f} s left, it needs {least.get(name, 60.0):.0f} s at least"})  # fmt: skip
                _verdict()
                continue
            _clip(pipeline, name, prompt, refs)
    finally:
        logger.remove(sink)
    _done(head + "; clips: " + "; ".join(f"{c['clip']}: {c['result']}" for c in ST["clips"]))


def _run(mesh_device):
    ST["dev"], ST["t0"] = mesh_device, time.time()
    adapter = ADAPTERS / ADAPTER_FILE
    if not adapter.is_file():
        raise RuntimeError(f"T1689 the adapter file is missing: {adapter}")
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
        if ST["verdict"] is None:
            raise
        ST["after"]["raised"] = {"error": msg[:1500], "oom": oom, "since_start_s": round(time.time() - ST["t0"], 1)}
        if ST["error"] is None:  # the rungs' verdict was a pass: say what came after it
            _done(f"{ST['verdict']}; AFTER it the warm-up raised: {'Out of Memory' if oom else msg[:200]}")
        else:
            _verdict()
        logger.warning(f"T1689 the warm-up raised after a verdict was written: {msg[:300]}")
        return
    ST["warmup_complete"] = True
    ST["after"]["warm-up returned"] = {"s": round(time.time() - t1, 1), "mem": _mem()}
    _append("setup.jsonl", {"kind": "pipeline", "warmup_complete": True, "cached": cached,
                            "attrs": {a: getattr(pipeline, a, None) for a in ATTRS}, **ST["after"]["warm-up returned"]})  # fmt: skip
    ran = {r["stage"]: r["result"] for r in ST["stages"]}
    not_run = [f"{k} ({v[:60]})" for k, v in ran.items() if v != "ok"]
    head = f"{ST['verdict'] or 'no walk ran'}; the warm-up returned, stages after the walk that ran: " \
           f"{[k for k, v in ran.items() if v == 'ok']}, not run: {not_run}"  # fmt: skip
    if not CLIPS:
        _done(head)
        return
    _clips(pipeline, head)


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
            (_out() / "stopped").write_text(f"{type(e).__name__}: {e}\n")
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
