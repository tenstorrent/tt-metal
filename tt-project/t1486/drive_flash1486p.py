# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1463.py: task #1463, arms M-dev, M-host, M-dev2 and the swaps: HyperFlow Flash from an ltx-rt head
(run1463.sh). A copy of tt-project/t1444/drive_flash1444.py plus the embedding read-back (T1463_READBACK): the
transformer's two-time embedding, stage by stage, read from the device and set beside host float64 rows.

From tt-project/t1445/drive_flash1445.py (arm A, the author's branch on main), so a clip of this driver and its
arm-A twin share the request, the start-noise record and the kept files. The tree's own MiniMaxH3FlashPipeline
(task t2va, dit_fsdp=False, yuv420, warmup=False), weights from MINIMAX_H3_FLASH_PATH (fl2va_bf16). The arm is the
job's load-time environment, set by run1444.sh from the label (flashs*, flasho*, flashw*).
Plan tokens (T1205_PLAN), in order:
  [w][h](ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)   one clip; w = warm-up clip (rendered again in
      every process, no row), h = rendered by the 8-step HyperFlow adapter (f8, its own grid) instead of Flash;
      e = start + last picture, a = start picture only, t = text alone (the tracking shot, scene mo).
  swaph | swapf   swap the live pipeline to the 8-step HyperFlow adapter, or to Flash, in this process: the class and
      its attributes are put on the live object as serving's hot swap does (Flash through the tree's own
      MiniMaxH3FlashPipeline.adopt), then the tree's weights-switch steps of test_transformer_switch_minimax_h3.py.
T1205_FIRST=hyperflow builds the 8-step HyperFlow pipeline first (a swap job that goes to Flash); T1205_FIRST=file
builds the served single-file model first (T1463_FILE: built and loaded only, this driver renders nothing with it).
A clip token may end in a tag (-H0, -F1, ...): every render of a plan has a name of its own. swapx is the way back to
the single-file model. A way back from Flash is the tree's MiniMaxH3FlashPipeline.release; what the model shows
after each swap is kept in wayback.json. T1463_READBACK=hyperflow reads the 8-step HyperFlow's own two-time
embedding back (readback_hyperflow.json); T1463_TURBO_ADAPTER names LightX2V's 4-forward adapter (readback_turbo.json).
The load wrapper only times each load and refuses to convert a transformer or text encoder that has no leaf (this
job writes nothing large). Kept per row clip: frames/<clip>.yuv (lossless yuv420p), frames/<clip>.audio.npy,
<clip>.rows.npy, <clip>.mp4 by the tree's exporter and <clip>.json (written last); a warm-up clip keeps its mp4 and
json only. Never on a code branch.
"""
# READY1205

import hashlib
import json
import math
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

from safetensors import safe_open

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.tensor import from_torch, local_device_to_torch
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
ADAPTER = os.environ.get("T1205_ADAPTER", "")
FIRST = os.environ.get("T1205_FIRST", "flash")
READBACK = os.environ.get("T1463_READBACK", "")  # 1: after the clips; first: after the load
HOST64 = os.environ.get("T1463_HOST64", "")
FILE = os.environ.get("T1463_FILE", "")  # the served single-file model: built and loaded only, never rendered
FILE_LAYOUT = os.environ.get("T1463_FILE_LAYOUT", "comfy_pruned")
TURBO = os.environ.get("T1463_TURBO_ADAPTER", "")  # LightX2V's 4-forward adapter, for readback_turbo.json
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token
REQUEST = dict(num_frames=FRAMES, height=768, width=1344)
SEEDS = (44,)
TIMES = ROOT / "times.json"
# task 1486 (the only change against tt-project/t1467/drive_flash1467.py; the lines of tt-project/t1500/drive_flash1500.py):
# T1500_TELEM names telem1500.py; a host thread of this process reads the chips' telemetry (read-only). Every use is
# guarded: a telemetry failure is logged and never fails the test.
TELEM_MOD, TELEM = None, None
if os.environ.get("T1500_TELEM"):
    try:
        import importlib.util

        _ts = importlib.util.spec_from_file_location("telem1500", os.environ["T1500_TELEM"])
        TELEM_MOD = importlib.util.module_from_spec(_ts)
        _ts.loader.exec_module(TELEM_MOD)
    except Exception as _e:  # noqa: BLE001 - the clips matter more than the telemetry
        TELEM_MOD = None
        logger.warning(f"T1500 telemetry off, the module did not load: {_e!r}")


def _telem_mark(ev, **kw):
    if TELEM:
        try:
            TELEM.mark(ev, **kw)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"T1500 telemetry mark {ev} failed: {e!r}")


# ---- task 1486, the profiled cell: drive_flash1486.py plus the profile lines of tt-project/t1491/drive_flash1491.py ---
# T1491_PROF names prof1486.py (= prof1491.py); its hooks go in before any pipeline is built. A profiled clip ends
# when section T1491_PROF_STOP starts (audio: right after the last forward): no decode, no mp4, no clip json.
# T1486_PROF_PASS=warm: the clip only compiles the profiled kernels (small host FIFOs, short close), the run then stops
# and asks for one more job; prof: the kept profile. T1486_PROF_CLOSE: seconds the mesh close needs (the ops CSV is
# written there); the clip is cut at its next event when less is left, so the job ends by itself.
PROF = None
if os.environ.get("T1491_PROF"):
    import importlib.util

    _ps = importlib.util.spec_from_file_location("prof1486", os.environ["T1491_PROF"])
    PROF = importlib.util.module_from_spec(_ps)
    _ps.loader.exec_module(PROF)
    PROF.install()
PROF_NEED = float(os.environ.get("T1491_PROF_NEED", "250"))  # s left to start the profiled clip (clip + CSV write)
PROF_STOP = os.environ.get("T1491_PROF_STOP", "audio")
PROF_PASS = os.environ.get("T1486_PROF_PASS", "prof")
PROF_CLOSE = float(os.environ.get("T1486_PROF_CLOSE", "155"))
LADDER = os.environ.get("T1474_LADDER", "")  # fit512: a rung every 512 rows on top of the tree's 4x8 ladder (task 1474)

# MINIMAX_H3_AGMM_TABLE_FLOOR=1 is read by agmm_config.py of the scratch tree a918af9bf47e only. The box's tree
# ddc859a8060c has no such switch, so the same rule (the 11 lines of that tree's agmm_block_size) is put in here:
# a per-core row count past the swept ones whose only swept divisors are 1 and 2 takes the largest swept blocking.
FLOOR = "off"
if os.environ.get("MINIMAX_H3_AGMM_TABLE_FLOOR") == "1":
    import sys

    from models.tt_dit.models.transformers.minimax_h3 import agmm_config as _ac

    if hasattr(_ac, "TABLE_FLOOR_FLAG"):
        FLOOR = "tree"
    else:
        _block0 = _ac.agmm_block_size
        try:
            import models.tt_dit.models.transformers.minimax_h3.token_refiner_minimax_h3  # noqa: F401 - holds the function by name
        except ImportError:
            pass

        def _block_floor(k, n, m):
            per_core_m = _ac._per_core_m(m, n)
            swept = [pcm for (kk, nn, pcm) in _ac.AGMM_BLOCK_SIZES if kk == k and nn == n]
            divisors = [pcm for pcm in swept if per_core_m % pcm == 0]
            if not divisors:
                return None
            best = max(divisors)
            if best <= 2 < per_core_m:
                best = max(swept)
            return _ac.AGMM_BLOCK_SIZES[(k, n, best)]

        # every loaded module that holds the tree's function by name: agmm_config itself and the token refiner
        _n_patched = 0
        for _name, _mod in list(sys.modules.items()):
            if _name.startswith("models.tt_dit") and _mod is not None and _mod.__dict__.get("agmm_block_size") is _block0:
                _mod.agmm_block_size = _block_floor
                _n_patched += 1
        FLOOR = f"driver ({_n_patched} modules)"
        try:  # for the record: the blocking before and after at 9728 rows a device (fit512's length) and at 10336 (the tree's rung)
            _kn = sorted({(a, b) for (a, b, _q) in _ac.AGMM_BLOCK_SIZES})
            FLOOR += " " + json.dumps({f"{a}x{b}@{r}": [_block0(a, b, r), _block_floor(a, b, r)] for (a, b) in _kn for r in (9728, 10336)})
        except Exception as _e:  # noqa: BLE001 - a record only
            FLOOR += f" (no probe: {_e!r})"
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


TOKEN = re.compile(r"(w)?(h)?(ex4|mo)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44)(?:-([A-Z][0-9]))?")
COLD_S = {107: 60.0, 124: 60.0, 243: 45.0, 362: 135.0}  # time a first clip of its kind must still have (243: 20-42 s in job 748)
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


def _plan():
    """One dict per plan token: a clip (ex4s-n243-f6-e-s44, its warm-up wex4s-n243-f6-e-s44, the HyperFlow clip
    hex4s-n243-f8-e-s44) or a swap (swaph, swapf)."""
    todo = []
    for tok in PLAN:
        if tok in ("swaph", "swapf", "swapx"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash", "swapx": "file"}[tok], name=f"{MODEL}-{tok}"))
            continue
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(swap=None, warm=bool(m.group(1)), hyper=bool(m.group(2)), scene=m.group(3), frames=int(m.group(4)), forwards=int(m.group(5)), mode=m.group(6), seed=int(m.group(7)), name=f"{MODEL}-{tok}")
        assert c["forwards"] == 8 if c["hyper"] else c["forwards"] in FLASH_SIGMA_GRIDS, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] == "mo") == (c["mode"] == "t"), f"{tok}: the tracking shot is text alone, the hedgehog has pictures"
        todo.append(c)
    names = [c["name"] for c in todo if not c["swap"]]
    assert len(names) == len(set(names)), f"a clip name repeats in the plan (tag each render: -H0, -F1, ...): {names}"
    return todo


_plan()  # at import: a bad plan fails the CPU collect, before any job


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

# ---- the load and the swap ------------------------------------------------------------------------------------------

loads = []
_orig_load_model = cache.load_model

# --- task 1467 (the only change against tt-project/t1463/drive_flash1463.py, with the `not BUILD` below) -------------
# T1467_BUILD=1, for a box whose weight cache is empty: a leaf that is missing is converted and written here instead of
# refused. The writer is task 1452's (drive1452.py): each tensor goes to <leaf>.t1467-staging by a rename, a tensor
# already there is kept, and the write stops before the job's deadline, so the job ends by itself; the next job
# converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
BUILD = os.environ.get("T1467_BUILD") == "1"
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1467 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1), "job": JOB}
        _append("setup.jsonl", rec)
        logger.info(f"T1467 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1467-staging"
    part = staging / "_part"
    part.mkdir(parents=True, exist_ok=True)
    params = list(c._walk_parameters(tt_model))
    t0, wrote, had, size = time.time(), 0, 0, 0
    for name, p in params:
        f = staging / f"{name}.tensorbin"
        if f.exists():
            had += 1
            continue
        if time.time() + 10 > DEADLINE:
            rec = {"kind": "build stopped", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
                   "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1), "job": JOB}
            _append("setup.jsonl", rec)
            logger.info(f"T1467 {rec}")
            raise KeyboardInterrupt(f"T1467 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on")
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
    except OSError:  # an incomplete leaf sits there (load_model found it unusable): swap, as the tree does
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {"kind": "leaf built", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
           "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1), "job": JOB}
    _append("setup.jsonl", rec)
    logger.info(f"T1467 {rec}")


if BUILD:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable
# --- end of task 1467's change ---------------------------------------------------------------------------------------



def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if not BUILD and sub.startswith(("transformer", "text_encoder", "comfy")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():

        def refuse():
            raise RuntimeError(f"T1205 no converted leaf for '{sub}': this job converts and writes nothing large")

        kw = kw | {"get_torch_state_dict": refuse}
    t0 = time.perf_counter()
    out = _orig_load_model(tt_model, **kw)
    loads.append({"subfolder": sub, "seconds": round(time.perf_counter() - t0, 1)})
    logger.info(f"T1205 load '{sub}': {loads[-1]['seconds']} s ({_left():.0f} s left)")
    return out


def _as_hyperflow(pipeline):
    """The Turbo class and its adapter attributes on the live pipeline, what MiniMaxH3TurboPipeline.__init__ sets."""
    settings = pt.resolve_adapter_settings(
        lora_path=ADAPTER, lora_strength=1.0, video_shift=None, audio_shift=None, default_video_shift=pm.VIDEO_SHIFT, default_audio_shift=pm.AUDIO_SHIFT
    )
    with safe_open(str(settings.lora_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    pipeline.__class__ = pt.MiniMaxH3TurboPipeline
    pipeline.lora_path, pipeline.lora_strength = settings.lora_path, 1.0
    pipeline._lora_digest = pt._file_digest(settings.lora_path)
    pipeline.merged_targets = pipeline.merged_dense = pipeline.merged_sets = None
    pipeline._time_embedder_states = None
    pipeline.video_shift, pipeline.audio_shift = settings.video_shift, settings.audio_shift
    pipeline.hyperflow = pt.MiniMaxH3HyperFlow.from_adapter_metadata(metadata, video_shift=settings.video_shift, audio_shift=settings.audio_shift)


def _snapshot(pipeline):
    """What the live model shows: the rows of the way-back checks."""
    tr = pipeline._transformer
    two = getattr(tr, "two_time", None)
    return {
        "class": type(pipeline).__name__,
        "temb_from_host": bool(getattr(tr, "temb_from_host", False)),
        "two_time": None if two is None else {"gate": float(two.gate)},
        "blocks": len(tr.transformer_blocks) if hasattr(tr, "transformer_blocks") else None,
        "video_shift": None if pipeline.video_shift is None else float(pipeline.video_shift),
        "audio_shift": None if pipeline.audio_shift is None else float(pipeline.audio_shift),
        "transformer_file": None if pipeline.transformer_file is None else str(pipeline.transformer_file),
        "transformer_layout": pipeline.transformer_layout,
        "adaln_t_table": getattr(pipeline, "_adaln_t_table", None) is not None,
        "pdd": getattr(pipeline, "_pdd", None) is not None,
        "cache_subfolder": pipeline._transformer_spec()["subfolder"],
    }


def _check(pipeline, live, home, index, to, after):
    """A check never costs a clip: a fault in the check is a record too."""
    try:
        _check_rows(pipeline, live, home, index, to, after)
    except Exception as e:  # noqa: BLE001
        why = f"the check itself failed: {type(e).__name__}: {e}"[:600]
        rec = {"swap": index, "to": to, "checked_after": after, "ok": False, "problems": [why], "job": JOB, "tree": os.environ.get("T1205_SHA")}
        path = ROOT / "wayback.json"
        kept = json.loads(path.read_text()) if path.exists() else {}
        kept[f"{index}-{to}"] = rec
        path.write_text(json.dumps(kept, indent=1) + "\n")
        logger.warning(f"T1205 wayback {index}-{to}: {why}")


def _check_rows(pipeline, live, home, index, to, after):
    """One swap's record in wayback.json: what the swapped-in model shows, beside what it must show. A way back to
    the model built first is held against that model's rows at the load (`home`). Never raises: a record."""
    now = _snapshot(pipeline)
    if live == "flash":
        want = {"class": "MiniMaxH3FlashPipeline", "temb_from_host": True, "two_time": None, "blocks": len(pipeline.flash_layout.kept_blocks)}
        want |= {"video_shift": float(pm.VIDEO_SHIFT), "audio_shift": float(pm.AUDIO_SHIFT), "transformer_file": None, "transformer_layout": "diffusers", "adaln_t_table": False, "pdd": False}
    else:
        want = {k: v for k, v in home.items() if k != "two_time"} if FIRST == live else {}
        want["temb_from_host"] = False
        want["two_time"] = {"gate": float(pipeline.hyperflow.gate)} if live == "hyperflow" else None
    problems = [f"{k}: {now[k]!r}, expected {v!r}" for k, v in want.items() if now[k] != v]
    rec = {"swap": index, "to": to, "checked_after": after, "ok": not problems, "problems": problems, "now": now, "expected": want}
    rec |= {"job": JOB, "tree": os.environ.get("T1205_SHA"), "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = ROOT / "wayback.json"
    kept = json.loads(path.read_text()) if path.exists() else {}
    kept[f"{index}-{to}"] = rec
    path.write_text(json.dumps(kept, indent=1) + "\n")
    logger.info(f"T1205 wayback {index}-{to} after {after}: ok={rec['ok']} {problems} now={json.dumps(now)}")


def _swap(pipeline, to):
    """One swap of the live pipeline's model: the new class and attributes (Flash by the tree's adopt, the way back
    by its release), then the tree's weights-switch steps."""
    t0 = time.perf_counter()
    before = (type(pipeline).__name__, pipeline._dit_weight_mode())
    if to == "flash":
        for key in ("H3_TRANSFORMER_FILE", "H3_TRANSFORMER_LAYOUT"):
            os.environ.pop(key, None)
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=FLASH)
        how = "adopt"
    elif hasattr(pipeline, "_adopted_from"):
        MiniMaxH3FlashPipeline.release(pipeline)
        how = "release"
        # no hand step after release (land head ddc859a8060c on): a server swaps with adopt and release only
        if to != "hyperflow":
            os.environ.update(H3_TRANSFORMER_FILE=FILE, H3_TRANSFORMER_LAYOUT=FILE_LAYOUT)
    else:
        assert to == "hyperflow", f"swap to {to}: only release leads back to a single-file model"
        _as_hyperflow(pipeline)
        how = "class and attributes set by the driver (a pipeline built as Flash has no adopt to release)"
    if to == "hyperflow":
        assert isinstance(pipeline, pt.MiniMaxH3TurboPipeline) and pipeline.hyperflow is not None, f"swap to hyperflow left {type(pipeline).__name__}"
    elif to == "file":
        assert type(pipeline) is pm.MiniMaxH3Pipeline and str(pipeline.transformer_file) == FILE, f"swap to the file model left {type(pipeline).__name__} {pipeline.transformer_file}"
    new = pipeline._build_transformer()
    pipeline.release_traces()
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False
    pipeline._transformer.deallocate_weights()
    cache.load_model(new, **pipeline._transformer_spec())
    pipeline._transformer = new
    rec = {"kind": "swap", "to": to, "how": how, "from": list(before), "now": [type(pipeline).__name__, pipeline._dit_weight_mode()], "seconds": round(time.perf_counter() - t0, 1)}
    rec.update(video_shift=pipeline.video_shift, audio_shift=pipeline.audio_shift, blocks=len(new.transformer_blocks) if hasattr(new, "transformer_blocks") else None)
    _append("setup.jsonl", rec)
    logger.info(f"T1205 swap: {json.dumps(rec)} ({_left():.0f} s left)")


# ---- the clips ---------------------------------------------------------------------------------------------------


def _save_noise(seed, out, kw, kind):
    """The request's start noise: what `draw_request_latents` returned for torch.Generator().manual_seed(seed); the
    rows themselves once per seed."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {"model": MODEL, "seed": seed, "generator": "torch.Generator().manual_seed(seed)", "request": dict(REQUEST), "tree": os.environ.get("T1205_SHA")}
    meta["draw_kwargs"] = {k: _plain(v) for k, v in kw.items() if isinstance(v, (int, float, str, tuple, list))}
    sums = {}
    for part, rows in (("video", out[1]), ("audio", out[2])):
        a = np.ascontiguousarray(rows.float().numpy())
        sums[part] = hashlib.sha256(a.tobytes()).hexdigest()
        meta[part] = {"file": f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}-{part}.npy", "shape": list(a.shape), "dtype": str(a.dtype), "sha256_of_bytes": sums[part]}
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
    (folder / f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}"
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
        if PROF:
            PROF.mark(name, rec)
        with open(ROOT / "progress.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if PROF:
            if kind == "SectionStart" and rec.get("name") == PROF_STOP:
                raise PROF.Stop
            if _left() < PROF_CLOSE:  # the mesh close (the ops CSV write) must still fit: cut the clip here
                raise OutOfTime(f"{name}: {_left():.0f} s left at {kind} {rec.get('name', rec.get('step', ''))}, the close needs {PROF_CLOSE:.0f} s")

    pics = {} if mode == "t" else {"image": image} if mode == "a" else {"image": image, "last_image": last}
    steps_kw = {} if c["hyper"] else {"num_inference_steps": forwards + 1}  # the adapter runs its own grid
    _telem_mark("render_start", phase=f"render:{name}", clip=name, pc0=round(t, 4))
    out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
    call_s = time.perf_counter() - t
    _telem_mark("render_end", phase="idle", clip=name, call_s=round(call_s, 3))
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": scene,
        "mode": {"t": "text alone", "a": "start frame only (image=)", "e": "start + last frame (image=, last_image=)"}[mode],
        "end_picture": END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": forwards + 1,
        "grid": None if c["hyper"] else _plain(FLASH_SIGMA_GRIDS[forwards]),
        "rendered_by": type(pipeline).__name__,
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "request": dict(REQUEST),
        "start_picture": FRAME if mode != "t" else None,
        "first_clip_of_process": first,
        "first_of_kind_in_process": c["first_of_kind"],
        "first_of_grid_in_process": c["first_of_grid"],
        "warm_up_clip": c["warm"],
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
    if not c["warm"]:  # a warm-up clip is no row: its lossless frames are not kept
        video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
        os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
    os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    if req.get("rows") is not None and not c["warm"]:
        rows = req.pop("rows")
        np.save(ROOT / f"{name}.rows.tmp.npy", rows)
        os.replace(ROOT / f"{name}.rows.tmp.npy", ROOT / f"{name}.rows.npy")
        rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
    t1 = time.perf_counter()
    export_video_audio_yuv(video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate))
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
    (ROOT / f"{name}.json").write_text(json.dumps({"job": JOB, "tree": os.environ.get("T1205_SHA"), **rec}, indent=1) + "\n")
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t

# ---- the embedding read-back (task 1463) ----------------------------------------------------------------------------

KEYS = ("linear_1.weight", "linear_1.bias", "linear_2.weight", "linear_2.bias")
KINDS = ("video", "audio", "condition_video", "condition_audio")


def _err(dev, ref):
    """Per row: largest and mean absolute error, and both over the row's largest absolute reference value."""
    d = (dev.double() - ref.double()).abs()
    top = ref.double().abs().amax(dim=-1).clamp_min(1e-30)
    r3 = lambda v: [float(f"{float(x):.3g}") for x in v]  # noqa: E731
    return {"max_abs": r3(d.amax(dim=-1)), "mean_abs": r3(d.mean(dim=-1)), "max_rel": r3(d.amax(dim=-1) / top), "mean_rel": r3(d.mean(dim=-1) / top), "ref_top": r3(top)}


def _embedder_states(pipeline):
    """Host float64 weights of the time embedder and the endpoint embedder of the live model."""
    if isinstance(pipeline, MiniMaxH3FlashPipeline):
        raw = pipeline._read_checkpoint_tensors([p + k for p in ("time_embedder.", "endpoint_time_embedder.") for k in KEYS])
        return tuple({k: raw[p + k].double() for k in KEYS} for p in ("time_embedder.", "endpoint_time_embedder."))
    states = pipeline._time_embedder_states
    if states is None:
        states = pipeline._fused_time_embedder_states()
    assert states is not None, f"{type(pipeline).__name__}: no host state of the time embedders"
    return tuple({k: states[n][k].double() for k in KEYS} for n in ("time_embedder", "endpoint_time_embedder"))


def _readback_stages(pipeline, mesh_device, ref=None):
    tr = pipeline._transformer
    two = getattr(tr, "two_time", None)
    if two is None:
        return {"skipped": "the live transformer has two_time None"}, {}
    tp, gate = tr.time_proj, float(two.gate)
    time_state, end_state = _embedder_states(pipeline)
    width = int(time_state["linear_2.weight"].shape[0])
    if ref is None:
        ref = torch.load(HOST64, map_location="cpu", weights_only=True) if HOST64 else {}
    t = torch.cat([ref[f"{k}/t"].double().reshape(-1) for k in KINDS])
    r = torch.cat([ref[f"{k}/r"].double().reshape(-1) for k in KINDS])
    n = int(t.numel())
    names = [f"{k}{i}" for k in KINDS for i in range(n // len(KINDS))]
    half = tp.num_channels // 2
    exponent = -math.log(tp.max_period) * torch.arange(half, dtype=torch.float64) / (half - tp.downscale_freq_shift)
    scale = float(tp.scale)

    def proj64(levels, factor):
        emb = scale * levels[:, None] * factor
        return torch.cat([emb.cos(), emb.sin()] if tp.cos_first else [emb.sin(), emb.cos()], dim=-1)

    def lin(x, state, i):
        return x @ state[f"linear_{i}.weight"].T + state[f"linear_{i}.bias"]

    def host(levels, state):  # the whole chain in float64
        p = proj64(levels, exponent.exp())
        h1 = lin(p, state, 1)
        hid = torch.nn.functional.silu(h1)
        return {"proj": p, "linear_1": h1, "silu": hid, "linear_2": lin(hid, state, 2)}

    def upload(levels):
        rows = torch.zeros(32 * math.ceil(n / 32), dtype=torch.float32)
        rows[:n] = levels.float()
        return from_torch(rows.reshape(1, 1, -1, 1), device=mesh_device, dtype=ttnn.float32)

    def down(x):
        out = local_device_to_torch(x).double()
        return out.reshape(-1, out.shape[-1])[:n]

    def device(levels_dev, embedder):
        p = tr.time_proj(levels_dev)
        h1 = embedder.linear_1(p)
        hid = ttnn.silu(h1)
        return {"proj": p, "linear_1": h1, "silu": hid, "linear_2": embedder.linear_2(hid)}

    t_dev, r_dev = upload(t), upload(r)
    dev_t, dev_r = device(t_dev, tr.time_embedder), device(r_dev, two.embedder)
    mix_dev = ttnn.add(dev_t["linear_2"], ttnn.multiply(ttnn.subtract(dev_r["linear_2"], dev_t["linear_2"]), two.gate))
    whole_dev = tr.time_embedding(t_dev, r_dev)
    got = {f"{s}_{x}": down(v) for x, d in (("t", dev_t), ("r", dev_r)) for s, v in d.items()}
    got["mix"], got["whole"] = down(mix_dev), down(whole_dev)
    for v in (*dev_t.values(), *dev_r.values(), mix_dev, whole_dev, t_dev, r_dev):
        ttnn.deallocate(v)

    h_t, h_r = host(t, time_state), host(r, end_state)
    mix64 = h_t["linear_2"] + gate * (h_r["linear_2"] - h_t["linear_2"])
    f32 = torch.exp((-math.log(tp.max_period) * torch.arange(half, dtype=torch.float32)) / (half - tp.downscale_freq_shift)).double()
    rec = {"rows": names, "gate": gate, "scale": scale, "cos_first": bool(tp.cos_first), "width": width, "device_width": int(got["mix"].shape[-1])}
    rec["t"], rec["r"] = [float(x) for x in t], [float(x) for x in r]
    acc, loc = {}, {}
    for x, levels, h, state in (("t", t, h_t, time_state), ("r", r, h_r, end_state)):
        emb = got[f"linear_2_{x}"]
        acc[x] = {s: _err(got[f"{s}_{x}"][:, : h[s].shape[-1]], h[s]) for s in h}
        loc[x] = {
            "proj": _err(got[f"proj_{x}"], proj64(levels.float().double(), f32)),
            "linear_1": _err(got[f"linear_1_{x}"], lin(got[f"proj_{x}"], state, 1)),
            "silu": _err(got[f"silu_{x}"], torch.nn.functional.silu(got[f"linear_1_{x}"])),
            "linear_2": _err(emb[:, :width], lin(got[f"silu_{x}"], state, 2)),
        }
        rec[f"pad_max_abs_{x}"] = float(emb[:, width:].abs().max()) if emb.shape[-1] > width else 0.0
    et, er = got["linear_2_t"], got["linear_2_r"]
    rec["accumulated"], rec["local"] = acc, loc
    rec["mix_accumulated"] = _err(got["mix"][:, :width], mix64)
    rec["mix_local"] = _err(got["mix"], et + gate * (er - et))
    rec["whole_vs_host64"] = _err(got["whole"][:, :width], mix64)
    rec["whole_vs_staged"] = _err(got["whole"], got["mix"])
    rec["cancellation"] = [float(f"{float(x):.3g}") for x in torch.maximum(h_t["linear_2"].abs().amax(-1), h_r["linear_2"].abs().amax(-1)) / mix64.abs().amax(-1)]
    if all(f"{k}/mix" in ref for k in KINDS):
        filed = torch.cat([ref[f"{k}/mix"].double().reshape(-1, ref[f"{k}/mix"].shape[-1])[:, :width] for k in KINDS])
        rec["host64_file_max_abs"] = float((filed - mix64).abs().max()) if filed.shape == mix64.shape else f"shape {tuple(filed.shape)}"
    got["host_mix"] = mix64
    return rec, got


def _readback(pipeline, mesh_device, name="readback", ref=None, extra=None):
    """The read-back never costs a clip: its error is a record of its own."""
    t0 = time.perf_counter()
    base = {"kind": "readback", "pipeline": type(pipeline).__name__, "tree": os.environ.get("T1205_SHA"), "job": JOB, "when": READBACK}
    try:
        try:
            pipeline.release_traces()
        except Exception as e:  # noqa: BLE001
            base["release_traces"] = f"{type(e).__name__}: {e}"[:200]
        rec, got = _readback_stages(pipeline, mesh_device, ref)
        if got:
            torch.save(got, ROOT / f"{name}.pt")
        rec = base | (extra or {}) | rec | {"seconds": round(time.perf_counter() - t0, 1)}
        (ROOT / f"{name}.json").write_text(json.dumps(rec) + "\n")
        top = lambda e: max(e["max_rel"])  # noqa: E731
        if "local" in rec:
            short = {x: {s: top(e) for s, e in rec["local"][x].items()} for x in ("t", "r")}
            logger.info(f"T1205 readback: {rec['seconds']} s; largest op-local error over the row's top value {json.dumps(short)}; mix against host float64 {top(rec['mix_accumulated'])}, the whole call {top(rec['whole_vs_host64'])} ({_left():.0f} s left)")
        else:
            logger.info(f"T1205 readback: {json.dumps(rec)}")
    except (OutOfTime, KeyboardInterrupt):
        raise
    except Exception as e:  # noqa: BLE001
        import traceback

        base |= {"error": f"{type(e).__name__}: {e}"[:600], "traceback": traceback.format_exc()[-1500:]}
        (ROOT / f"{name}.error.json").write_text(json.dumps(base) + "\n")
        logger.warning(f"T1205 readback failed: {base['error']}")


def _own_levels(pipeline):
    """(t, r) of every slot kind on the live HyperFlow model's own grid, as embed_cpu.py built Flash's: the keys of
    the host float64 file (<kind>/t, <kind>/r)."""
    try:
        from models.tt_dit.pipelines.minimax_h3 import packing

        aug = float(packing.MINIMAX_H3_KEYFRAME_NOISE_AUG)
    except (ImportError, AttributeError):
        aug = 0.999
    one = float(getattr(pm, "MINIMAX_H3_AUDIO_CONDITION_TIMESTEP", 1.0))
    contract = pipeline.hyperflow
    out, scheds = {}, {}
    for kind, shift in (("video", pipeline.video_shift), ("audio", pipeline.audio_shift)):
        s = pt.MiniMaxH3Scheduler(shift=shift)
        s.set_timesteps(sigmas=contract.modality_sigmas(shift))
        scheds[kind] = s
        out[f"{kind}/t"], out[f"{kind}/r"] = s.timesteps.clone(), contract.endpoints(s.sigmas)
    t = scheds["video"].timesteps
    cond = torch.tensor([max(float(x), aug) for x in t], dtype=torch.float32)
    out["condition_video/t"], out["condition_video/r"] = cond, cond.clone()  # conditioning slots keep r == t
    ones = torch.full((len(t),), one, dtype=torch.float32)
    out["condition_audio/t"], out["condition_audio/r"] = ones, ones.clone()
    meta = {"sigmas": [float(x) for x in contract.sigmas], "gate": float(contract.gate), "forwards": int(contract.num_forwards)}
    meta |= {"video_shift": float(pipeline.video_shift), "audio_shift": float(pipeline.audio_shift), "keyframe_noise_aug": aug, "audio_condition_timestep": one}
    return out, meta


def _readback_hyperflow(pipeline, mesh_device):
    """The 8-step HyperFlow's own two-time embedding at its own steps and gate, by the method of readback.json."""
    try:
        if getattr(pipeline._transformer, "two_time", None) is None:
            pipeline._prepare_transformer()  # no render in this process yet: Turbo attaches the endpoint embedder here
        ref, meta = _own_levels(pipeline)
    except (OutOfTime, KeyboardInterrupt):
        raise
    except Exception as e:  # noqa: BLE001
        rec = {"kind": "readback", "error": f"{type(e).__name__}: {e}"[:600], "job": JOB, "tree": os.environ.get("T1205_SHA")}
        (ROOT / "readback_hyperflow.error.json").write_text(json.dumps(rec) + "\n")
        logger.warning(f"T1205 readback_hyperflow failed before the device: {rec['error']}")
        return
    _readback(pipeline, mesh_device, name="readback_hyperflow", ref=ref, extra={"model": "8-step HyperFlow", "adapter": ADAPTER, "grid": meta})


def _turbo_record():
    """LightX2V's 4-forward Turbo adapter: has it a two-time embedding to read back at all? Its header only."""
    rec = {"kind": "readback_turbo", "adapter": TURBO, "tree": os.environ.get("T1205_SHA"), "job": JOB}
    try:
        with safe_open(TURBO, framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
            keys = sorted(k for k in handle.keys() if "time_embedder" in k)
        contract = pt.MiniMaxH3HyperFlow.from_adapter_metadata(metadata, video_shift=pm.VIDEO_SHIFT, audio_shift=pm.AUDIO_SHIFT)
        rec.update(metadata={k: str(v)[:200] for k, v in metadata.items()}, time_embedder_keys=keys[:16], hyperflow_contract=contract is not None)
        rec["sol_preset"] = pt.LIGHTX2V_SOL_PRESETS.get(Path(TURBO).stem)
        if contract is None and not keys:
            rec["applicable"] = False
            rec["why"] = (
                "the adapter has no hyperflow header and no time_embedder or endpoint_time_embedder weights: "
                "MiniMaxH3TurboPipeline.hyperflow is None for it, its transformer keeps the base model's one time "
                "embedder (two_time None) and there is no gate: it has no two-time embedding to read back"
            )
        else:
            rec["applicable"] = True
            rec["why"] = "the adapter carries a HyperFlow contract or time-embedder weights: no read-back of it is written in this driver"
    except Exception as e:  # noqa: BLE001 - a record, never a clip's cost
        rec.update(applicable=None, error=f"{type(e).__name__}: {e}"[:600])
    (ROOT / "readback_turbo.json").write_text(json.dumps(rec) + "\n")
    logger.info(f"T1205 readback_turbo: {json.dumps(rec)[:700]}")


def _run(mesh_device):
    todo = _plan()
    if TURBO and not (ROOT / "readback_turbo.json").exists():
        _turbo_record()
    want_readback = READBACK in ("1", "first") and not (ROOT / "readback.json").exists() and not (ROOT / "readback.error.json").exists()
    want_hyper = READBACK == "hyperflow" and not (ROOT / "readback_hyperflow.json").exists() and not (ROOT / "readback_hyperflow.error.json").exists()
    if all((ROOT / f"{c['name']}.mp4").exists() for c in todo if not c["swap"] and not c["warm"]) and not want_readback and not want_hyper:
        (ROOT / "done").write_text("all clips exist\n")
        return
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae") if FIRST == "file" else weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    cache.load_model = _load_model  # stays for the whole run: residency may load a module at its first use
    t0 = time.perf_counter()
    if FIRST == "hyperflow":
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=ADAPTER, lora_strength=1.0)
    elif FIRST == "file":
        os.environ.update(H3_TRANSFORMER_FILE=FILE, H3_TRANSFORMER_LAYOUT=FILE_LAYOUT)
        pipeline = pm.MiniMaxH3Pipeline.create_pipeline(**common)
    else:
        # fit512: a rung every 512 rows (64-row tiles x 8 devices), so the request pads to its own shortest length
        extra = (
            set(range(19456, max(pm.MINIMAX_H3_BUCKET_LADDER_4X8) + 1, 512))
            if LADDER == "fit512"
            else {int(x) for x in LADDER.split(",") if x}
        )
        ladder = {"bucket_ladder": tuple(sorted(set(pm.MINIMAX_H3_BUCKET_LADDER_4X8) | extra))} if extra else {}
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH, **ladder)
    live = FIRST
    home = _snapshot(pipeline)  # the model built first: a way back to it is held against these rows
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": list(loads),
        "tree": os.environ.get("T1205_SHA"),
        "first": FIRST,
        "home": home,
        "file": FILE,
        "flash_path": FLASH,
        "adapter": ADAPTER,
        "flash": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")},
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "warm_up": "warmup=False; warm-up clips rendered by the driver instead",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
        "t1486": {
            "profiler": bool(PROF),
            "pass": PROF_PASS,
            "stop": PROF_STOP,
            "close_s": PROF_CLOSE,
            "extra_rungs": LADDER or None,
            "table_floor": FLOOR,
            "fifo_mb": os.environ.get("TT_METAL_STREAMING_PROFILER_FIFO_MB"),
            "ops_csv": os.environ.get("TT_METAL_STREAMING_PROFILER_OPS_CSV"),
            "jit": os.environ.get("TT_METAL_CACHE"),
        },
    }
    _append("setup.jsonl", setup)
    logger.info(f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

    if want_readback and READBACK == "first":
        _readback(pipeline, mesh_device)
        want_readback = False

    image = Image.open(FRAME).convert("RGB")
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        if "seed" in req and "noise_sha256" not in req:  # the request's own draw is the first one
            try:
                req["noise_sha256"] = _save_noise(req["seed"], out, kw, req["kind"])
            except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        return out

    last = None
    if any(c.get("mode") == "e" for c in todo):
        last = Image.open(END).convert("RGB")
        assert last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
    decode0 = pipeline._decode_video
    held = {}

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["args"] = (vae_, int(num_latent_frames), int(latent_height), int(latent_width), int(num_condition_video_rows))
        req["decode_geometry"] = list(held["args"][1:])
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        if PROF:
            raise PROF.Stop  # a profiled clip ends here at the latest: the decode's ops would only lengthen the CSV write
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    pipeline._decode_video = decode
    pm.draw_request_latents = draw
    rendered = 0
    seen, grids = set(), set()
    pending = None if FIRST == "file" else ("load", FIRST)  # a check waits for the first render after the load or a swap
    try:
        for i, c in enumerate(todo):
            name = c["name"]
            if c["swap"]:
                # a swap is redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                # measured in job 748: to the 8-step HyperFlow 50 s and its first clip 26 s, to Flash 12-30 s and 20 s
                swap_need = {"hyperflow": 90, "flash": 60}.get(c["swap"], 150)
                if _left() < swap_need:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, a swap and its clip need about {swap_need} s")
                if want_hyper and live == "hyperflow":  # its transformer goes with this swap
                    _readback_hyperflow(pipeline, mesh_device)
                    want_hyper = False
                _swap(pipeline, c["swap"])
                live = c["swap"]
                seen.clear()  # the traces went with the old transformer
                grids.clear()
                pending = (i, live)
                if live == "file":  # built and loaded only: its check waits for no clip, and it renders none
                    _check(pipeline, live, home, i, live, "the load (no render)")
                    pending = None
                continue
            frames, kind = c["frames"], (c["hyper"], c["scene"], c["mode"], c["frames"], c["forwards"])
            assert live in ("flash", "hyperflow"), f"{name}: the live model is the single-file model, and this driver renders nothing with it"
            assert c["hyper"] == (live == "hyperflow"), f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    if not x["warm"] and (x["hyper"], x["scene"], x["mode"], x["frames"], x["forwards"]) == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            key = f"clip_s_{'h' if c['hyper'] else ''}n{frames}_f{c['forwards']}_{c['mode']}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = 40.0 if rendered == 0 else COLD_S[frames] if kind not in seen else _times().get(key, WARM_S[frames]) + 15
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, (c["hyper"], c["forwards"]) not in grids
            if PROF:
                if _left() < PROF_NEED:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, the profiled clip and the close need {PROF_NEED:.0f} s")
                t_clip = time.perf_counter()
                try:
                    _render(pipeline, c, req, image, rendered == 0, last)
                    how = "its end (no stop section seen)"
                except BaseException as e:  # noqa: BLE001 - the records are kept whatever ended the clip
                    how = type(e).__name__
                    kept = PROF.dump(ROOT / f"prof.{JOB or 'x'}.json", clip=name, n=rendered + 1, job=JOB, how=how, **{"pass": PROF_PASS})
                    took = round(time.perf_counter() - t_clip, 1)
                    logger.info(f"T1486 prof: {name} ended with {how} after {took} s, {kept} records, op id {PROF.ops()}, {_left():.0f} s left")
                    if not isinstance(e, PROF.Stop):
                        raise
                    _append("setup.jsonl", {"kind": "prof", "pass": PROF_PASS, "clip": name, "to_stop_s": took, "records": kept, "opid": PROF.ops(), "left_s": round(_left(), 1), "host": _host()})
                    if PROF_PASS == "warm":
                        (ROOT / "warm.txt").write_text(f"{JOB} {name} {took} s to the stop\n")
                rendered += 1
                seen.add(kind)
                grids.add((c["hyper"], c["forwards"]))
                continue
            clip_s = _render(pipeline, c, req, image, rendered == 0, last)
            rendered += 1
            if pending is not None:
                _check(pipeline, live, home, pending[0], pending[1], name)
                pending = None
            if not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
            seen.add(kind)
            grids.add((c["hyper"], c["forwards"]))
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        cache.load_model = _orig_load_model
    if PROF and PROF_PASS == "warm":
        raise OutOfTime("the profiled kernels are compiled (warm.txt): send the job again for the kept profile")
    if want_readback:
        if _left() < 60:
            raise OutOfTime(f"readback: {_left():.0f} s left, it needs about 60 s")
        _readback(pipeline, mesh_device)
    if want_hyper:
        if live == "hyperflow":
            if _left() < 60:
                raise OutOfTime(f"readback_hyperflow: {_left():.0f} s left, it needs about 60 s")
            _readback_hyperflow(pipeline, mesh_device)
        else:
            rec = {"kind": "readback", "error": f"the plan ended on {live}: no HyperFlow transformer left to read", "job": JOB}
            (ROOT / "readback_hyperflow.error.json").write_text(json.dumps(rec) + "\n")
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    global TELEM
    if TELEM_MOD:
        try:
            TELEM = TELEM_MOD.start(os.environ["T1500_TELEM_OUT"], mesh_device.get_device_ids())
            logger.info(f"T1500 telemetry: {'on, ' + str(len(TELEM.chips)) + ' chips' if TELEM.chips else 'off: ' + str(TELEM.off)}")
        except Exception as e:  # noqa: BLE001
            TELEM = None
            logger.warning(f"T1500 telemetry off, the start failed: {e!r}")
    try:
        _run(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
    finally:
        if TELEM:  # the last read ends before the fixture closes the device
            try:
                logger.info(f"T1500 telemetry stopped: {TELEM.stop()}")
            except BaseException as e:  # noqa: BLE001
                logger.warning(f"T1500 telemetry stop failed: {e!r}")


if os.environ.get("T1205_COLLECT") == "1" and READBACK == "hyperflow":
    # CPU collect of the swaps' arm: the read-back's levels must build from the adapter's own header
    import types

    _s = pt.resolve_adapter_settings(lora_path=ADAPTER, lora_strength=1.0, video_shift=None, audio_shift=None, default_video_shift=pm.VIDEO_SHIFT, default_audio_shift=pm.AUDIO_SHIFT)
    with safe_open(str(_s.lora_path), framework="pt", device="cpu") as _h:
        _c = pt.MiniMaxH3HyperFlow.from_adapter_metadata(_h.metadata(), video_shift=_s.video_shift, audio_shift=_s.audio_shift)
    _ref, _meta = _own_levels(types.SimpleNamespace(hyperflow=_c, video_shift=_s.video_shift, audio_shift=_s.audio_shift))
    assert all(tuple(_ref[f"{k}/t"].shape) == tuple(_ref[f"{k}/r"].shape) == (_c.num_forwards,) for k in KINDS), {k: tuple(v.shape) for k, v in _ref.items()}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "levels_hyperflow.json").write_text(json.dumps({"meta": _meta, "levels": {k: [round(float(x), 6) for x in v] for k, v in _ref.items()}}) + "\n")
    if TURBO:
        _turbo_record()
