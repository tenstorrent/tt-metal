# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1633.py: the Flash clip driver of job1633.sh. A plan is a comma list of tokens: clips, their warm-ups and
swaps; the tokens `ov32` and `ov64` set the decode's tile overlap (H3_VAE_TILE_OVERLAP) for the clips that follow.
The rest of this text is the drivers it was copied from, kept because the environment names and plan tokens are theirs.

drive_flash1526.py: task 1526 (Flash's own rung 109568 for the 15 s request from text), run1526.sh's driver.
A copy of tt-project/t1488/drive_flash1488.py with three changes: the scene `sc1` (text alone, as `mo`) in place of
`cam`, seed 45, and each clip's json records the rungs `_select_bucket` returned during its call (`bucket`, the last
one, the request's padded length; `buckets_seen`, all of them) and the audio samples' sha256. The environment names stay T1205_* and T1488_*;
run1526.sh sets T1488_LADDER=110592 for a flashld* label. What follows is task 1488's text.

drive_flash1488.py: task 1488 (the Flash pipeline's own 77824 rung and block-table floor), run1488.sh's driver.
A copy of tt-project/t1474/drive_flash1474.py with one change: the LightX2V 4-step adapter (T1205_LIGHTX2V) beside the
8-step HyperFlow one. A plan token that starts `l` (after `w`) is a clip of the Turbo pipeline built with that adapter
(4 forwards, num_inference_steps=5), as `h` is the HyperFlow clip; T1205_FIRST=lightx2v builds it, as
T1205_FIRST=hyperflow builds the HyperFlow pipeline. Nothing here adds a rung or sets the floor: the tree does both by
default and MINIMAX_H3_AGMM_TABLE_FLOOR=0 (the job's environment) turns both off. T1488_VSA and T1488_LADDER are
task 1474's options, kept but never set by run1488.sh. What follows is task 1474's text.

The timing arms D, P, X and V of HyperFlow Flash from the port's head (task 1474's run script).
A copy of tt-project/t1444/drive_flash1444.py with three changes: the moving-camera scene `cam` (text alone, as
`mo`), room for a first clip of a kind that captures two traces (Sol-Attn), and T1488_VSA=<sparsity>, which builds
the pipeline with vsa_config=MiniMaxH3VSAConfig(sparsity=...) (arm V, the author's mechanism). What follows is
task 1444's text.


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
T1205_FIRST=hyperflow builds the 8-step HyperFlow pipeline first (a swap job that goes to Flash).
The load wrapper only times each load and refuses to convert a transformer or text encoder that has no leaf (this
job writes nothing large). Kept per row clip: frames/<clip>.yuv (lossless yuv420p), frames/<clip>.audio.npy,
<clip>.rows.npy, <clip>.mp4 by the tree's exporter and <clip>.json (written last); a warm-up clip keeps its mp4 and
json only. Never on a code branch.
"""
# READY1205

import hashlib
import json
import os
import re
import signal
import time
from pathlib import Path

import numpy as np
import pytest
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
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
ADAPTER = os.environ.get("T1205_ADAPTER", "")
LIGHT = os.environ.get("T1205_LIGHTX2V", "")  # the LightX2V 4-step adapter (FIRST=lightx2v, `l` clips)
LETTER = {"h": "hyperflow", "l": "lightx2v", None: "flash"}
SHORT = {"hyperflow": "h", "lightx2v": "l", "flash": ""}
FIRST = os.environ.get("T1205_FIRST", "flash")
VSA = os.environ.get("T1488_VSA", "")  # arm V: the sparsity of the author's VSA config; unset: no vsa_config
LADDER = os.environ.get("T1488_LADDER", "")  # arms LD, LP: padded lengths added as rungs to the tree's 4x8 ladder
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token
REQUEST = dict(num_frames=FRAMES, height=768, width=1344)
CANVAS = (REQUEST["width"], REQUEST["height"])  # (width, height) of a plan token that names no canvas
RUNG_E243 = 77824  # the rung of a 243-frame first + last clip at 1344x768: a canvas of as many tokens reads the same
SEEDS = (44,)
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


TOKEN = re.compile(
    r"(w)?(h|l)?(ex4|mo|sc1)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)"
    r"(?:-c(\d+)x(\d+))?(-b)?(?:-r\d)?"  # t1661: -r<n>, the clip again under its own name; t1633: an optional canvas, -c<width>x<height>; without it 1344x768 and every name as before
)
COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 362: 170.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


TRACE = os.environ.get("T1661_TRACE") == "1"  # t1661: ask for the denoise trace (a quad preset by default)
WARM_RUNGS = tuple(int(x) for x in os.environ.get("T1661_WARM_RUNGS", "").split(",") if x)
# t1661: both pins arms in one process (one model load a job). T1661_BAL_RUNGS names the rungs whose rows the
# transformer is built to pin, as a landing would list them in FLASH_BALANCED_RUNGS; a clip named -b runs those pins
# at its rung, any other clip keeps the tree's own gate (the table on the canvases it turns down).
BAL_RUNGS = tuple(int(x) for x in os.environ.get("T1661_BAL_RUNGS", "").split(",") if x)


def _keys(pipeline):
    """t1661: per rung what warmed (`warm`, `warm_table`), and each denoise trace key with whether it is captured."""
    try:
        warm = {r: [bool(b.warm), bool(b.warm_table)] for r, b in pipeline._buckets.items() if b.warm or b.warm_table}
        tr = pipeline._transformer
        tracers = type(tr).block_stack._tracers_keyed.get(tr, {}) if tr is not None else {}
        keys = sorted([str(k), bool(t.trace_captured)] for k, t in tracers.items())
        return json.dumps({"trace_denoise": bool(pipeline.trace_denoise), "warm": warm, "keys": keys})
    except Exception as e:  # noqa: BLE001 - the clips matter more than this line
        return f"not read: {type(e).__name__}: {e}"


def _plan():
    """One dict per plan token: a clip (scene, frame count, forwards, `e`, seed, joined by dashes; a leading `w` marks
    its warm-up, a leading `h` the HyperFlow clip; a trailing -c<width>x<height> its canvas, e.g.
    wex4s-n243-f6-e-s44-c1536x672) or a swap (swaph, swapf, ov32, ov64)."""
    todo, arm = [], ""
    for tok in PLAN:
        if tok in ("ov32", "ov64"):  # t1633: the decode's tile overlap from here on; the clips after it carry the arm
            arm = {"ov32": "o", "ov64": "b"}[tok]
            todo.append(dict(swap=tok, name=f"{MODEL}{arm}-{tok}"))
            continue
        if tok in ("swaph", "swapf"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash"}[tok], name=f"{MODEL}-{tok}"))
            continue
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(
            swap=None,
            warm=bool(m.group(1)),
            hyper=m.group(2) == "h",
            model=LETTER[m.group(2)],
            scene=m.group(3),
            frames=int(m.group(4)),
            forwards=int(m.group(5)),
            mode=m.group(6),
            seed=int(m.group(7)),
            name=f"{MODEL}{arm}-{tok}",
            canvas=(int(m.group(8)), int(m.group(9))) if m.group(8) else None,  # (width, height); None: 1344x768
            bal=bool(m.group(10)),  # t1661: -b, this clip runs the balanced pins at its rung whatever its canvas
            cv=f"-c{m.group(8)}x{m.group(9)}" if m.group(8) else "",  # in the names of the clip's noise and time
        )
        if c["canvas"]:  # the tree snaps a canvas it does not keep to another one without a word
            cw, ch = c["canvas"]
            kept = pm.resolve_canvas_size(cw, ch)  # (height, width)
            assert kept == (ch, cw), f"{tok}: the tree makes {kept[1]}x{kept[0]} of this canvas"
        ok = {
            "hyperflow": c["forwards"] == 8,
            "lightx2v": c["forwards"] == 4,
            "flash": c["forwards"] in FLASH_SIGMA_GRIDS,
        }[c["model"]]
        assert ok, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] in ("mo", "sc1")) == (
            c["mode"] == "t"
        ), f"{tok}: the tracking shots (mo, sc1) are text alone, the hedgehog has pictures"
        todo.append(c)
    return todo


class OutOfTime(Exception):
    pass


# Stop path (t1649: taken from drive_flash1598.py of commit 8382d9212763, proven on a galaxy by task 1639,
# `STOPPATH: ok ecd815daadbf`; it came after job 526 on f202: a SIGTERM that never reached this handler, then a
# SIGKILL with the device open). A stop must end in the device close of the fixture's teardown, never in a kill:
# - the handlers are set at import and only record until the test body arms them, so a stop that lands while the
#   fixture opens the device is kept and the open is not torn;
# - the first stop also collapses the deadline, so every deadline checkpoint stops as well;
# - outside the test body a signal raises nothing, so the close itself is never interrupted;
# - the job body's stop file is read by a thread and handed to the main thread without a kernel signal (the route
#   that does not depend on what the launcher or a library did to the signal table);
# - SIGUSR1 dumps every thread's stack to the log (the job body asks for it when a stop is not taken).
import _thread  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

_STOP = {"why": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1205_STOP_FILE") or (ROOT / "stop-request"))
RETRY_S = 0.5  # a stop that did not reach the test body is raised again after this long (job 464: 3 s lost 9 s)


def _term(signum, frame):
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
        DEADLINE = 0.0
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:  # where each raise went in: the log names the ones that were lost
            _STOP["at"].append(f"{os.path.basename(frame.f_code.co_filename)}:{frame.f_lineno} {frame.f_code.co_name}")
        raise KeyboardInterrupt(_STOP["why"])


def _watch_stop_file():
    while True:
        if STOP_FILE.exists() and (_STOP["why"] is None or _STOP["armed"]):
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()
            time.sleep(RETRY_S)
        time.sleep(0.1)


for _s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
    signal.signal(_s, _term)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1})
faulthandler.register(signal.SIGUSR1, file=sys.__stderr__, all_threads=True)
threading.Thread(target=_watch_stop_file, name="t1205-stop-file", daemon=True).start()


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


PINS_CLIP = {}  # t1661: the same record for the clip that runs now, with its own class_pin
PINS = {}  # t1633: the all-gather matmul and fused ff2 programs each layer shape ran, by layer, K, N and rows a device


def _show(v):
    """A ttnn program or compute config as its fields (their repr is not always readable)."""
    names = (
        "M_block_size", "K_block_size", "N_block_size", "subblock_h", "subblock_w", "compute_with_storage_grid_size",
        "math_fidelity", "fp32_dest_acc_en", "packer_l1_acc", "math_approx_mode",
    )  # fmt: skip
    got = {n: str(getattr(v, n)) for n in names if hasattr(v, n)}
    return got or repr(v)[:300]


def _watch_pins():
    """t1633: records what to_qkv, to_out and ff1 (all-gather matmul) and the fused ff2 ran, once per shape: the
    arm's pins, read where the layers resolve them. Nothing is changed."""
    from models.tt_dit.layers import linear as lin
    from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as att
    from models.tt_dit.models.transformers.minimax_h3 import transformer_block_minimax_h3 as blk

    def wrap(mod, where):
        inner = mod.agmm_kwargs

        def agmm_kwargs(pins, k, n, rows, *a, **kw):
            out = inner(pins, k, n, rows, *a, **kw)
            key = f"agmm {where} K{k} N{n} rows{rows}"
            if key not in PINS_CLIP:
                PINS_CLIP[key] = {"class_pin": pins is not None, **{x: _show(y) for x, y in out.items()}}
            if key not in PINS:
                PINS[key] = {"class_pin": pins is not None, **{x: _show(y) for x, y in out.items()}}
                logger.info(f"T1633 pins {key}: {json.dumps(PINS[key])}")
            return out

        mod.agmm_kwargs = agmm_kwargs

    wrap(att, "attn")
    wrap(blk, "ff1")
    inner = lin.get_fused_mmrs_config

    def get_fused_mmrs_config(M, K, N, *a, **kw):
        out = inner(M, K, N, *a, **kw)
        key = f"mmrs ff2 M{M} K{K} N{N}"
        if key not in PINS:
            PINS[key] = {
                x: _show(y) if not isinstance(y, (int, float, bool, type(None))) else y for x, y in out.items()
            }
            logger.info(f"T1633 pins {key}: {json.dumps(PINS[key])}")
        return out

    lin.get_fused_mmrs_config = get_fused_mmrs_config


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

# --- task 1588 (task 1467's resumable leaf writer; the only change against tt-project/t1526/drive_flash1526.py, with the `not BUILD` below) -------------
# T1588_BUILD=1, for a box whose weight cache is empty: a leaf that is missing is converted and written here instead of
# refused. The writer is task 1452's (drive1452.py): each tensor goes to <leaf>.t1588-staging by a rename, a tensor
# already there is kept, and the write stops before the job's deadline, so the job ends by itself; the next job
# converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
BUILD = os.environ.get("T1588_BUILD") == "1"
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1588 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {
            "kind": "leaf built",
            "leaf": str(cache_dir),
            "writer": "tree",
            "seconds": round(time.time() - t0, 1),
            "job": JOB,
        }
        _append("setup.jsonl", rec)
        logger.info(f"T1588 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1588-staging"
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
            rec = {
                "kind": "build stopped",
                "leaf": str(cache_dir),
                "tensors": len(params),
                "had": had,
                "wrote": wrote,
                "gb": round(size / 1e9, 2),
                "seconds": round(time.time() - t0, 1),
                "job": JOB,
            }
            _append("setup.jsonl", rec)
            logger.info(f"T1588 {rec}")
            raise KeyboardInterrupt(
                f"T1588 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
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
    except OSError:  # an incomplete leaf sits there (load_model found it unusable): swap, as the tree does
        with c._leaf_lock(cache_dir):
            c._swap_into_place(staging, cache_dir)
        shutil.rmtree(staging, ignore_errors=True)
    rec = {
        "kind": "leaf built",
        "leaf": str(cache_dir),
        "tensors": len(params),
        "had": had,
        "wrote": wrote,
        "gb": round(size / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
        "job": JOB,
    }
    _append("setup.jsonl", rec)
    logger.info(f"T1588 {rec}")


if BUILD:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable
# --- end of task 1588's change ---------------------------------------------------------------------------------------


def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if (
        not BUILD
        and sub.startswith(("transformer", "text_encoder"))
        and kw.get("get_torch_state_dict") is not None
        and not tt_model.is_loaded()
    ):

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
        lora_path=ADAPTER,
        lora_strength=1.0,
        video_shift=None,
        audio_shift=None,
        default_video_shift=pm.VIDEO_SHIFT,
        default_audio_shift=pm.AUDIO_SHIFT,
    )
    with safe_open(str(settings.lora_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    pipeline.__class__ = pt.MiniMaxH3TurboPipeline
    pipeline.lora_path, pipeline.lora_strength = settings.lora_path, 1.0
    pipeline._lora_digest = pt._file_digest(settings.lora_path)
    pipeline.merged_targets = pipeline.merged_dense = pipeline.merged_sets = None
    pipeline._time_embedder_states = None
    pipeline.video_shift, pipeline.audio_shift = settings.video_shift, settings.audio_shift
    pipeline.hyperflow = pt.MiniMaxH3HyperFlow.from_adapter_metadata(
        metadata, video_shift=settings.video_shift, audio_shift=settings.audio_shift
    )


def _swap(pipeline, to):
    """One swap of the live pipeline's model: the new class and attributes, then the tree's weights-switch steps."""
    t0 = time.perf_counter()
    before = (type(pipeline).__name__, pipeline._dit_weight_mode())
    if to == "flash":
        MiniMaxH3FlashPipeline.adopt(pipeline, flash_path=FLASH)
    else:
        _as_hyperflow(pipeline)
    new = pipeline._build_transformer()
    pipeline.release_traces()
    for state in (*pipeline._buckets.values(), pipeline._request_state):
        state.warm = False
    pipeline._transformer.deallocate_weights()
    cache.load_model(new, **pipeline._transformer_spec())
    pipeline._transformer = new
    rec = {
        "kind": "swap",
        "to": to,
        "from": list(before),
        "now": [type(pipeline).__name__, pipeline._dit_weight_mode()],
        "seconds": round(time.perf_counter() - t0, 1),
    }
    rec.update(
        video_shift=pipeline.video_shift,
        audio_shift=pipeline.audio_shift,
        blocks=len(new.transformer_blocks) if hasattr(new, "transformer_blocks") else None,
    )
    _append("setup.jsonl", rec)
    logger.info(f"T1205 swap: {json.dumps(rec)} ({_left():.0f} s left)")


# ---- the clips ---------------------------------------------------------------------------------------------------


def _overlap(pipeline, tok):
    """t1633: H3_VAE_TILE_OVERLAP for the clips that follow (ov32: 32; ov64: unset, the VAE's own 64). The pipeline
    reads the key per job. With the key set it leaves the denoise traces alone, so they are released here: a replay
    of a trace captured before another overlap's decode programs could overwrite them. The block's warm-up clip
    captures them again."""
    if tok == "ov32":
        os.environ["H3_VAE_TILE_OVERLAP"] = "32"
    else:
        os.environ.pop("H3_VAE_TILE_OVERLAP", None)
    t0 = time.perf_counter()
    if getattr(pipeline, "trace_denoise", False):
        pipeline._release_denoise_traces()
    rec = {
        "kind": "overlap",
        "token": tok,
        "env": os.environ.get("H3_VAE_TILE_OVERLAP"),
        "release_s": round(time.perf_counter() - t0, 2),
    }
    _append("setup.jsonl", rec)
    logger.info(f"T1633 overlap {json.dumps(rec)}")


def _save_noise(seed, out, kw, kind):
    """The request's start noise: what `draw_request_latents` returned for torch.Generator().manual_seed(seed); the
    rows themselves once per seed."""
    folder = ROOT / "noise"
    folder.mkdir(exist_ok=True)
    meta = {
        "model": MODEL,
        "seed": seed,
        "generator": "torch.Generator().manual_seed(seed)",
        "request": dict(REQUEST),
        "tree": os.environ.get("T1205_SHA"),
    }
    meta["draw_kwargs"] = {k: _plain(v) for k, v in kw.items() if isinstance(v, (int, float, str, tuple, list))}
    sums = {}
    for part, rows in (("video", out[1]), ("audio", out[2])):
        a = np.ascontiguousarray(rows.float().numpy())
        sums[part] = hashlib.sha256(a.tobytes()).hexdigest()
        meta[part] = {
            "file": f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}-{part}.npy",
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "sha256_of_bytes": sums[part],
        }
        path = folder / meta[part]["file"]
        if not path.exists():
            np.save(str(path) + ".tmp.npy", a)
            os.replace(str(path) + ".tmp.npy", path)
    (folder / f"{MODEL}-{kind}-n{REQUEST['num_frames']}-s{seed}.json").write_text(json.dumps(meta, indent=1) + "\n")
    return sums


def _cover(picture, canvas):
    """A picture for a plan token's canvas (width, height): scaled to cover it and centre-cropped (LANCZOS), in memory,
    with the sizes the tree's own cover crop takes. No canvas, or a picture of the canvas's size: the picture itself."""
    if picture is None or canvas is None or picture.size == tuple(canvas):
        return picture
    w, h = canvas
    k = max(w / picture.width, h / picture.height)
    big = picture.resize((max(w, round(picture.width * k)), max(h, round(picture.height * k))), Image.LANCZOS)
    left, top = (big.width - w) // 2, (big.height - h) // 2
    return big.crop((left, top, left + w, top + h))


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}{c['cv']}"  # a canvas has its own noise files: the same numbers in another shape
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

    pics = {} if mode == "t" else {"image": image} if mode == "a" else {"image": image, "last_image": last}
    steps_kw = {} if c["hyper"] else {"num_inference_steps": forwards + 1}  # the adapter runs its own grid
    out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
    call_s = time.perf_counter() - t
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    canvas = None
    if c["canvas"]:  # t1633: the clip is on the token's canvas and, with 1344x768's token count, in its rung
        cw, ch = c["canvas"]
        rung = (req.get("buckets") or [None])[-1]
        assert video.shape[1:] == (ch * 3 // 2, cw), f"{name}: frames {video.shape}, not {cw}x{ch} yuv420p"
        if (cw // 32) * (ch // 32) == (CANVAS[0] // 32) * (CANVAS[1] // 32) and mode == "e" and not LADDER:
            want = 82688 if ch > cw else RUNG_E243  # t1661: 768x1344 takes no floor rung
            assert c["frames"] != 243 or rung == want, f"{name}: rung {rung}, not {want}"
        fitted = {} if mode == "t" else {"start": image} if mode == "a" else {"start": image, "last": last}
        canvas = {
            "width": cw,
            "height": ch,
            "pictures": "scaled to cover the canvas and centre-cropped (LANCZOS) by the driver, in memory",
            "sha256_of_rgb": {part: hashlib.sha256(pic.tobytes()).hexdigest() for part, pic in fitted.items()},
        }
        if not c["warm"]:  # the pictures as the model got them, beside the clip: the measures read against these
            for part, pic in fitted.items():
                pic.save(ROOT / f"{name}.{part}.tmp.png")
                os.replace(ROOT / f"{name}.{part}.tmp.png", ROOT / f"{name}.{part}.png")
            canvas["files"] = {part: f"{name}.{part}.png" for part in fitted}
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": scene,
        "mode": {"t": "text alone", "a": "start frame only (image=)", "e": "start + last frame (image=, last_image=)"}[
            mode
        ],
        "end_picture": END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": forwards + 1,
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]) if c["model"] == "flash" else None,
        "model": c["model"],
        "adapter": {"hyperflow": ADAPTER, "lightx2v": LIGHT, "flash": None}[c["model"]],
        "rendered_by": type(pipeline).__name__,
        "sol_schedule": repr(getattr(pipeline, "_sol_schedule", None)),
        "vsa_sparsity": VSA or None,
        "extra_rungs": LADDER or None,
        "bucket": (req.get("buckets") or [None])[-1],
        "buckets_seen": list(req.get("buckets") or []),
        "dynamic_length": getattr(pipeline, "dynamic_length", None),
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
        "overlap_env": os.environ.get("H3_VAE_TILE_OVERLAP"),
        "decode_tile_overlap": getattr(pipeline._vae, "decode_tile_overlap", None),
        "decode_profile": {
            k: round(float(v), 4)
            for k, v in (getattr(pipeline._vae, "last_decode_profile", None) or {}).items()
            if isinstance(v, (int, float))
        },
        "qkv_env": os.environ.get("MINIMAX_H3_QKV_MM_FIDELITY"),
        "agmm_mode_env": os.environ.get("MINIMAX_H3_AGMM_MODE"),
        "pins": dict(PINS),
        "pins_clip": dict(PINS_CLIP),
        "bal": c.get("bal", False),
        "bal_rungs": list(BAL_RUNGS),
        "ff_up_env": os.environ.get("MINIMAX_H3_FF_UP_MM_FIDELITY"),
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "frames_shape": list(video.shape),
        "frames_dtype": str(video.dtype),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "host": _host(),
    }
    if canvas:  # a key of canvas tokens only: the record of a token without one is as before
        rec["canvas"] = canvas
    (ROOT / "frames").mkdir(exist_ok=True)
    if not c["warm"]:  # a warm-up clip is no row: its lossless frames are not kept
        video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
        os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
    os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    rec["audio_sha256"] = hashlib.sha256(w.tobytes()).hexdigest()  # of the samples frames/<clip>.audio.npy holds
    if req.get("rows") is not None and not c["warm"]:
        rows = req.pop("rows")
        np.save(ROOT / f"{name}.rows.tmp.npy", rows)
        os.replace(ROOT / f"{name}.rows.tmp.npy", ROOT / f"{name}.rows.npy")
        rec["latent_sha256"], rec["latent_shape"] = hashlib.sha256(rows.tobytes()).hexdigest()[:16], list(rows.shape)
    t1 = time.perf_counter()
    export_video_audio_yuv(
        video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate)
    )
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")  # the mp4 marks the clip as kept
    (ROOT / f"{name}.json").write_text(
        json.dumps({"job": JOB, "tree": os.environ.get("T1205_SHA"), **rec}, indent=1) + "\n"
    )
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t


def _run_plan(mesh_device):
    todo = _plan()
    if all((ROOT / f"{c['name']}.mp4").exists() for c in todo if not c["swap"] and not c["warm"]):
        (ROOT / "done").write_text("all clips exist\n")
        return
    try:
        _watch_pins()
    except Exception as e:  # noqa: BLE001 - the clips matter more than the pins record
        logger.warning(f"T1633 pins: not watched: {type(e).__name__}: {e}")
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    if TRACE:  # t1661
        common["trace_denoise"] = True
    cache.load_model = _load_model  # stays for the whole run: residency may load a module at its first use
    t0 = time.perf_counter()
    assert FIRST in ("flash", "hyperflow", "lightx2v"), f"T1205_FIRST={FIRST}"
    if FIRST in ("hyperflow", "lightx2v"):
        lora = ADAPTER if FIRST == "hyperflow" else LIGHT
        assert lora and Path(lora).is_file(), f"no adapter file for {FIRST}: '{lora}'"
        pipeline = pt.MiniMaxH3TurboPipeline.create_pipeline(**common, lora_path=lora, lora_strength=1.0)
    else:
        vsa = {"vsa_config": pm.MiniMaxH3VSAConfig(sparsity=float(VSA))} if VSA else {}
        # fit512: a rung every 512 rows (64-row tiles x 8 devices), so a VSA request pads to its own shortest length
        extra = (
            set(range(19456, max(pm.MINIMAX_H3_BUCKET_LADDER_4X8) + 1, 512))
            if LADDER == "fit512"
            else {int(x) for x in LADDER.split(",") if x}
        )
        ladder = {"bucket_ladder": tuple(sorted(set(pm.MINIMAX_H3_BUCKET_LADDER_4X8) | extra))} if extra else {}
        if BAL_RUNGS:
            from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as pf

            pf.FLASH_BALANCED_RUNGS = {("t2va", 4, 8): BAL_RUNGS}
            logger.info(f"T1661 arms in one process: the transformer pins the rows of rungs {BAL_RUNGS}")
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH, **vsa, **ladder)
    warm_s = None
    if TRACE:
        assert pipeline.trace_denoise, "T1661: trace_denoise asked for, and off on this mesh (not coresident)"
    if WARM_RUNGS:  # t1661: the tree's own warm-up, on the rungs this plan's clips run in
        full = pipeline.bucket_ladder
        assert set(WARM_RUNGS) <= set(full), f"T1661: {WARM_RUNGS} not all in the ladder {full}"
        pipeline.bucket_ladder = type(full)(r for r in full if r in WARM_RUNGS)
        # the audio decode warm (12 lengths, about 60 s each: it ate job fl1661w) is left out: with the job's
        # MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1 warmup runs it only for the audio trace; clips decode audio untraced
        pipeline.trace_audio = False
        # the prompt encoder warm (355 lengths, 1-2 s each: it ate job fl1661w2) is left out too: a clip compiles
        # its own prompt length in its encode stage, so the first clip is judged by its step times, not call_s
        pipeline._warm_prompt_encoder = lambda: None
        w0 = time.perf_counter()
        try:
            pipeline._warmup_on_init()
        finally:
            pipeline.bucket_ladder = full
            del pipeline._warm_prompt_encoder
        warm_s = round(time.perf_counter() - w0, 3)
        logger.info(f"T1661 warm-up {warm_s} s on rungs {WARM_RUNGS}; {_keys(pipeline)}")
    live = FIRST
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": list(loads),
        "tree": os.environ.get("T1205_SHA"),
        "first": FIRST,
        "flash_path": FLASH,
        "adapter": {"hyperflow": ADAPTER, "lightx2v": LIGHT}.get(FIRST),
        "lora_path": str(getattr(pipeline, "lora_path", "")) or None,
        "hyperflow_grid": getattr(pipeline, "hyperflow", None) is not None,
        "flash": {
            k: _plain(getattr(pipeline, k, "(no such attribute)"))
            for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")
        },
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "warm_up": f"t1661: _warmup_on_init on rungs {WARM_RUNGS}: {warm_s} s" if WARM_RUNGS else "warmup=False; clips by the driver",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(
        f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}"
    )

    image = Image.open(FRAME).convert("RGB")
    plain = any(not c["swap"] and not c["canvas"] for c in todo)  # a canvas token fits the pictures itself (_cover)
    assert not plain or image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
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
        assert not plain or last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
    decode0 = pipeline._decode_video
    held = {}

    def decode(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw):
        held["args"] = (
            vae_,
            int(num_latent_frames),
            int(latent_height),
            int(latent_width),
            int(num_condition_video_rows),
        )
        req["decode_geometry"] = list(held["args"][1:])
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        return decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )

    select0 = pipeline._select_bucket

    def select(*args, **kw):  # the rung each call pads to, kept in the clip's json
        rung = select0(*args, **kw)
        req.setdefault("buckets", []).append(rung if rung is None else int(rung))
        return rung

    pipeline._decode_video = decode
    pipeline._select_bucket = select
    pm.draw_request_latents = draw
    rendered = 0
    seen, grids = set(), set()
    try:
        for i, c in enumerate(todo):
            name = c["name"]
            if c["swap"]:
                # a swap is redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                if c["swap"] in ("ov32", "ov64"):
                    _overlap(pipeline, c["swap"])
                    seen.clear()  # the denoise traces were released
                    continue
                if _left() < 150:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, a swap and its clip need about 150 s")
                _swap(pipeline, c["swap"])
                live = c["swap"]
                seen.clear()  # the traces went with the old transformer
                grids.clear()
                continue
            # t1633: the canvas is part of the kind, so a new canvas has its own warm-up clip and first-of-kind mark
            frames, kind = c["frames"], (c["model"], c["scene"], c["mode"], c["frames"], c["forwards"], c["canvas"])
            assert c["model"] == live, f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    xk = (x["model"], x["scene"], x["mode"], x["frames"], x["forwards"], x["canvas"])
                    if not x["warm"] and xk == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            REQUEST["width"], REQUEST["height"] = c["canvas"] or CANVAS
            key = f"clip_s_{SHORT[c['model']]}n{frames}_f{c['forwards']}_{c['mode']}{c['cv'].replace('-', '_')}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = (
                40.0
                if rendered == 0
                else COLD_S[frames]
                if kind not in seen
                else _times().get(key, WARM_S[frames]) + 15
            )
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, (c["model"], c["forwards"]) not in grids
            PINS_CLIP.clear()
            if c.get("bal"):
                assert BAL_RUNGS, f"{name}: a -b clip needs T1661_BAL_RUNGS"
                pipeline._balanced_pins_at = lambda rung, canvas: True
            else:
                pipeline.__dict__.pop("_balanced_pins_at", None)
            clip_s = _render(pipeline, c, req, _cover(image, c["canvas"]), rendered == 0, _cover(last, c["canvas"]))
            rendered += 1
            logger.info(f"T1661 clip {name} {clip_s:.3f} s; {_keys(pipeline)}")
            if not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
            seen.add(kind)
            grids.add((c["model"], c["forwards"]))
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        pipeline._select_bucket = select0
        cache.load_model = _orig_load_model
    (ROOT / "done").write_text("all clips exist\n")


@pytest.fixture(autouse=True)
def _stop_gate():
    # set up before mesh_device (autouse fixtures come first in a scope): a stop that is already there ends the job
    # before the device open
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        ROOT.mkdir(parents=True, exist_ok=True)
        (ROOT / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1205 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1205 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    logger.info("T1205 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run_plan(mesh_device)
        except (OutOfTime, KeyboardInterrupt) as e:
            _STOP["armed"] = False
            (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
    except KeyboardInterrupt as e:  # a second raise that came in before the first one's disarm
        _STOP["armed"] = False
        (ROOT / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1205 stopped: KeyboardInterrupt (second raise): {e}")
    if _STOP["at"]:
        logger.info(f"T1205 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1205 body ends: the fixture closes the device")
