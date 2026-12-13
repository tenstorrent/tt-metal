# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
# t1713: drive_flash1597.py with T1713_ARM=<name>:<small forwards>:<scale> (e.g. l4:4:1/2): every clip of the plan is
# rendered stock (the low-res stage off) and then as the arm (MINIMAX_H3_LOWRES_STEPS/SCALE/UPSCALE=learned set for that
# call) in the same process, pair by pair; a pair counts only whole. Without T1713_ARM it behaves as drive_flash1597.py
# (its time keys aside).
"""drive_flash1526.py: task #1526 (Flash's own rung 109568 for the 15 s request from text), run1526.sh's driver.
A copy of tt-project/t1488/drive_flash1488.py with three changes: the scene `sc1` (text alone, as `mo`) in place of
`cam`, seed 45, and each clip's json records the rungs `_select_bucket` returned during its call (`bucket`, the last
one, the request's padded length; `buckets_seen`, all of them) and the audio samples' sha256. The environment names stay T1205_* and T1488_*;
run1526.sh sets T1488_LADDER=110592 for a flashld* label. What follows is task 1488's text.

drive_flash1488.py: task #1488 (the Flash pipeline's own 77824 rung and block-table floor), run1488.sh's driver.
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
# t1713 padded-length arms (order of message id 5048). T1713_DENSE=<step>: after creation the ladder gets a rung every
# <step> rows, by the rule of the serving worker's h3_dense_ladder (ltx_server/worker.py: H3_BUCKET_STEP 2048, up to
# 131072, only on a bucketed, untraced, not dynamic pipeline); no table of the tree is changed. T1713_PAD=
# <letter>:<rung>[:L][,...]: a clip whose token carries the letter (pex4s-..., its warm-up wpex4s-...) pads to that
# rung (the rungs under it hidden for that call, so a rung above the as-served one is taken too; rung 0 = as served);
# with :L the clip's prompt gets LONG_TAIL (a prompt of about the served length). Every other clip pads as served.
# t1738: with :B the clip runs the base arm (the parent commit's block table at 79872: the modules' table-floor rows
# without BASE_DROP's), the other clips the tree's own rows.
# with :P the clip runs on the portrait canvas 768x1344 (the pictures resized), for the guard check of the head.
PAD, PADLONG, PADFLOOR, PADBASE, PADPORT = {}, set(), set(), set(), set()
BASE_DROP = 79872
for _x in os.environ.get("T1713_PAD", "").split(","):
    if _x:
        _k, _v, *_p = _x.split(":")
        PAD[_k] = int(_v)
        if "L" in _p:
            PADLONG.add(_k)
        if "F" in _p:
            PADFLOOR.add(_k)
        if "B" in _p:
            PADBASE.add(_k)
        if "P" in _p:
            PADPORT.add(_k)
assert not set(PAD) & set("whlems") and all(len(k) == 1 for k in PAD), f"T1713_PAD letters {sorted(PAD)}"
DENSE = int(os.environ.get("T1713_DENSE", "0") or 0)
DENSE_TOP = 131072
LONG_TAIL = (
    " The camera stays fixed on a tripod for the whole shot, with no zoom, pan or tilt. The light is soft and even,"
    " as on an overcast afternoon, and it does not change. Colours stay natural and steady from the first frame to"
    " the last, with no flicker and no shift in exposure. Every surface keeps its fine texture: each spine, hair,"
    " leaf and grain of the ground stays sharp and stays where it is. Letters and signs in the scene stay crisp,"
    " readable and still. The background stays exactly as it is in the first frame: nothing in it is repainted,"
    " nothing drifts, slides or melts. Motion is slow, small and natural, with real weight, and only the main"
    " subject moves. Edges stay clean, with no halos, ghosting, smearing or warping. The depth of field is shallow"
    " and constant, with the subject in focus and the far background softly blurred. The sound is quiet and"
    " natural: a light breeze, faint rustling of leaves, small footsteps on the ground and distant birds, with no"
    " music and no speech. The shot ends calmly, in the same framing it started with."
)
PADSTATE = {}
# o690 R5: T1713_FLOOR=<rung>[+<rung>]: the block table's floor also at these rungs, in this process only (no tree change)
FLOOR = {int(x) for x in os.environ.get("T1713_FLOOR", "").split("+") if x}
STATE1713 = {}
FLOORARM = {"on": False, "mods": [], "tx": []}


def _floor_arm(pipeline, c):
    """Arm F of rule R7/R8: the table-floor rows of the transformer's modules get the clip's padded rung for
    the F clips only. Arm B of t1738: the rows lose BASE_DROP's for the B clips only (the parent commit's table).
    A switch releases the denoise traces, so it must fall on an untimed warm-up clip."""
    if not (PADFLOOR or PADBASE):
        return
    if not FLOORARM["mods"]:
        import gc

        for o in gc.get_objects():
            try:
                if type(o).__module__.startswith("models.tt_dit.models.transformers.minimax_h3") and "agmm_table_floor_rows" in vars(o):
                    FLOORARM["mods"].append((o, o.agmm_table_floor_rows))
                if type(o).__module__.startswith("models.tt_dit.models.transformers.minimax_h3") and "_floor_rows" in vars(o):
                    FLOORARM["tx"].append((o, dict(o._floor_rows)))  # the head's guard: the setter's rows per gate state
            except Exception:
                pass
        assert FLOORARM["mods"], "no module with agmm_table_floor_rows"
        print(f"T1713 floor modules: {len(FLOORARM['mods'])}, the tree's rows {sorted({tuple(sorted(orig or ())) for _, orig in FLOORARM['mods']})}", flush=True)
    want = "F" if c.get("pad") in PADFLOOR else "B" if c.get("pad") in PADBASE else False
    if want != FLOORARM["on"]:
        assert c["warm"], f"{c['name']}: a floor switch on a timed clip"
        drop = BASE_DROP // pipeline.sp_factor
        assert want != "B" or any(drop in frozenset(orig or ()) for _, orig in FLOORARM["mods"]), f"{c['name']}: no module's floor rows hold {drop}: not the head"
        for o, orig in FLOORARM["mods"]:
            own = frozenset(orig or ())
            if want == "F":
                o.agmm_table_floor_rows = own | {c["pad_rung"] // pipeline.sp_factor}
            elif want == "B":
                o.agmm_table_floor_rows = own - {drop}  # a module built with no floor rows (96 hold the attribute, not all the floor) stays as it is
            else:
                o.agmm_table_floor_rows = orig
        # the head's guard writes the modules' rows from the transformer's table on every request: the arm changes it too
        for t, orig in FLOORARM["tx"]:
            if want == "F":
                t._floor_rows = {k: frozenset(v) | {c["pad_rung"] // pipeline.sp_factor} for k, v in orig.items()}
            elif want == "B":
                t._floor_rows = {k: frozenset(v) - {drop} for k, v in orig.items()}
            else:
                t._floor_rows = dict(orig)
        if want == "B" and hasattr(type(pipeline), "_one_canvas_rows"):
            pipeline._one_canvas_rows = pipeline._balanced_pin_rows  # the parent's gate: the balanced pins' rows alone
        else:
            vars(pipeline).pop("_one_canvas_rows", None)
        pipeline._release_denoise_traces()
        FLOORARM["on"] = want
        print(f"T1713 floor arm {want or 'off'} at {c['name']}: {len(FLOORARM['mods'])} modules, rows {sorted({int(x) for m, _ in FLOORARM['mods'] for x in (m.agmm_table_floor_rows or ())})}", flush=True)
    STATE1713["floor_on"] = FLOORARM["on"]
    STATE1713["floor_modules"] = len(FLOORARM["mods"])
    STATE1713["floor_rows"] = sorted({int(x) for m, _ in FLOORARM["mods"] for x in (m.agmm_table_floor_rows or ())}) if FLOORARM["mods"] else None



def _progs():
    """Entries in the device's program cache: a clip that adds one has built a kernel."""
    try:
        return int(STATE1713["dev"].num_program_cache_entries())
    except Exception:
        return None
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
FRAMES = 243  # each clip sets REQUEST["num_frames"] from its plan token
REQUEST = dict(num_frames=FRAMES, height=768, width=1344)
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


TOKEN = re.compile(r"(w)?(h|l)?(ex4|mo|sc1)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)")
COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 362: 170.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


def _plan():
    """One dict per plan token: a clip (ex4s-n243-f6-e-s44, its warm-up wex4s-n243-f6-e-s44, the HyperFlow clip
    hex4s-n243-f8-e-s44) or a swap (swaph, swapf)."""
    todo = []
    for tok in PLAN:
        if tok in ("swaph", "swapf"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash"}[tok], name=f"{MODEL}-{tok}"))
            continue
        body = tok[1:] if tok.startswith("w") else tok
        pad = body[0] if body[:1] in PAD else None
        m = TOKEN.fullmatch(tok if pad is None else tok[: len(tok) - len(body)] + body[1:])
        assert m, f"unknown clip {tok}"
        c = dict(swap=None, warm=bool(m.group(1)), hyper=m.group(2) == "h", model=LETTER[m.group(2)], scene=m.group(3), frames=int(m.group(4)), forwards=int(m.group(5)), mode=m.group(6), seed=int(m.group(7)), name=f"{MODEL}-{tok}")
        ok = {"hyperflow": c["forwards"] == 8, "lightx2v": c["forwards"] == 4, "flash": c["forwards"] in FLASH_SIGMA_GRIDS}[c["model"]]
        assert ok, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] in ("mo", "sc1")) == (c["mode"] == "t"), f"{tok}: the tracking shots (mo, sc1) are text alone, the hedgehog has pictures"
        c["arm"], c["lowres"], c["pair"] = None, None, (c["name"],)
        c["pad"], c["pad_rung"] = pad, PAD.get(pad)
        assert not (pad and ARM), f"{tok}: a padded-length clip takes no low-res arm"
        todo.append(c)
        if ARM:  # t1713: the arm's clip right after its stock clip, same process, same seed
            c["pair"] = (c["name"], f"{c['name']}-{ARM[0]}")
            todo.append(dict(c, arm=ARM[0], lowres=ARM[1:], name=c["pair"][1]))
    return todo


def _arm():
    """T1713_ARM=<name>:<forwards at the small size>:<scale>, e.g. l4:4:1/2. Empty: stock alone."""
    a = os.environ.get("T1713_ARM", "")
    if not a:
        return None
    name, steps, scale = a.split(":")
    assert re.fullmatch(r"[a-z][a-z0-9]*", name) and int(steps) > 0 and re.fullmatch(r"[1-9]/[1-9]", scale), a
    return name, str(int(steps)), scale


ARM = _arm()


def _made(c):
    """A row clip counts as made only with its pair: stock and arm come from the same process."""
    return all((ROOT / f"{n}.mp4").exists() for n in c["pair"])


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

# --- task 1597 (task 1467's resumable leaf writer; the only change against tt-project/t1526/drive_flash1526.py, with the `not BUILD` below) -------------
# T1597_BUILD=1, for a box whose weight cache is empty: a leaf that is missing is converted and written here instead of
# refused. The writer is task 1452's (drive1452.py): each tensor goes to <leaf>.t1597-staging by a rename, a tensor
# already there is kept, and the write stops before the job's deadline, so the job ends by itself; the next job
# converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
BUILD = os.environ.get("T1597_BUILD") == "1"
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1597 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1), "job": JOB}
        _append("setup.jsonl", rec)
        logger.info(f"T1597 {rec}")
        return
    c = cache
    cache_dir = Path(cache_dir)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = cache_dir.parent / f".{cache_dir.name}.t1597-staging"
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
            logger.info(f"T1597 {rec}")
            raise KeyboardInterrupt(f"T1597 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on")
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
    logger.info(f"T1597 {rec}")


if BUILD:
    assert callable(_PUBLISH_TREE) and cache.load_model.__module__ == cache.__name__
    cache._publish_cache = _publish_resumable
# --- end of task 1597's change ---------------------------------------------------------------------------------------


def _load_model(tt_model, **kw):
    sub = kw.get("subfolder", "")
    if not BUILD and sub.startswith(("transformer", "text_encoder")) and kw.get("get_torch_state_dict") is not None and not tt_model.is_loaded():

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
    rec = {"kind": "swap", "to": to, "from": list(before), "now": [type(pipeline).__name__, pipeline._dit_weight_mode()], "seconds": round(time.perf_counter() - t0, 1)}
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
    req["kind"] = f"{scene}{mode}" + (f"-{c['arm']}" if c["arm"] else "")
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
    for k in ("MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_LOWRES_UPSCALE"):
        os.environ.pop(k, None)
    os.environ["MINIMAX_H3_LOWRES_STEPS"] = "0"  # stock: the stage off, as job1597.sh sets it
    if c["lowres"]:
        os.environ.update(MINIMAX_H3_LOWRES_STEPS=c["lowres"][0], MINIMAX_H3_LOWRES_SCALE=c["lowres"][1], MINIMAX_H3_LOWRES_UPSCALE="learned")
    prompt = CASES[scene]["video_prompt"] + (LONG_TAIL if c.get("pad") in PADLONG else "")
    if PADSTATE:
        if c.get("pad_rung"):
            pipeline.bucket_ladder = tuple(r for r in PADSTATE["full"] if r >= c["pad_rung"])
        else:
            pipeline.bucket_ladder = PADSTATE["served"]
        req["ladder_len"] = len(pipeline.bucket_ladder)
    _floor_arm(pipeline, c)
    request = dict(REQUEST)
    if c.get("pad") in PADPORT:
        request.update(height=1344, width=768)
        pics = {k: v.resize((768, 1344), Image.LANCZOS) for k, v in pics.items()}
        req["kind"] += "-p"
    req["progs0"] = _progs()
    try:
        out = pipeline(prompt, seed=seed, on_event=on_event, **steps_kw, **pics, **request)
    finally:
        req["progs1"] = _progs()
        if FLOORARM["mods"]:  # what the request itself ran with (the guard's setter writes them per request)
            m0 = next((m for m, orig in FLOORARM["mods"] if orig), FLOORARM["mods"][0][0])  # a module the tree gave floor rows
            req["floor_rows_run"] = sorted({int(x) for m, _ in FLOORARM["mods"] for x in (m.agmm_table_floor_rows or ())})  # over all modules
            req["rows_pins_run"] = getattr(m0, "balanced_rows_pins", None)
        if PADSTATE:
            pipeline.bucket_ladder = PADSTATE["served"]
    call_s = time.perf_counter() - t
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
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]) if c["model"] == "flash" else None,
        "model": c["model"],
        "adapter": {"hyperflow": ADAPTER, "lightx2v": LIGHT, "flash": None}[c["model"]],
        "rendered_by": type(pipeline).__name__,
        "sol_schedule": repr(getattr(pipeline, "_sol_schedule", None)),
        "vsa_sparsity": VSA or None,
        "extra_rungs": LADDER or None,
        "bucket": (req.get("buckets") or [None])[-1],
        "buckets_seen": list(req.get("buckets") or []),
        "request_rows": (req.get("seq_lens") or [None])[-1],
        "request_rows_seen": list(req.get("seq_lens") or []),
        "pad_arm": c.get("pad"),
        "programs_built": req["progs1"] - req["progs0"] if isinstance(req.get("progs0"), int) and isinstance(req.get("progs1"), int) else None,
        "program_cache_entries": req.get("progs1"),
        "floor_rungs": STATE1713.get("floor"), "floor_arm": STATE1713.get("floor_on"), "floor_rows": STATE1713.get("floor_rows"), "floor_modules": STATE1713.get("floor_modules"),
        "floor_rows_run": req.get("floor_rows_run"), "rows_pins_run": req.get("rows_pins_run"),
        "pad_rung": c.get("pad_rung"),
        "ladder_len": req.get("ladder_len"),
        "prompt_long": c.get("pad") in PADLONG,
        "prompt_chars": len(prompt),
        "prompt_words": len(prompt.split()),
        "dense_step": DENSE or None,
        "dense_applied": PADSTATE.get("dense"),
        "pipeline_flags": PADSTATE.get("flags"),
        "last_seq_len": repr(getattr(pipeline, "last_seq_len", None)),
        "dynamic_length": getattr(pipeline, "dynamic_length", None),
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "request": request,
        "start_picture": FRAME if mode != "t" else None,
        "first_clip_of_process": first,
        "first_of_kind_in_process": c["first_of_kind"],
        "first_of_grid_in_process": c["first_of_grid"],
        "warm_up_clip": c["warm"],
        "arm": c["arm"] or "stock",
        "lowres": c["lowres"],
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
    rec["audio_sha256"] = hashlib.sha256(w.tobytes()).hexdigest()  # of the samples frames/<clip>.audio.npy holds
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

def _run(mesh_device):
    todo = _plan()
    if all(_made(c) for c in todo if not c["swap"] and not c["warm"]):
        (ROOT / "done").write_text("all clips exist\n")
        return
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir("text_encoder", "vae", "audio_vae"),
        task="t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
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
        if FLOOR:
            import models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash as _pf

            _key = ("t2va", 4, 8)
            _pf.FLASH_TABLE_FLOOR_RUNGS = {**_pf.FLASH_TABLE_FLOOR_RUNGS, _key: tuple(sorted(set(_pf.FLASH_TABLE_FLOOR_RUNGS[_key]) | FLOOR))}
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH, **vsa, **ladder)
        STATE1713["dev"] = mesh_device
        try:
            STATE1713["floor"] = [int(x) for x in pipeline._table_floor_rungs()]
        except Exception as e:
            STATE1713["floor"] = repr(e)
        logger.info(f"T1713 floor rungs of the pipeline: {STATE1713['floor']} (T1713_FLOOR {sorted(FLOOR)}), program cache {_progs()}")
        assert not FLOOR or FLOOR <= set(STATE1713["floor"]), f"T1713_FLOOR {sorted(FLOOR)} not in the pipeline's floor rungs {STATE1713['floor']}"
        if PAD or DENSE:
            tree = tuple(pipeline.bucket_ladder)
            flags = {k: getattr(pipeline, k, None) for k in ("trace_denoise", "bucket_denoise", "dynamic_length", "sp_factor")}
            served, sp = tree, flags["sp_factor"]
            # the serving worker's rule (h3_dense_ladder): no rung added on a traced, unbucketed or dynamic pipeline
            if DENSE and tree and isinstance(sp, int) and not flags["trace_denoise"] and flags["bucket_denoise"] and not flags["dynamic_length"] and not DENSE % (sp * 32):
                top = min(DENSE_TOP, tree[-1])
                served = tuple(sorted(set(tree) | set(range(DENSE * -(-tree[0] // DENSE), top + 1, DENSE))))
            PADSTATE.update(tree=tree, served=served, flags=flags, dense=served != tree)
            PADSTATE["full"] = tuple(sorted(set(served) | {r for r in PAD.values() if r}))
            pipeline.bucket_ladder = served
            print(f"T1713 ladder: tree {len(tree)} rungs, as served {len(served)} (step {DENSE}, applied {served != tree}), flags {flags}; pad arms {PAD}, long prompt {sorted(PADLONG)}; rungs 76800..83000 as served {[r for r in served if 76800 <= r <= 83000]}", flush=True)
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
        "flash": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ("flash_subfolder", "flash_dir", "flash_layout", "_flash_digest")},
        "grids": {str(k): _plain(v) for k, v in FLASH_SIGMA_GRIDS.items()},
        "warm_up": "warmup=False; warm-up clips rendered by the driver instead",
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": pipeline._dit_weight_mode(),
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "switches": _switches(),
        "host": _host(),
    }
    _append("setup.jsonl", setup)
    logger.info(f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}")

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
        return decode0(vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw)

    select0 = pipeline._select_bucket

    def select(*args, **kw):  # the rung each call pads to, kept in the clip's json
        rung = select0(*args, **kw)
        req.setdefault("buckets", []).append(rung if rung is None else int(rung))
        seq = args[0] if args else kw.get("seq_len")
        req.setdefault("seq_lens", []).append(int(seq) if isinstance(seq, (int, float)) else None)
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
                if all(_made(x) for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                if _left() < 150:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, a swap and its clip need about 150 s")
                _swap(pipeline, c["swap"])
                live = c["swap"]
                seen.clear()  # the traces went with the old transformer
                grids.clear()
                continue
            frames, kind = c["frames"], (c["model"], c["scene"], c["mode"], c["frames"], c["forwards"], c["arm"], c.get("pad"))
            assert c["model"] == live, f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    if not x["warm"] and (x["model"], x["scene"], x["mode"], x["frames"], x["forwards"], x["arm"], x.get("pad")) == kind:
                        later.append(x)
                if kind in seen or all(_made(x) for x in later):
                    continue
            elif _made(c):
                continue
            REQUEST["num_frames"] = frames
            key0 = f"t1713_clip_s_{SHORT[c['model']]}n{frames}_f{c['forwards']}_{c['mode']}"
            key = f"{key0}_{c['arm'] or 'stock'}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = 40.0 if rendered == 0 else COLD_S[frames] if kind not in seen else _times().get(key, WARM_S[frames]) + 15
            if ARM and not c["warm"] and c["arm"] is None:
                need += _times().get(f"{key0}_{ARM[0]}", WARM_S[frames]) + 15
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, (c["model"], c["forwards"]) not in grids
            clip_s = _render(pipeline, c, req, image, rendered == 0, last)
            rendered += 1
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
            _run(mesh_device)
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
