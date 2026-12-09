# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1620.py: the Flash clip driver of job1620.sh. A plan is a comma list of tokens: clips, their warm-ups and
swaps; a token `arm<letter>` sets the keys of that arm (T1636_ARMS, JSON: letter -> env keys) for the clips that follow.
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

import cProfile
import hashlib
import io
import json
import os
import pstats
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
SEEDS = (44,)
TIMES = ROOT / "times.json"
# t1636: arms (letter -> env keys) and the stages outside the forwards that are timed
ARMS = json.loads(os.environ.get("T1636_ARMS") or "{}")
BASE_ENV = dict(os.environ)
STAGES, CLOCK, MESH = [], [0.0], [None]
# t1648: the parts of the `text` stage are timed only while that stage runs; modules whose calls are wrapped
PARTS_ON, WRAPPED = [False], set()
# t1636: an arm with `_decodes: N` runs the clip's video decode N more times on the same rows (decodes.jsonl)
REDECODE = {"n": 0, "call": None}
SYNC_AFTER = ("text", "kf_encode", "audio_decode")
PIPE_STAGES = (
    ("_encode_request_prompt", "text"),
    ("_encode_keyframes", "kf_encode"),
    ("_build_schedulers", "schedulers"),
    ("_prepare_transformer", "transformer_prep"),
    ("_denoise_and_decode", "denoise_and_decode"),
    ("_prepare_audio_decoder", "audio_prep"),
    ("_decode_audio", "audio_decode"),
    ("_set_decode_tile_overlap", "tile_overlap"),
    ("_decode_on_frames", "on_frames"),
)
PM_STAGES = (("build_packed_sequence", "pack"), ("prepare_keyframe_image", "kf_prepare"))
VAE_STAGES = (("reserve_decode_output", "reserve_out"), ("decode", "vae_decode"))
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


# t1648: an optional `-r<digit>` makes repeats of one request clips of their own
TOKEN = re.compile(r"(w)?(h|l)?(ex4|mo|sc1)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(42|43|44|45)(?:-r[1-9])?")
COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 362: 170.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}


def _plan():
    """One dict per plan token: a clip (scene, frame count, forwards, `e`, seed, joined by dashes; a leading `w` marks
    its warm-up, a leading `h` the HyperFlow clip) or a swap (swaph, swapf, arm<letter>)."""
    todo, arm = [], ""
    for tok in PLAN:
        if tok.startswith("arm") and tok[3:] in ARMS:  # t1636: the arm's keys from here on; its clips carry the letter
            arm = tok[3:]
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
        )
        ok = {
            "hyperflow": c["forwards"] == 8,
            "lightx2v": c["forwards"] == 4,
            "flash": c["forwards"] in FLASH_SIGMA_GRIDS,
        }[c["model"]]
        assert ok, f"{tok}: no grid of {c['forwards']} forwards"
        # t1648: the hedgehog's prompt may also run as text alone (the same prompt on both kinds of request)
        assert c["mode"] == "t" or c["scene"] == "ex4", f"{tok}: the tracking shots (mo, sc1) are text alone"
        todo.append(c)
    return todo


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


def _frames_hash(frames):
    try:
        return hashlib.sha256(np.ascontiguousarray(frames).tobytes()).hexdigest()
    except Exception as e:
        return f"unhashable {type(frames).__name__}: {e}"[:120]


PINS_HIT = {"n": 0, "wrapped": False}


def _count_pins():
    """t1636: count the decoder matmuls that took a pin (a tree without the pins code counts none)."""
    from models.tt_dit.models.vae.minimax_h3 import decoder_minimax_h3 as dm

    PINS_HIT["n"] = 0
    inner = getattr(dm, "_pinned_matmul_config", None)
    if inner is None or PINS_HIT["wrapped"]:
        return

    def counted(*args, **kw):
        config = inner(*args, **kw)
        PINS_HIT["n"] += config is not None
        return config

    dm._pinned_matmul_config = counted
    PINS_HIT["wrapped"] = True


def _arm(pipeline, tok):
    """t1636: the keys of arm `tok[3:]` (T1636_ARMS: letter -> keys) for the clips that follow; the keys of every other
    arm go back to the job's own value first. A key that starts with `_` is for this driver: `_release` drops the
    denoise traces, so the block's warm-up clip captures them again."""
    for keys in ARMS.values():
        for k in keys:
            if k in BASE_ENV:
                os.environ[k] = BASE_ENV[k]
            else:
                os.environ.pop(k, None)
    keys = ARMS[tok[3:]]
    REDECODE["n"] = int(keys.get("_decodes", 0))
    _count_pins()
    os.environ.update({k: str(v) for k, v in keys.items() if not k.startswith("_")})
    t0 = time.perf_counter()
    if keys.get("_release") and getattr(pipeline, "trace_denoise", False):
        pipeline._release_denoise_traces()
    rec = {"kind": "arm", "token": tok, "keys": keys, "release_s": round(time.perf_counter() - t0, 2)}
    _append("setup.jsonl", rec)
    logger.info(f"T1636 arm {json.dumps(rec)}")


def _stage(label, t0, t1=None, **more):
    """t1636: one timed stage of the clip in flight, seconds from the clip's start."""
    t1 = time.perf_counter() if t1 is None else t1
    STAGES.append({"stage": label, "t0": round(t0 - CLOCK[0], 4), "t1": round(t1 - CLOCK[0], 4), **more})


def _stage_timer(obj, attr, label):
    """t1636: time every call of `obj.attr` as stage `label`; with T1636_SYNC=1 a device sync follows the stages of
    SYNC_AFTER, its seconds kept apart (how long the device still worked after the call returned). Returns the
    original, or None where the attribute is missing."""
    orig = getattr(obj, attr, None)
    if orig is None:
        return None

    def run(*args, **kw):
        prof = None
        if label == "text":  # t1648: the parts are timed from here; T1648_PROFILE=1 runs the stage under cProfile
            PARTS_ON[0] = True
            if os.environ.get("T1648_PROFILE") == "1":
                prof = cProfile.Profile()
        t0 = time.perf_counter()
        try:
            if prof is not None:
                return prof.runcall(orig, *args, **kw)
            return orig(*args, **kw)
        finally:
            t1 = time.perf_counter()
            more = {}
            if label == "text":
                PARTS_ON[0] = False
                if prof is not None:
                    more.update(_profile_lines(prof))
            if label in SYNC_AFTER and os.environ.get("T1636_SYNC") == "1":
                ttnn.synchronize_device(MESH[0])
                more["sync_s"] = round(time.perf_counter() - t1, 4)
            _stage(label, t0, t1, **more)

    setattr(obj, attr, run)
    return orig


def _profile_lines(prof):
    """t1648: the profile of one `text` stage as lines, by cumulative and by own time."""
    out = {}
    for key, order, n in (("profile_cum", "cumulative", 70), ("profile_own", "tottime", 45)):
        s = io.StringIO()
        pstats.Stats(prof, stream=s).strip_dirs().sort_stats(order).print_stats(n)
        out[key] = [l.rstrip()[:140] for l in s.getvalue().splitlines() if l.strip()][: n + 8]
    return out


def _part(obj, attr, label, sync=False, info=None):
    """t1648: time every call of `obj.attr` made inside the `text` stage as part `tx.<label>`; with T1648_SYNC=1 a
    device sync follows the parts marked `sync`, its seconds kept apart. Returns the original, or None."""
    orig = getattr(obj, attr, None)
    if orig is None:
        return None

    def run(*args, **kw):
        if not PARTS_ON[0]:
            return orig(*args, **kw)
        t0 = time.perf_counter()
        out = orig(*args, **kw)
        t1 = time.perf_counter()
        more = {}
        if sync and os.environ.get("T1648_SYNC") == "1":
            ttnn.synchronize_device(MESH[0])
            more["sync_s"] = round(time.perf_counter() - t1, 4)
        if info is not None:
            try:
                more.update(info(out))
            except Exception as e:  # the timer must never end a clip
                more["info_error"] = repr(e)[:80]
        _stage("tx." + label, t0, t1, **more)
        return out

    setattr(obj, attr, run)
    return orig


class _TimedCall:
    """t1648: a callable (the image processor) whose calls inside the `text` stage are part `tx.<label>`."""

    def __init__(self, inner, label):
        self.__dict__.update(_inner=inner, _label=label)

    def __call__(self, *args, **kw):
        t0 = time.perf_counter()
        out = self._inner(*args, **kw)
        if PARTS_ON[0]:
            _stage("tx." + self._label, t0)
        return out

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _parts_install(pipeline, undo):
    """t1648: timers on the parts of the `text` stage (`MiniMaxH3Pipeline._encode_request_prompt` and below). The
    text encoder and the vision tower are wrapped when the pipeline first hands them out."""

    def add(obj, attr, label, **kw):
        undo.append((obj, attr, _part(obj, attr, label, **kw)))

    def presentation(out):
        ids, _tags, _mm, pixels, grid = out
        return {
            "tokens": int(ids.shape[1]),
            "pixels": None if pixels is None else list(pixels.shape),
            "grid": None if grid is None else grid.tolist(),
        }

    def encoder(enc):
        add(enc, "upload_inputs", "enc_upload", sync=True)
        add(enc, "forward", "enc_forward", sync=True)
        add(enc, "merge_vision", "enc_merge_vision")
        add(getattr(enc, "embed_tokens", None), "forward", "enc_embed")
        for layer in getattr(enc, "layers", ()):
            add(layer, "forward", "enc_layer")

    def tower(tw):
        add(tw, "prepare_rope", "tower_rope")
        add(tw, "prepare_pos_embeds", "tower_pos")
        add(tw, "forward", "tower_forward", sync=True)
        add(tw, "_gather_tokens", "tower_gather")
        add(getattr(tw, "patch_embed", None), "forward", "tower_patch_embed")
        add(getattr(tw, "merger", None), "forward", "tower_merger")
        for block in getattr(tw, "blocks", ()):
            add(block, "forward", "tower_block")
        for merger in getattr(tw, "deepstack_merger_list", ()):
            add(merger, "forward", "tower_deepstack")

    def handed_out(attr, label, wrap):
        orig = getattr(pipeline, attr, None)
        if orig is None:
            return None

        def run(*args, **kw):
            t0 = time.perf_counter()
            out = orig(*args, **kw)
            if PARTS_ON[0]:
                _stage("tx." + label, t0)
            if out is not None and id(out) not in WRAPPED:
                WRAPPED.add(id(out))
                wrap(out)
            return out

        setattr(pipeline, attr, run)
        return orig

    add(pipeline, "encode_prompt", "encode_prompt")
    add(pipeline, "_encode_prompt_device", "encode_device")
    add(pipeline, "_build_presentation", "presentation", info=presentation)
    undo.append((pipeline, "_prepare_text_encoder", handed_out("_prepare_text_encoder", "prep_encoder", encoder)))
    undo.append((pipeline, "_prepare_vision_tower", handed_out("_prepare_vision_tower", "prep_tower", tower)))
    for attr, label, sync in (
        ("prompt_reuse_key", "reuse_key", False),
        ("pad_patches_for_sp", "pad_patches", False),
        ("vision_cu_seqlens", "cu_seqlens", False),
        ("bf16_tensor", "bf16_upload", True),
        ("vision_token_runs", "vision_runs", False),
        ("mrope_position_ids", "mrope_ids", False),
        ("create_rope_tensors", "text_rope", False),
        ("local_device_to_torch", "to_host", False),
    ):
        add(pm, attr, label, sync=sync)
    try:
        proc = pipeline.image_processor
        pipeline._image_processor = _TimedCall(proc, "image_processor")
        undo.append((pipeline, "_image_processor", proc))
    except Exception as e:
        logger.warning(f"T1648 no timer on the image processor: {e!r}")
    logger.info(f"T1648 parts: {sum(1 for _, _, o in undo if o is not None)} timers in")


def _timed_start(obj, attr="_start_keyframe_encode"):
    """t1636: the two halves of the keyframes' early encode: the call that queues the waves is stage `kf_start`, the
    call it returns (the read in the vae_encode stage) is stage `kf_read`. Returns the original, or None."""
    orig = getattr(obj, attr, None)
    if orig is None:
        return None

    def run(*args, **kw):
        t0 = time.perf_counter()
        read = orig(*args, **kw)
        _stage("kf_start", t0, time.perf_counter())

        def timed_read():
            t2 = time.perf_counter()
            try:
                return read()
            finally:
                _stage("kf_read", t2, time.perf_counter())

        return timed_read

    setattr(obj, attr, run)
    return orig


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


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}"
    steps, marks = [], {}
    if os.environ.get("T1636_SYNC") == "1":
        ttnn.synchronize_device(MESH[0])
    STAGES.clear()
    t = CLOCK[0] = time.perf_counter()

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
    result_s = time.perf_counter() - t - call_s
    video = np.ascontiguousarray(video)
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
        "call_s": round(call_s, 4),
        "result_s": round(result_s, 4),
        "stages": list(STAGES),
        "arm_env": {k: os.environ.get(k) for keys in ARMS.values() for k in keys if not k.startswith("_")},
        "overlap_env": os.environ.get("H3_VAE_TILE_OVERLAP"),
        "decode_tile_overlap": getattr(pipeline._vae, "decode_tile_overlap", None),
        "decode_profile": {
            k: round(float(v), 4)
            for k, v in (getattr(pipeline._vae, "last_decode_profile", None) or {}).items()
            if isinstance(v, (int, float))
        },
        "qkv_env": os.environ.get("MINIMAX_H3_QKV_MM_FIDELITY"),
        "ff_up_env": os.environ.get("MINIMAX_H3_FF_UP_MM_FIDELITY"),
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
    export_video_audio_yuv(
        video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps, audio=Audio(waveform=wave, sampling_rate=out.sampling_rate)
    )
    rec["export_s"] = round(time.perf_counter() - t1, 3)
    _append("results.jsonl", rec)
    for i in range(0 if c["warm"] or REDECODE["call"] is None else REDECODE["n"]):
        load = os.getloadavg()[0]
        hits = PINS_HIT["n"]
        t0 = time.perf_counter()
        try:
            again = REDECODE["call"]()
            again = again.result() if hasattr(again, "result") else again
        except Exception as e:  # the clip itself is kept: only the repeats end here
            _append("decodes.jsonl", {"clip": name, "i": i, "error": f"{type(e).__name__}: {e}"[:600]})
            logger.warning(f"T1636 decode {name} {i}: failed, no more repeats: {e}")
            REDECODE["n"] = 0
            break
        wall = time.perf_counter() - t0
        profile = getattr(pipeline._vae, "last_decode_profile", None) or {}
        row = {
            "clip": name,
            "i": i,
            "wall_s": round(wall, 4),
            "load1": round(load, 2),
            "frames_sha256": _frames_hash(again),
            "pins_hit": PINS_HIT["n"] - hits,
            "clip_frames_sha256": rec["frames_sha256"],
            "arm_env": rec["arm_env"],
            "profile": {k: round(float(v), 4) for k, v in profile.items() if isinstance(v, (int, float))},
        }
        _append("decodes.jsonl", row)
        logger.info(f"T1636 decode {name} {i}: {wall:.3f} s")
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
        pipeline = MiniMaxH3FlashPipeline.create_pipeline(**common, flash_path=FLASH, **vsa, **ladder)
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
        "warm_up": "warmup=False; warm-up clips rendered by the driver instead",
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
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    req = {}
    draw0 = pm.draw_request_latents

    def draw(*args, **kw):
        t0 = time.perf_counter()
        out = draw0(*args, **kw)
        t1 = time.perf_counter()
        _stage("draw", t0, t1)
        if "seed" in req and "noise_sha256" not in req:  # the request's own draw is the first one
            try:
                req["noise_sha256"] = _save_noise(req["seed"], out, kw, req["kind"])
            except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                req["noise_error"] = f"{type(e).__name__}: {e}"[:300]
        _stage("drv_noise_save", t1)
        return out

    last = None
    if any(c.get("mode") == "e" for c in todo):
        last = Image.open(END).convert("RGB")
        assert last.size == (REQUEST["width"], REQUEST["height"]), f"{END}: {last.size}"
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
        t0 = time.perf_counter()
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        t1 = time.perf_counter()
        _stage("drv_rows_copy", t0, t1)
        REDECODE["call"] = lambda: decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )
        try:
            return REDECODE["call"]()
        finally:
            _stage("video_decode", t1)

    select0 = pipeline._select_bucket

    def select(*args, **kw):  # the rung each call pads to, kept in the clip's json
        rung = select0(*args, **kw)
        req.setdefault("buckets", []).append(rung if rung is None else int(rung))
        return rung

    pipeline._decode_video = decode
    pipeline._select_bucket = select
    pm.draw_request_latents = draw
    MESH[0] = mesh_device
    undo = [(o, a, _stage_timer(o, a, lab)) for o, a, lab in ((pipeline, a, lab) for a, lab in PIPE_STAGES)]
    undo += [(pm, a, _stage_timer(pm, a, lab)) for a, lab in PM_STAGES]
    undo.append((pipeline, "_start_keyframe_encode", _timed_start(pipeline)))
    undo += [(pipeline._vae, a, _stage_timer(pipeline._vae, a, lab)) for a, lab in VAE_STAGES]
    _parts_install(pipeline, undo)
    rendered = 0
    seen, grids = set(), set()
    try:
        for i, c in enumerate(todo):
            name = c["name"]
            if c["swap"]:
                # a swap is redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                if c["swap"].startswith("arm"):
                    _arm(pipeline, c["swap"])
                    seen.clear()  # each block starts with its own warm-up clip
                    continue
                if _left() < 150:
                    raise OutOfTime(f"{name}: {_left():.0f} s left, a swap and its clip need about 150 s")
                _swap(pipeline, c["swap"])
                live = c["swap"]
                seen.clear()  # the traces went with the old transformer
                grids.clear()
                continue
            frames, kind = c["frames"], (c["model"], c["scene"], c["mode"], c["frames"], c["forwards"])
            assert c["model"] == live, f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    if not x["warm"] and (x["model"], x["scene"], x["mode"], x["frames"], x["forwards"]) == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            key = f"clip_s_{SHORT[c['model']]}n{frames}_f{c['forwards']}_{c['mode']}"
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = (
                40.0
                if rendered == 0
                else COLD_S[frames]
                if kind not in seen
                else _times().get(key, WARM_S[frames]) + 15
            ) + 2.0 * REDECODE["n"]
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
        for o, a, orig in undo:
            if orig is not None:
                setattr(o, a, orig)
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        pipeline._select_bucket = select0
        cache.load_model = _orig_load_model
    (ROOT / "done").write_text("all clips exist\n")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1205(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "stopped").unlink(missing_ok=True)
    try:
        _run_plan(mesh_device)
    except (OutOfTime, KeyboardInterrupt) as e:
        (ROOT / "stopped").write_text(f"{type(e).__name__}: {e}\n")
        logger.warning(f"T1205 stopped: {type(e).__name__}: {e}")
