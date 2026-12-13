# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_da1755.py (task 1755, order 5224): task 1744's drive1744.py plus T1755_RUNG, one more rung on the ladder
after serving's rule. The rest is unchanged. Below, the text of drive1707.py (task 1707): where the seconds go when an H3 first+last clip (10 s, 1344x768, 243 frames) gets an
audio reference, against the same clip without one. The driver of job1707.sh; one model load per job.

Patterns copied from the lane toolkit: the stop path, the resumable leaf writer, the load guard, the clip record and
the gate of drive_flash1686.py; the ref2va create, the picture crop and the miss rule of drive1663.py.

Mode (T1707_MODE), both on the Turbo pipeline with a LightX2V 4-step adapter (num_inference_steps=5):
  fl   task t2va,   adapter minimax_h3_fl2v_turbo_4step_v1.3: pipeline(prompt, image=first, last_image=last)
  ref  task ref2va, adapter minimax_h3_ref2v_turbo_4step_v1.0 (weights transformer_ref):
       pipeline(prompt, references=[Reference(image=first, anchor="first"), Reference(image=last, anchor="last")
       (, Reference(audio=waveform, sample_rate=rate))])
Plan (T1707_PLAN): a comma list of [w]<arm>-s<seed>; arms fl (mode fl), anc, a5, a8 (mode ref; a5 and a8 add the
audio file of about 5 s or 8 s). A leading w marks an untimed warm-up clip: it is rendered and recorded like any
other, with warm_up true. A job runs its whole plan in order, every time.
Nothing but the request and what the task names is set: Sol, low-res steps, step cache and tile overlap stay at the
tree's defaults for the job kind and are read back into each row's `settings`.

Environment: T1707_ROOT (the lane folder), T1707_OUT (out/<label>), T1707_DEADLINE (epoch s), T1707_LABEL,
T1707_MODE, T1707_PLAN, T1707_BUILD (1: a missing transformer leaf is converted and written by the resumable
writer and the job renders nothing; 0: a missing leaf is an error), T1707_STOP (the stop file). Optional: T1707_JOB,
T1707_SHA, T1707_FIRST, T1707_LAST, T1707_PROMPT, T1707_A5, T1707_A8, T1707_ADAPTERS, T1707_AUDIO_EAGER (1: the
audio decode runs eagerly, drive1663.py's setting; default 0, the tree's own).

Written to T1707_OUT: results.jsonl (one line per clip, one {"event": "model_load"} and one {"event": "end"} line
per process, each flushed and fsynced), clips/<token>.mp4 for timed clips, and the files `done` or `stopped`.
Timers nest: `s` is the whole time inside a wrapped function, `own` is `s` without the wrapped functions it called.
"""

import hashlib
import json
import os
import signal
import time
from pathlib import Path

# PLAN-PARSER-BEGIN (self-contained: the local self-test runs this block alone, without the device library)
import re

PLAN_TOKEN = re.compile(r"(w)?(n)?(p)?(fl|t2|anc|va|vb|vw|vid)-s([0-9]{1,6})")
MODE_ARMS = {"fl": ("fl", "t2"), "ref": ("anc", "va", "vb", "vw", "vid")}


def parse_plan(text, mode):
    """One dict per plan token, in order. ValueError for an unknown mode or token, or an arm that does not fit the
    mode. A token that comes again keeps its name with -r2, -r3, ... (the mp4's name)."""
    if mode not in MODE_ARMS:
        raise ValueError(f"mode '{mode}' is not one of {', '.join(MODE_ARMS)}")
    rows, seen = [], {}
    for idx, tok in enumerate(text.split(",")):
        m = PLAN_TOKEN.fullmatch(tok)
        if not m:
            raise ValueError(f"unknown plan token '{tok}': [w](fl|anc|a5|a65|a8)-s<seed>")
        arm = m.group(4)
        if arm not in MODE_ARMS[mode]:
            raise ValueError(f"plan token '{tok}': arm {arm} does not fit mode {mode} ({', '.join(MODE_ARMS[mode])})")
        seen[tok] = seen.get(tok, 0) + 1
        rows.append(
            {
                "idx": idx,
                "token": tok,
                "name": tok if seen[tok] == 1 else f"{tok}-r{seen[tok]}",
                "warm_up": bool(m.group(1)),
                "arm": arm,
                "seed": int(m.group(5)),
                "forget": bool(m.group(2)),
                "new_prompt": bool(m.group(3)),
            }
        )
    return rows


# PLAN-PARSER-END

ROOT = Path(os.environ["T1707_ROOT"])
OUT = Path(os.environ["T1707_OUT"])
DEADLINE = float(os.environ["T1707_DEADLINE"])
LABEL = os.environ["T1707_LABEL"]
MODE = os.environ["T1707_MODE"]
BUILD = os.environ.get("T1707_BUILD", "0") == "1"
JOB = os.environ.get("T1707_JOB", "")
SHA = os.environ.get("T1707_SHA", "")
AUDIO_EAGER = os.environ.get("T1707_AUDIO_EAGER", "0") == "1"
SERVE = os.environ.get("T1707_SERVE", "0") == "1"  # the serving project's rung rule on top of the tree's ladder
# T1717_WARM: "<rung>:<arm>,..." (cut 3). After the ladder is set, a tree whose warmup takes `rungs` binds each named
# rung with that arm's request; a tree without the argument (the before arm) runs nothing and says so in its row.
WARM = {int(r): a for r, a in (x.split(":") for x in os.environ.get("T1717_WARM", "").split(",") if x)}
FIRST = Path(os.environ.get("T1707_FIRST") or ROOT / "in/t1663/first.jpg")
LAST = Path(os.environ.get("T1707_LAST") or ROOT / "in/t1663/last.jpg")
PROMPT_FILE = Path(os.environ.get("T1707_PROMPT") or ROOT / "in/t1663/prompt.txt")
ADAPTERS = Path(os.environ.get("T1707_ADAPTERS") or ROOT / "models/lightx2v-h3-turbo")
AUDIO_FILES = {  # task 1735: voice A, voice B and a third recording that only warms the padded length
    "va": Path(os.environ.get("T1735_VA") or "/nonexistent/va.wav"),
    "vb": Path(os.environ.get("T1735_VB") or "/nonexistent/vb.wav"),
    "vw": Path(os.environ.get("T1735_VW") or "/nonexistent/vw.wav"),
}
KEEP = os.environ.get("T1744_KEEP", "default")  # task 1744: default | off | on
assert KEEP in ("default", "off", "on"), KEEP
AUDIO_HOP = 800  # samples per sound latent at 32 kHz (5 s gave 200 latents a channel in task 1707)
FRAMES, WIDTH, HEIGHT = 243, 1344, 768  # 10 s, the frame count of task 1686's 10 s first+last cell
XFILE = os.environ.get("T1707_XFILE", "")  # ErosMax: the fused file of serving's -r2v twin (no adapter)
FORWARDS = int(
    os.environ.get("T1707_FORWARDS", "4")
)  # the adapter's own 4 forwards: num_inference_steps = FORWARDS + 1, as tasks 1663 and 1686 passed
KINDS = {  # shifts: what the tree resolves by itself for the adapter (not passed; read back and compared)
    "fl": dict(
        task="t2va",
        parts=("transformer", "text_encoder", "vae", "audio_vae"),
        adapter="minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16.safetensors",
        shifts=(6.0, 3.0),
    ),
    "ref": dict(
        task="ref2va",
        parts=("transformer_ref", "text_encoder", "vae", "audio_vae"),
        adapter="minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16.safetensors",
        shifts=(12.0, 3.0),
    ),
}
MODEL = os.environ.get("T1785_MODEL", "lx")  # task 1785: lx = LightX2V as served, hf = HyperFlow as served
assert MODEL in ("lx", "hf"), MODEL
if MODEL == "hf":  # serving h3.py:80-91, 187-193: one adapter for both tasks, shifts 12.0/3.0 passed, fsdp on for ref2va only
    for _k in KINDS.values():
        _k.update(adapter="minimax_h3_hyperflow_8step_v1.0.safetensors", shifts=(12.0, 3.0))
# task 1785: a video clip as reference (arm vid): frames [VID_FROM, VID_FROM + VID_FRAMES) of the file, with their sound
VID_FILE = Path(os.environ.get("T1785_VID") or "/nonexistent/ref.mp4")
VID_FROM, VID_FRAMES = int(os.environ.get("T1785_VID_FROM", "0")), int(os.environ.get("T1785_VID_FRAMES", "73"))
RAW = os.environ.get("T1785_RAW", "0") == "1"  # keep each timed clip's frames as raw/<name>/frames.yuv on the box

# at import: a bad plan or a missing file is a pytest collection error, the device is never opened
PLAN = parse_plan(os.environ["T1707_PLAN"], MODE)
ADAPTER = ADAPTERS / KINDS[MODE]["adapter"]
_NEED = [FIRST, LAST, PROMPT_FILE, Path(XFILE) if XFILE else ADAPTER] + sorted(
    {AUDIO_FILES[c["arm"]] for c in PLAN if c["arm"] in AUDIO_FILES}
)
_NEED += [VID_FILE] if any(c["arm"] == "vid" for c in PLAN) else []
_GONE = [str(p) for p in _NEED if not p.is_file()]
if _GONE:
    raise RuntimeError(f"T1707 refused: missing {', '.join(_GONE)}")

import functools  # noqa: E402
import inspect  # noqa: E402
import math  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402
from loguru import logger  # noqa: E402
from PIL import Image  # noqa: E402

import ttnn  # noqa: E402, F401 (the build's library must load before the pipeline's modules)
from models.tt_dit.pipelines import residency as rz  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_turbo as pt  # noqa: E402
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import (  # noqa: E402
    MiniMaxH3Reference,
    decode_reference_audio,
    decode_reference_video,
)
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES  # noqa: E402
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir  # noqa: E402
from models.tt_dit.utils import cache  # noqa: E402
from models.tt_dit.utils.video import Audio, export_video_audio_yuv  # noqa: E402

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


class OutOfTime(Exception):
    pass


# Stop path (drive_flash1686.py's, from task 1649; proven on a galaxy by task 1639). A stop must end in the device
# close of the fixture's teardown, never in a kill:
# - the handlers are set at import and only record until the test body arms them, so a stop that lands while the
#   fixture opens the device is kept and the open is not torn;
# - the first stop also collapses the deadline, so every deadline checkpoint stops as well;
# - outside the test body a signal raises nothing, so the close itself is never interrupted;
# - the job body's stop file is read by a thread and handed to the main thread without a kernel signal;
# - SIGUSR1 dumps every thread's stack to the log (the job body asks for it when a stop is not taken).
import _thread  # noqa: E402
import faulthandler  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402

_STOP = {"why": None, "armed": False, "raised": 0.0, "at": []}
STOP_FILE = Path(os.environ.get("T1707_STOP") or (OUT / "stop-request"))
RETRY_S = 0.5  # a stop that did not reach the test body is raised again after this long


def _term(signum, frame):
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
        DEADLINE = 0.0
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
        if frame is not None and len(_STOP["at"]) < 40:  # where each raise went in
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
threading.Thread(target=_watch_stop_file, name="t1707-stop-file", daemon=True).start()


def _left():
    return DEADLINE - time.time()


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


def _row(rec):
    """One line of results.jsonl, on disk before the next step."""
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "label": LABEL, "mode": MODE, **rec}
    rec["pid"] = os.getpid()
    with open(OUT / "results.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---- the reference audio file ---------------------------------------------------------------------------------------


def _read_wav(path):
    """A PCM wav by the standard library, for a venv without PyAV: (channels, samples) float32 and the rate."""
    import wave

    with wave.open(str(path), "rb") as w:
        channels, width, rate, count = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(count)
    if width == 1:
        a = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        a = (((b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)) ^ 0x800000) - 0x800000).astype(np.float32) / 8388608.0
    elif width == 4:
        a = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"{path}: {width} bytes a sample")
    return torch.from_numpy(np.ascontiguousarray(a.reshape(-1, channels).T)), int(rate)


def _video_ref():
    """The video reference as the serving project's worker builds it (ltx_server/worker.py:986-992, read 12-13): frames,
    rate and the clip's own soundtrack by the tree's `decode_reference_video`, here cut to VID_FRAMES frames from
    VID_FROM with the sound of the same span. Returns the reference and its record."""
    frames, fps, soundtrack = decode_reference_video(str(VID_FILE))
    a, b = VID_FROM, VID_FROM + VID_FRAMES
    assert len(frames) >= b, (len(frames), b)
    frames = frames[a:b]
    wave_, rate = soundtrack or (None, None)
    if wave_ is not None:
        wave_ = wave_[..., int(round(a / fps * rate)) : int(round(b / fps * rate))]
    info = {
        "file": str(VID_FILE),
        "frames": [a, b],
        "frames_shape": list(frames.shape),
        "fps": fps,
        "seconds": round(len(frames) / fps, 3),
        "sample_rate": rate,
        "channels": int(wave_.shape[0]) if wave_ is not None else 0,
        "sound_s": round(wave_.shape[-1] / rate, 3) if wave_ is not None else None,
        "reader": "decode_reference_video (PyAV)",
    }
    return MiniMaxH3Reference(video=frames, fps=fps, audio=wave_, sample_rate=rate), info


def _read_audio(path):
    """The reference waveform as the pipeline takes it: (channels, samples) float32 at the file's own rate, by the
    tree's `decode_reference_audio` (PyAV); the standard library's wav reader only when PyAV cannot be imported."""
    try:
        wave_, rate = decode_reference_audio(str(path))
        return wave_, int(rate), "decode_reference_audio (PyAV)"
    except ImportError:
        wave_, rate = _read_wav(path)
        return wave_, rate, "wave (standard library; PyAV not importable)"


AUDIO_INFO = {}  # read once at import: a file that cannot be read is a collection error, the device is never opened
for _arm in sorted(
    {c["arm"] for c in PLAN if c["arm"] in AUDIO_FILES} | {a for a in WARM.values() if a in AUDIO_FILES}
):
    _w, _r, _how = _read_audio(AUDIO_FILES[_arm])
    AUDIO_INFO[_arm] = {
        "file": str(AUDIO_FILES[_arm]),
        "seconds": round(_w.shape[-1] / _r, 3),
        "sample_rate": _r,
        "channels": int(_w.shape[0]),
        "reader": _how,
        "latents": -(-_w.shape[-1] // AUDIO_HOP) if _r == 32000 else None,
    }
try:
    import torchaudio  # noqa: F401 (the tree resamples a reference whose rate is not the audio VAE's with it)

    TORCHAUDIO = True
except Exception:  # noqa: BLE001
    TORCHAUDIO = False
logger.info(
    f"T1707 import: mode {MODE}, plan {[c['name'] for c in PLAN]}, build {BUILD}, audio eager {AUDIO_EAGER}, "
    f"adapter {ADAPTER.name if not XFILE else None}, file {XFILE or None}, forwards {FORWARDS}, audio {json.dumps(AUDIO_INFO)}, torchaudio {TORCHAUDIO}"
)


# ---- timers ---------------------------------------------------------------------------------------------------------

REQ = {}  # the clip in flight (timers, log, spies); empty between clips
LOAD_TIMERS = {}  # what the wrapped functions took outside a clip (the model load)
LOADS = []  # every cache.load_model call of the process
MISSING = []  # names this tree does not have as plain functions: not wrapped
_LOCK = threading.Lock()
_TL = threading.local()


def _add(key, seconds, own):
    with _LOCK:
        store = REQ["timers"] if "timers" in REQ else LOAD_TIMERS
        cell = store.setdefault(key, {"s": 0.0, "own": 0.0, "n": 0})
        cell["s"] += seconds
        cell["own"] += own
        cell["n"] += 1


class _Timed:
    """`with _Timed(name):` adds the block's seconds to the clip in flight; `own` leaves out nested timed blocks."""

    __slots__ = ("key", "t0", "child")

    def __init__(self, key):
        self.key, self.child = key, 0.0

    def __enter__(self):
        stack = getattr(_TL, "stack", None)
        if stack is None:
            stack = _TL.stack = []
        stack.append(self)
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self.t0
        stack = _TL.stack
        stack.pop()
        if stack:
            stack[-1].child += dt
        _add(self.key, dt, dt - self.child)
        return False


def _timed_fn(key, fn):
    def call(*a, **kw):
        with _Timed(key):
            return fn(*a, **kw)

    return call


def _spy(name, value):
    if "spies" in REQ:
        REQ["spies"].setdefault(name, []).append(value)


# ---- wrappers on the pipeline class (set before create_pipeline, so bound copies taken at build time are wrapped) -----

CLS = pm.MiniMaxH3Pipeline if XFILE else pt.MiniMaxH3TurboPipeline
_HOOKED = []  # (class, name, the class had its own, what it had)


def _hook(cls, name, make):
    try:
        fn = inspect.getattr_static(cls, name)
    except AttributeError:
        fn = None
    if not inspect.isfunction(fn) or inspect.isgeneratorfunction(fn):
        MISSING.append(f"{cls.__name__}.{name}")
        return
    _HOOKED.append((cls, name, name in cls.__dict__, cls.__dict__.get(name)))
    setattr(cls, name, functools.wraps(fn)(make(fn)))


def _unhook():
    while _HOOKED:
        cls, name, own, old = _HOOKED.pop()
        if own:
            setattr(cls, name, old)
        else:
            delattr(cls, name)


def _plain_timer(key):
    def make(fn):
        def wrapper(self, *a, **kw):
            with _Timed(key):
                return fn(self, *a, **kw)

        return wrapper

    return make


def _by_module(prefix):
    """Timer named by the class of the module the call is about (first argument)."""

    def make(fn):
        def wrapper(self, *a, **kw):
            module = a[0] if a else kw.get("module")
            with _Timed(f"{prefix}:{type(module).__name__}"):
                return fn(self, *a, **kw)

        return wrapper

    return make


def _with_result(key, read):
    """Timer that also keeps `read(result, args, kwargs)` in the clip's spies."""

    def make(fn):
        def wrapper(self, *a, **kw):
            with _Timed(key):
                out = fn(self, *a, **kw)
            try:
                _spy(key, read(out, a, kw))
            except Exception as e:  # noqa: BLE001 - the clip matters more than this record
                _spy(key, f"not read: {type(e).__name__}")
            return out

        return wrapper

    return make


def _make_decode_video(fn):
    def wrapper(self, *a, **kw):
        t0 = time.perf_counter()
        try:  # the latent rows the decode gets (second argument), for the hash
            if "timers" in REQ:
                rows = a[1] if len(a) > 1 else kw["rows"]
                REQ["rows"] = rows.detach().cpu().float().numpy().copy()
        except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
            REQ["rows_error"] = f"{type(e).__name__}: {e}"[:200]
        dt = time.perf_counter() - t0
        _add("driver:latent_copy", dt, dt)
        with _Timed("_decode_video"):
            return fn(self, *a, **kw)

    return wrapper


PLAIN_HOOKS = (
    "encode_prompt",
    "_encode_request_prompt",
    "_prepare_text_encoder",
    "_prepare_vision_tower",
    "_prepare_audio_encoder",
    "_encode_keyframes",
    "_prepare_transformer",
    "_prepare_audio_decoder",
    "_denoise_and_decode",
    "_denoise",
    "_capture_traces",
    "release_traces",
    "_release_denoise_traces",
    "_set_decode_tile_overlap",
    "_decode_audio",
    # task 1717: the parts of the denoise preamble and of the first step that a new reference length may rebuild
    "_device_metadata",
    "_row_indices",
    "_assembly_indices",
    "_output_indices",
    "_adaln_segment",
    "_capture_denoise",
    "_run_forced",
    "_before_denoise",
    "_logical_length",
    "_timestep_rows",
)


def _install_hooks():
    for name in PLAIN_HOOKS:
        _hook(CLS, name, _plain_timer(name))
    _hook(CLS, "_load_resident", _by_module("_load_resident"))
    _hook(CLS, "_load_vae_module", _by_module("_load_vae_module"))
    _hook(CLS, "_decode_video", _make_decode_video)
    _hook(CLS, "_select_bucket", _with_result("_select_bucket", lambda out, a, kw: _plain(out)))
    _hook(CLS, "_first_pass", _with_result("_first_pass", lambda out, a, kw: repr(out)[:200]))
    _hook(CLS, "_step_cache_default", _with_result("_step_cache_default", lambda out, a, kw: repr(out)[:200]))
    _hook(CLS, "_step_cache", _with_result("_step_cache", lambda out, a, kw: out[0] is not None))
    _hook(
        CLS,
        "_set_sol_attention",
        _with_result("_set_sol_attention", lambda out, a, kw: [_plain(x) for x in a[1:4]] + [kw.get("first_stage")]),
    )
    # task 1717: the transformer's own parts; `forward` keeps host seconds and the traced flag of every call
    tx = pm.MiniMaxH3Transformer3DModel
    for name in ("prepare_static_sources", "prepare_modulation", "release_modulation", "release_traces"):
        _hook(tx, name, _plain_timer(f"tx.{name}"))

    def make_forward(fn):
        def wrapper(self, *a, **kw):
            t0 = time.perf_counter()
            try:
                with _Timed("tx.forward"):
                    return fn(self, *a, **kw)
            finally:
                _spy("forward", [round(time.perf_counter() - t0, 4), bool(kw.get("traced"))])

        return wrapper

    _hook(tx, "forward", make_forward)
    # an eviction: what residency does to a loaded module before another one is made resident
    for mode in (rz.Offload, rz.Shard):

        def make(fn, mode=mode):
            def wrapper(self, module, *a, **kw):
                with _Timed(f"evict:{mode.__name__}:{type(module).__name__}"):
                    return fn(self, module, *a, **kw)

            return wrapper

        _hook(mode, "evict", make)


# ---- wrappers on the functions the pipeline module calls by name -------------------------------------------------------

_PM_ORIG = {}


def _install_pm():
    def swap(name, make):
        fn = getattr(pm, name, None)
        if not callable(fn):
            MISSING.append(f"pipeline_minimax_h3.{name}")
            return
        _PM_ORIG[name] = fn
        setattr(pm, name, functools.wraps(fn)(make(fn)))

    def prepare(fn):
        def prepare_references(*a, **kw):
            with _Timed("prepare_references"):
                return fn(*a, **kw)

        return prepare_references

    def encode(fn):
        def encode_references(*a, **kw):
            for key, label in (
                ("encode_clip", "ref_encode:picture"),
                ("encode_video", "ref_encode:video"),
                ("encode_audio", "ref_encode:audio"),
            ):
                if kw.get(key) is not None:
                    kw[key] = _timed_fn(label, kw[key])
            with _Timed("encode_references"):
                out = fn(*a, **kw)
            try:  # the encode fills the references' geometry in
                _spy(
                    "references",
                    [
                        {
                            "kind": getattr(r, "kind", None),
                            "has_audio": bool(getattr(r, "has_audio", False)),
                            "num_audio_latents": getattr(r, "num_audio_latents", None),
                            "num_latent_frames": getattr(r, "num_latent_frames", None),
                        }
                        for r in a[0]
                    ],
                )
            except Exception as e:  # noqa: BLE001
                _spy("references", f"not read: {type(e).__name__}")
            try:  # the packed condition rows: (video rows, audio rows)
                _spy("reference_rows", [None if x is None else list(x.shape) for x in out])
            except Exception as e:  # noqa: BLE001
                _spy("reference_rows", f"not read: {type(e).__name__}")
            return out

        return encode_references

    def draw(fn):
        def draw_request_latents(*a, **kw):
            with _Timed("draw_request_latents"):
                out = fn(*a, **kw)
            if "timers" in REQ and "noise" not in REQ:  # the request's own draw is the first one
                t0 = time.perf_counter()
                try:
                    REQ["noise"] = (out[1].clone(), out[2].clone())
                except Exception as e:  # noqa: BLE001 - the clip matters more than the copy
                    REQ["noise"] = None
                    REQ["noise_error"] = f"{type(e).__name__}: {e}"[:200]
                dt = time.perf_counter() - t0
                _add("driver:noise_copy", dt, dt)
            return out

        return draw_request_latents

    def layout(fn):
        def build_ref2va_packed_sequence(*a, **kw):
            with _Timed("build_ref2va_packed_sequence"):
                out = fn(*a, **kw)
            _spy(
                "layout",
                {
                    k: _plain(getattr(out, k, None))
                    for k in ("sequence_length", "num_condition_audio_rows", "num_condition_video_rows")
                },
            )
            return out

        return build_ref2va_packed_sequence

    swap("prepare_references", prepare)
    swap("encode_references", encode)
    swap("draw_request_latents", draw)
    swap("build_ref2va_packed_sequence", layout)


def _uninstall_pm():
    while _PM_ORIG:
        name, fn = _PM_ORIG.popitem()
        setattr(pm, name, fn)


# ---- the resumable leaf writer (task 1588's, from drive_flash1686.py; only with T1707_BUILD=1) -----------------------
# A leaf that is missing is converted and written here instead of refused. Each tensor goes to <leaf>.t1588-staging
# by a rename, a tensor already there is kept, and the write stops before the job's deadline, so the job ends by
# itself; the next job converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
_PUBLISH_TREE = cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("T1707 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"event": "leaf_built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1)}
        _row(rec)
        logger.info(f"T1707 build {rec}")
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
                "event": "build_stopped",
                "leaf": str(cache_dir),
                "tensors": len(params),
                "had": had,
                "wrote": wrote,
                "gb": round(size / 1e9, 2),
                "seconds": round(time.time() - t0, 1),
            }
            _row(rec)
            logger.info(f"T1707 build {rec}")
            raise KeyboardInterrupt(
                f"T1707 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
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
        "event": "leaf_built",
        "leaf": str(cache_dir),
        "tensors": len(params),
        "had": had,
        "wrote": wrote,
        "gb": round(size / 1e9, 2),
        "seconds": round(time.time() - t0, 1),
    }
    _row(rec)
    logger.info(f"T1707 build {rec}")


# ---- the load guard (drive_flash1686.py's, with drive1663.py's miss rule) ----------------------------------------------

_orig_load_model = cache.load_model


def _load_model(tt_model, *args, **kw):
    sub = kw.get("subfolder", "")
    entry = {"subfolder": sub, "cache": "not watched", "in_clip": "timers" in REQ}
    get0 = kw.get("get_torch_state_dict")
    if sub.startswith(("transformer", "text_encoder")) and get0 is not None and not tt_model.is_loaded():
        entry["cache"] = "hit"

        def getter():  # the tree asks for the PyTorch weights only when the leaf is missing
            entry["cache"] = "miss"
            if not BUILD:
                raise RuntimeError(
                    f"T1707 no converted leaf for '{sub}': this job converts and writes nothing large; "
                    "send the job with `build` first"
                )
            logger.info(f"T1707 build: no leaf for '{sub}', converting ({_left():.0f} s left)")
            return get0()

        kw = kw | {"get_torch_state_dict": getter}
    t0 = time.perf_counter()
    try:
        with _Timed("load_model:" + re.sub(r"_resident.*", "", sub)):
            out = _orig_load_model(tt_model, *args, **kw)
    finally:
        entry["seconds"] = round(time.perf_counter() - t0, 2)
        LOADS.append(entry)
        logger.info(f"T1707 load '{sub}': {entry['seconds']} s, {entry['cache']} ({_left():.0f} s left)")
    if BUILD and entry["cache"] == "miss" and entry["in_clip"]:
        raise KeyboardInterrupt(
            f"T1707 build: '{sub}' was converted and written inside a clip: nothing more is rendered, "
            "the next job loads it as a cache hit"
        )
    return out


# ---- the pipeline's own log lines of the clip in flight ----------------------------------------------------------------

KEEP_FIRST = (
    "reference prepare",
    "prepare_references",
    "packed sequence",
    "adaLN tables",
    "denoise breakdown",
    "denoise preamble",
    "program cache miss",
    "ref2va ",
)
KEEP_MORE = (
    "trace",
    "step cache",
    "low-res",
    "sampler:",
    "presentation tokens",
    "prompt encode",
    "audio decode",
    "text-only prompt",
    "loading cache at",
    "Cache does not exist",
    "Writing cache to",
    "tile overlap",
    "evict",
    "Sol",
    "bucket",
)


def _sink(message):
    lines, kept, t0 = REQ.get("log"), REQ.get("log_kept"), REQ.get("t0")
    if lines is None or kept is None or t0 is None:
        return  # no clip in flight
    text = message.record["message"]
    if text.startswith("T1707"):
        return
    first = any(k in text for k in KEEP_FIRST)
    if not first and not any(k in text for k in KEEP_MORE):
        return
    if kept[first] >= (80 if first else 100):
        kept["dropped"] += 1
        return
    kept[first] += 1
    lines.append(f"{time.perf_counter() - t0:.2f} {text}".replace("\n", " ")[:380])


# ---- the clips ---------------------------------------------------------------------------------------------------------


def cover(img, w, h):
    """drive1663.py's crop: scale to cover w x h, cut the middle."""
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def _programs(mesh_device):
    try:
        return int(mesh_device.num_program_cache_entries())
    except Exception:  # noqa: BLE001
        return None


def _events_read(events):
    """Sections (seconds by name), their marks, and the seconds of each denoise step: a step's time runs from the
    step before it, the first one from the start of its denoising section."""
    sections, marks, open_at = {}, [], {}
    steps, sigmas, totals, last, tail = [], [], [], None, 0.0
    for t, kind, name, step, total, sigma in events:
        if kind == "SectionStart":
            open_at[name] = t
            if name == "denoising":
                last = t
        elif kind == "SectionEnd":
            t0 = open_at.pop(name, None)
            if t0 is not None:
                sections[name] = sections.get(name, 0.0) + (t - t0)
                marks.append([name, round(t0, 3), round(t, 3)])
            if name == "denoising" and last is not None and steps:
                tail += t - last
        elif kind == "DenoiseStep":
            steps.append(round(t - (last if last is not None else 0.0), 3))
            sigmas.append(sigma)
            totals.append(total)
            last = t
    return {k: round(v, 3) for k, v in sections.items()}, marks, steps, sigmas, totals, round(tail, 3)


def _settings(pipeline, spies):
    def read(f):
        try:
            return _plain(f())
        except Exception as e:  # noqa: BLE001
            return f"not read: {type(e).__name__}"

    schedule = getattr(pipeline, "_sol_schedule", "(no such attribute)")
    return {
        **{k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
        "pipeline": type(pipeline).__name__,
        "dit_weight_mode": read(lambda: pipeline._dit_weight_mode()),
        # the attention of the clip's last forward: _sol_schedule is None when the tree ran dense attention
        "attention": "dense" if schedule is None else "not read" if isinstance(schedule, str) else "sol",
        "sol_schedule": repr(schedule)[:300],
        "sol_preset": read(lambda: pipeline._sol_preset()),
        "set_sol_attention": spies.get("_set_sol_attention"),  # per call: rung, logical rows, sink rows, first stage
        "first_pass": spies.get("_first_pass"),  # the low-res first stage the tree chose, or why none
        "step_cache_default": spies.get("_step_cache_default"),
        "step_cache_on": spies.get("_step_cache"),  # per call: a step cache object was made
        "decode_tile_overlap": read(lambda: pipeline._vae.decode_tile_overlap),
        "num_inference_steps": FORWARDS + 1,
        "buckets": spies.get("_select_bucket"),
        "audio_decode": "eager, set by the driver (T1707_AUDIO_EAGER=1)" if AUDIO_EAGER else "tree default",
        "switches": _switches(),
    }


def _serve_ladder(pipeline):
    """The rung rule of the serving project's worker (ltx-server ltx_server/worker.py h3_dense_ladder, its tree at
    0ea3c1e4, read 12-12): a rung every H3_BUCKET_STEP rows (2048) up to min(131072, the top rung), on a bucketed,
    untraced pipeline that is not on dynamic length. Returns what it did, for the record."""
    ladder = getattr(pipeline, "bucket_ladder", None)
    sp = getattr(pipeline, "sp_factor", None)
    step = int(os.environ.get("H3_BUCKET_STEP") or 2048)
    facts = {k: getattr(pipeline, k, None) for k in ("trace_denoise", "bucket_denoise", "dynamic_length")}
    if (
        step <= 0
        or not ladder
        or not isinstance(sp, int)
        or facts["trace_denoise"]
        or not facts["bucket_denoise"]
        or facts["dynamic_length"]
        or step % (sp * 32)
    ):
        msg = f"h3 bucket ladder: NOT added, as serving's rule skips it (step {step}, sp {sp}, {facts})"
    else:
        top = min(131072, ladder[-1])
        extra = set(range(step * -(-ladder[0] // step), top + 1, step)) - set(ladder)
        if extra:
            pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
        msg = (
            f"h3 bucket ladder: {len(pipeline.bucket_ladder)} rungs ({len(extra)} added, every {step} rows up to {top})"
        )
    print("T1707 load " + msg, flush=True)
    return msg


def _warm_rungs(pipeline, mesh_device, pics, prompt):
    """Cut 3: bind the rungs T1717_WARM names, each with its arm's request, through the tree's warmup(rungs=...)."""
    rec = {"event": "warm_rungs", "asked": {str(r): a for r, a in WARM.items()}, "ran": False, "tree": SHA}
    if "rungs" not in inspect.signature(pipeline.warmup).parameters:
        rec["why_not"] = "this tree's warmup has no rungs argument"
    else:
        requests = {}
        for rung, arm in WARM.items():
            refs = [MiniMaxH3Reference(image=pics[0], anchor="first"), MiniMaxH3Reference(image=pics[1], anchor="last")]
            if arm in AUDIO_FILES:
                wave_, rate, _ = _read_audio(AUDIO_FILES[arm])
                refs.insert(0 if XFILE else len(refs), MiniMaxH3Reference(audio=wave_, sample_rate=rate))
            requests[rung] = dict(references=refs, num_frames=FRAMES, height=HEIGHT, width=WIDTH)
        host0, programs0 = _host(), _programs(mesh_device)
        REQ.clear()
        REQ.update(timers={}, spies={}, log=[], log_kept={True: 0, False: 0, "dropped": 0}, t0=time.perf_counter())
        try:
            pipeline.warmup(prompt=prompt, rungs=tuple(requests), rung_requests=requests)
            rec["s"] = round(time.perf_counter() - REQ["t0"], 3)
            rec["timers"] = {k: {"s": round(v["s"], 3), "n": v["n"]} for k, v in sorted(REQ["timers"].items())}
        finally:
            REQ.clear()
        rec.update(ran=True, host_before=host0, host=_host(), programs_before=programs0)
        rec.update(programs=_programs(mesh_device), buckets=sorted(getattr(pipeline, "_buckets", {})))
    _row(rec)
    logger.info(f"T1717 warm rungs ({_left():.0f} s left): {json.dumps(rec, default=str)}")


def _evictable(pipeline):
    """True while a module of the residency table lists the audio encoder among those it evicts (None: not readable)."""
    try:
        enc = getattr(pipeline, "_audio_encoder", None)
        return None if enc is None else any(enc in (e.evicts or ()) for e in pipeline.residency._entries.values())
    except Exception:
        return None


def _kept_sound(pipeline):
    """Latent counts of the soundtracks whose encoded rows the pipeline keeps (pictures keep a shape tuple)."""
    kept = getattr(pipeline, "_reference_rows", None) or {}
    return sorted(v[1] for v in kept.values() if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], int))


def _forget_sound(pipeline):
    kept = getattr(pipeline, "_reference_rows", None) or {}
    keys = [k for k, v in kept.items() if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], int)]
    for k in keys:
        del kept[k]
    return len(keys)


def _round_trip(pipeline, arm, clip_latents):
    """The reference recording after the tree's own sound encode and decode (anchor S_rt of the rule): the kept rows
    of this voice, padded with zero rows to a clip's length so the decode has the shape of a clip's, then cut."""
    dst = OUT / "rt" / f"{arm}.npy"
    if dst.exists() or arm not in AUDIO_INFO or not AUDIO_INFO[arm].get("latents"):
        return
    n = AUDIO_INFO[arm]["latents"]
    t0 = time.perf_counter()
    try:
        kept = pipeline._reference_rows
        hit = [
            v[0] for v in kept.values() if isinstance(v, tuple) and len(v) == 2 and isinstance(v[1], int) and v[1] == n
        ]
        assert len(hit) == 1, f"{len(hit)} kept soundtracks of {n} latents"
        rows = hit[0].float()
        ch = rows.shape[-1]
        assert rows.shape[0] == 2 * n and n <= clip_latents, f"rows {tuple(rows.shape)}, clip {clip_latents}"
        full = torch.zeros(2, clip_latents, ch)
        full[:, :n] = rows.reshape(2, n, ch)
        wave = pipeline._decode_audio(pipeline._prepare_audio_decoder(), full.reshape(-1, ch), clip_latents)
        w = np.ascontiguousarray(wave.detach().float().cpu().numpy())
        w = w.reshape(-1, w.shape[-1])[:, : n * AUDIO_HOP]
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.parent / f".{arm}.tmp.npy"
        np.save(tmp, w)
        os.replace(tmp, dst)
        _row(
            {
                "event": "round_trip",
                "arm": arm,
                "latents": n,
                "shape": list(w.shape),
                "file": f"rt/{arm}.npy",
                "s": round(time.perf_counter() - t0, 3),
            }
        )
    except Exception as e:  # noqa: BLE001 - an anchor, never worth a clip
        _row({"event": "round_trip_failed", "arm": arm, "error": f"{type(e).__name__}: {e}"[:400]})
        logger.warning(f"T1707 warn: round trip of {arm} failed: {type(e).__name__}: {e}")


def _clip(pipeline, mesh_device, c, pics, prompt, state):
    arm, seed, name = c["arm"], c["seed"], c["name"]
    wall0 = time.perf_counter()
    refs, audio, decode_s = None, None, 0.0
    forgot = _forget_sound(pipeline) if c.get("forget") else 0
    if c.get("new_prompt"):  # task 1761: a prompt this process has not seen
        prompt = prompt.rstrip() + f" Take {c['idx'] + 1}."
    kept_before = _kept_sound(pipeline)
    if MODE == "ref":
        refs = [MiniMaxH3Reference(image=pics[0], anchor="first"), MiniMaxH3Reference(image=pics[1], anchor="last")]
        if arm in AUDIO_FILES:
            t0 = time.perf_counter()
            wave_, rate, how = _read_audio(AUDIO_FILES[arm])  # read again for each clip, as a request would
            decode_s = time.perf_counter() - t0
            audio = {
                "file": str(AUDIO_FILES[arm]),
                "seconds": round(wave_.shape[-1] / rate, 3),
                "sample_rate": rate,
                "channels": int(wave_.shape[0]),
                "reader": how,
            }
            refs.insert(0 if XFILE else len(refs), MiniMaxH3Reference(audio=wave_, sample_rate=rate))
        if arm == "vid":  # decoded again for each clip, as a request would
            t0 = time.perf_counter()
            ref_, audio = _video_ref()
            decode_s = time.perf_counter() - t0
            refs.append(ref_)
    events = []
    host0, programs0 = _host(), _programs(mesh_device)
    REQ.clear()
    REQ.update(timers={}, spies={}, log=[], log_kept={True: 0, False: 0, "dropped": 0}, t0=time.perf_counter())
    t_start, t = time.time(), REQ["t0"]

    def on_event(ev):  # kept in memory: nothing is written while the clip runs
        now = time.perf_counter() - t
        sigma = getattr(ev, "sigma", None)
        try:
            sigma = None if sigma is None else float(sigma)
        except Exception:  # noqa: BLE001
            sigma = None
        events.append(
            (
                now,
                type(ev).__name__,
                getattr(ev, "name", None),
                getattr(ev, "step", None),
                getattr(ev, "total", None),
                sigma,
            )
        )

    kw = dict(seed=seed, on_event=on_event, num_inference_steps=FORWARDS + 1, num_frames=FRAMES)
    kw.update(height=HEIGHT, width=WIDTH)
    logger.info(f"T1707 clip {name} starts: arm {arm}, seed {seed}, {_left():.0f} s left")
    try:
        if arm == "t2":  # task 1735: text only (no pictures), to make a start picture of a new scene
            out = pipeline(prompt, **kw)
        elif MODE == "fl":
            out = pipeline(prompt, image=pics[0], last_image=pics[1], **kw)
        else:
            out = pipeline(prompt, references=refs, **kw)
        total_s = time.perf_counter() - t
        t1 = time.perf_counter()
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        video = np.ascontiguousarray(video)
        video_result_s = time.perf_counter() - t1
    finally:
        timers, spies, lines = REQ.get("timers", {}), REQ.get("spies", {}), REQ.get("log", [])
        dropped, noise, rows = REQ.get("log_kept", {}).get("dropped", 0), REQ.get("noise"), REQ.get("rows")
        errors = {k: REQ[k] for k in ("noise_error", "rows_error") if k in REQ}
        REQ.clear()
    host1, programs1 = _host(), _programs(mesh_device)
    sections, marks, steps, sigmas, totals, tail = _events_read(events)
    seq = getattr(pipeline, "last_seq_len", None)
    layout = (spies.get("layout") or [{}])[-1]
    wave = out.audio[0] if out.audio is not None else None
    if wave is None:
        w = np.zeros((0,), dtype=np.float32)
    else:
        w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    noise_sha = {}
    if noise:
        for part, x in (("video", noise[0]), ("audio", noise[1])):
            noise_sha[part] = hashlib.sha256(np.ascontiguousarray(x.float().numpy()).tobytes()).hexdigest()
    rec = {
        "token": c["token"],
        "name": name,
        "arm": arm,
        "seed": seed,
        "warm_up": c["warm_up"],
        "idx": c["idx"],
        "tree": SHA,
        "t_start": round(t_start, 3),
        "first_in_process": state["rendered"] == 0,
        "first_of_arm": arm not in state["arms"],
        "voice_new": (AUDIO_INFO[arm]["latents"] not in kept_before) if arm in AUDIO_FILES else None,
        "kept_sound_before": kept_before,
        "kept_sound_after": _kept_sound(pipeline),
        "forgot_sound": forgot,
        "new_prompt": bool(c.get("new_prompt")),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
        "prompt_chars": len(prompt),
        "keep_audio_encoder": _plain(getattr(pipeline, "keep_audio_encoder", None)),
        "keep_arm": KEEP,
        "audio_encoder_kept": _plain(getattr(pipeline, "_audio_encoder_kept", None)),
        "total_s": round(total_s, 3),  # the pipeline call alone
        "video_result_s": round(video_result_s, 3),  # waiting for frames the call handed back unfinished, if any
        "ref_audio_decode_s": round(decode_s, 3),  # reading the reference file on the host, before the call
        "request_s": round(decode_s + total_s + video_result_s, 3),
        "sections": sections,
        "section_marks": marks,
        "untracked_s": round(total_s - sum(sections.values()), 3),  # inside the call, outside every section
        "steps_s": steps,
        "step_totals": totals,
        "sigmas": sigmas,
        "denoise_tail_s": tail,  # from the last step's event to the end of its denoising section
        "timers": {
            k: {"s": round(v["s"], 3), "own": round(v["own"], 3), "n": v["n"]} for k, v in sorted(timers.items())
        },
        "log": lines,
        "log_dropped": dropped,
        "seq_len": {"padded": _plain(getattr(seq, "padded", None)), "logical": _plain(getattr(seq, "logical", None))},
        "layout": layout,
        "ref_audio_rows": layout.get("num_condition_audio_rows") if MODE == "ref" else 0,
        "forward_calls": spies.get("forward"),  # task 1717: per transformer call, host seconds and traced
        "references": (spies.get("references") or [None])[-1],
        "reference_rows": (spies.get("reference_rows") or [None])[-1],
        "program_cache_misses": _plain(getattr(pipeline, "last_program_cache_misses", None)),
        "prog_cache_before": programs0,
        "prog_cache_after": programs1,
        "load1_start": host0["load1"],
        "load1_end": host1["load1"],
        "mem_available_mb_start": host0["mem_available_mb"],
        "mem_available_mb_end": host1["mem_available_mb"],
        "ref_audio_file": audio["file"] if audio else None,
        "ref_audio_s": audio["seconds"] if audio else None,
        "ref_audio": audio,
        "request": {"num_frames": FRAMES, "height": HEIGHT, "width": WIDTH, "num_inference_steps": FORWARDS + 1},
        "pictures": "image=, last_image=" if MODE == "fl" else "references anchored first and last",
        "noise_sha256": noise_sha,
        "frames_shape": list(video.shape),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "audio_shape": list(w.shape),
        "audio_sha256": hashlib.sha256(w.tobytes()).hexdigest() if wave is not None else None,
        "latent_sha256": hashlib.sha256(rows.tobytes()).hexdigest()[:16] if rows is not None else None,
        "latent_shape": list(rows.shape) if rows is not None else None,
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "decode_profile": {
            k: round(float(v), 4)
            for k, v in (getattr(pipeline._vae, "last_decode_profile", None) or {}).items()
            if isinstance(v, (int, float))
        },
        "settings": _settings(pipeline, spies),
        **errors,
    }
    # the export (mp4 mux by the tree's exporter), once per clip; a timed clip keeps its file
    clips = OUT / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    tmp = clips / f".{name}.tmp.mp4"
    t1 = time.perf_counter()
    try:
        sound = Audio(waveform=wave, sampling_rate=out.sampling_rate) if wave is not None else None
        export_video_audio_yuv(video, str(tmp), fps=out.fps, audio=sound)
        rec["export_s"] = round(time.perf_counter() - t1, 3)
        rec["timers"]["export"] = {"s": rec["export_s"], "own": rec["export_s"], "n": 1}
        if c["warm_up"]:
            tmp.unlink(missing_ok=True)
            rec["mp4"] = None
        else:
            os.replace(tmp, clips / f"{name}.mp4")
            rec["mp4"] = f"clips/{name}.mp4"
    except Exception as e:  # noqa: BLE001 - the clip's row is worth more than its mp4
        rec["export_s"], rec["mp4"], rec["export_error"] = None, None, f"{type(e).__name__}: {e}"[:300]
        logger.warning(f"T1707 warn: export of {name} failed: {rec['export_error']}")
    if RAW and not c["warm_up"]:  # task 1785: the frames as the pipeline returned them, for the luma reads
        (OUT / "raw" / name).mkdir(parents=True, exist_ok=True)
        np.asarray(video).tofile(OUT / "raw" / name / "frames.yuv")
    if not c["warm_up"] and w.size:  # the sound as the pipeline returned it: what the measures read
        (OUT / "wav").mkdir(parents=True, exist_ok=True)
        tmpw = OUT / "wav" / f".{name}.tmp.npy"
        np.save(tmpw, w)
        os.replace(tmpw, OUT / "wav" / f"{name}.npy")
        rec["wav"] = f"wav/{name}.npy"
    rec["wall_s"] = round(time.perf_counter() - wall0, 3)  # with the hashes and the export
    _row(rec)
    short = {k: rec[k] for k in ("total_s", "sections", "untracked_s", "steps_s", "export_s", "seq_len", "ref_audio_s")}
    logger.info(f"T1707 clip {name} done: {json.dumps(short)} ({_left():.0f} s left)")
    state["rendered"] += 1
    state["arms"].add(arm)
    state["longest"] = max(state["longest"], rec["wall_s"])
    if os.environ.get("T1744_RT") == "1" and arm in ("va", "vb") and w.size:
        _round_trip(pipeline, arm, w.shape[-1] // AUDIO_HOP)


def _run_plan(mesh_device):
    kind = KINDS[MODE]
    prompt = PROMPT_FILE.read_text().split("Generated video:", 1)[-1].strip()
    pics = [cover(Image.open(p).convert("RGB"), WIDTH, HEIGHT) for p in (FIRST, LAST)]
    state = {"rendered": 0, "arms": set(), "longest": 0.0}
    sink = logger.add(_sink, level="DEBUG", format="{message}")
    _install_hooks()
    _install_pm()
    cache.load_model = _load_model  # stays for the whole run: residency loads a module at its use
    if BUILD:
        assert callable(_PUBLISH_TREE) and _orig_load_model.__module__ == cache.__name__
        cache._publish_cache = _publish_resumable
    try:
        host0, t0 = _host(), time.perf_counter()
        # task 1735, 23:05 PST 12-12: on the class before the build, because the residency table is filled in
        # __init__; job 712 set it on the built pipeline, which changes nothing (every new voice reloaded the encoder).
        if KEEP != "default":  # task 1744: arm A is the tree's default, arm B is off
            CLS.keep_audio_encoder = KEEP == "on"
        pipeline = CLS.create_pipeline(
            mesh_device=mesh_device,
            weights_dir=weights_dir(*kind["parts"]),
            task=kind["task"],
            vae_output_type="yuv420",
            warmup=False,
            **(
                {}
                if XFILE
                else dict(lora_path=str(ADAPTER), lora_strength=1.0, dit_fsdp=False)
                if MODEL == "lx"
                else dict(
                    lora_path=str(ADAPTER),
                    lora_strength=1.0,
                    video_shift=12.0,
                    audio_shift=3.0,
                    dit_fsdp=MODE == "ref",
                )
            ),
        )
        create_s = time.perf_counter() - t0
        if MODEL == "hf":
            assert pipeline.hyperflow is not None, "the adapter was not taken as HyperFlow"
        if AUDIO_EAGER:  # drive1663.py's setting, only when the job asks for it
            pipeline._warming_audio_trace, pipeline.trace_audio = True, False
        shifts = (getattr(pipeline, "video_shift", None), getattr(pipeline, "audio_shift", None))
        setup = {
            "event": "model_load",
            "create_s": round(create_s, 3),
            "warm_up": "warmup=False: no warm-up at the load; the plan's w clips are the warm-up",
            "timers": {
                k: {"s": round(v["s"], 3), "own": round(v["own"], 3), "n": v["n"]}
                for k, v in sorted(LOAD_TIMERS.items())
            },
            "loads": list(LOADS),
            "missing_hooks": list(MISSING),
            "build": BUILD,
            "tree": SHA,
            "adapter": None if XFILE else str(ADAPTER),
            "transformer_file": XFILE or None,
            "forwards": FORWARDS,
            "pipeline": type(pipeline).__name__,
            "dit_weight_mode": _plain(getattr(pipeline, "_dit_weight_mode", lambda: "(no such method)")()),
            "attrs": {k: _plain(getattr(pipeline, k, "(no such attribute)")) for k in ATTRS},
            "shifts": _plain(shifts),
            "shifts_expected": list(kind["shifts"]),
            "shifts_ok": bool(XFILE) or tuple(shifts) == tuple(kind["shifts"]),
            "audio_eager": AUDIO_EAGER,
            "keep_audio_encoder": _plain(getattr(pipeline, "keep_audio_encoder", None)),
            "keep_arm": KEEP,
            "audio_encoder_kept": _plain(getattr(pipeline, "_audio_encoder_kept", None)),
            "audio_encoder_evictable": _evictable(pipeline),
            "audio_sampling_rate": _plain(getattr(pipeline, "audio_sampling_rate", None)),
            "audio_files": AUDIO_INFO,
            "torchaudio": TORCHAUDIO,
            "plan": [c["name"] for c in PLAN],
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16],
            "prompt_chars": len(prompt),
            "pictures": {
                "first": str(FIRST),
                "last": str(LAST),
                "crop": f"cover to {WIDTH}x{HEIGHT} (drive1663.py's), the same pictures in both modes",
            },
            "switches": _switches(),
            "host_before": host0,
            "host": _host(),
            "programs": _programs(mesh_device),
        }
        _row(setup)
        logger.info(
            f"T1707 loaded in {setup['create_s']} s ({_left():.0f} s left): "
            f"{json.dumps({k: v for k, v in setup.items() if k not in ('switches', 'timers')}, default=str)}"
        )
        assert pipeline.task == kind["task"], f"the pipeline's task is {pipeline.task}"
        if not setup["shifts_ok"]:
            logger.warning(f"T1707 warn: shifts {shifts} are not the expected {kind['shifts']}")
        built = [x["subfolder"] for x in LOADS if x["cache"] == "miss"]
        if built:
            raise OutOfTime(f"build: {built} converted and written at the load; nothing rendered; send the job again")
        rate = getattr(pipeline, "audio_sampling_rate", None)
        odd = [a for a, i in AUDIO_INFO.items() if i["sample_rate"] != rate]
        if odd and not TORCHAUDIO:
            raise RuntimeError(
                f"T1707 refused: {odd} are not at {rate} Hz and torchaudio (the tree's resampler) is missing"
            )
        if SERVE:
            _row({"event": "ladder", "msg": _serve_ladder(pipeline), "ladder": list(pipeline.bucket_ladder)})
        rung = int(os.environ.get("T1755_RUNG") or 0)  # task 1755, order 5224: one more rung on this route's ladder
        if rung:
            assert rung % (pipeline.sp_factor * 32) == 0, rung
            pipeline.bucket_ladder = tuple(sorted(set(pipeline.bucket_ladder) | {rung}))
            _row({"event": "rung_added", "rung": rung, "ladder": list(pipeline.bucket_ladder)})
        if WARM:
            _warm_rungs(pipeline, mesh_device, pics, prompt)
        for c in PLAN:
            if not c["warm_up"] and all(
                (OUT / d / f"{c['name']}.{e}").exists() for d, e in (("clips", "mp4"), ("wav", "npy"))
            ):
                _row({"event": "clip_kept", "name": c["name"], "msg": "an earlier job of this label rendered it"})
                continue
            why = _STOP["why"] or ("the stop file" if STOP_FILE.exists() else None)
            if why:
                raise OutOfTime(f"{c['name']}: stop asked ({why}), no new clip")
            need = max(60.0, 1.5 * state["longest"])
            if _left() < need:
                raise OutOfTime(
                    f"{c['name']}: {_left():.0f} s left, a clip needs {need:.0f} s; {state['rendered']} of {len(PLAN)} clips done"
                )
            try:
                _clip(pipeline, mesh_device, c, pics, prompt, state)
            except (OutOfTime, KeyboardInterrupt):
                raise
            except Exception as e:
                _row(
                    {
                        "event": "clip_failed",
                        "token": c["token"],
                        "name": c["name"],
                        "idx": c["idx"],
                        "error": f"{type(e).__name__}: {e}"[:600],
                    }
                )
                raise
    finally:
        REQ.clear()
        cache.load_model = _orig_load_model
        cache._publish_cache = _PUBLISH_TREE
        _uninstall_pm()
        _unhook()
        logger.remove(sink)
    (OUT / "done").write_text(f"the whole plan ran: {[c['name'] for c in PLAN]}\n")


def _end(status, reason):
    try:
        _row({"event": "end", "status": status, "reason": reason[:600], "loads": len(LOADS), "host": _host()})
    except Exception as e:  # noqa: BLE001 - the end line must not hide what ended the job
        logger.warning(f"T1707 end row not written: {type(e).__name__}: {e}")


@pytest.fixture(autouse=True)
def _stop_gate():
    # set up before mesh_device (autouse fixtures come first in a scope): a stop that is already there ends the job
    # before the device open
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] if STOP_FILE.exists() else None)
    if why:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "stopped").write_text(f"stop before the device open: {why}\n")
        logger.warning(f"T1707 stopped before the device open: {why}")
        _end("stopped", f"stop before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("T1707 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1707(mesh_device):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "stopped").unlink(missing_ok=True)
    (OUT / "done").unlink(missing_ok=True)
    logger.info("T1707 body: the device is open")
    status, reason = "done", ""
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"] is not None:
                raise KeyboardInterrupt(f"{_STOP['why']} before the test body")
            _run_plan(mesh_device)
        except (OutOfTime, KeyboardInterrupt) as e:
            _STOP["armed"] = False
            status, reason = "stopped", f"{type(e).__name__}: {e}"
            (OUT / "stopped").write_text(f"{reason}\n")
            logger.warning(f"T1707 stopped: {reason}")
        except Exception as e:
            _STOP["armed"] = False
            _end("failed", f"{type(e).__name__}: {e}")
            raise
        finally:
            _STOP["armed"] = False
    except KeyboardInterrupt as e:  # a second raise that came in before the first one's disarm
        _STOP["armed"] = False
        status, reason = "stopped", f"KeyboardInterrupt (second raise): {e}"
        (OUT / "stopped").write_text(f"KeyboardInterrupt: {e}\n")
        logger.warning(f"T1707 stopped: {reason}")
    _end(status, reason)
    if _STOP["at"]:
        logger.info(f"T1707 stop raised {len(_STOP['at'])} time(s), at: {' | '.join(_STOP['at'])}")
    logger.info("T1707 body ends: the fixture closes the device")


# READY1707
