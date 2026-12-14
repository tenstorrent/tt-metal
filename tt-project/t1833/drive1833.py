# READYA1783
"""Task #1783: tt-project/t1777/drive1777.py (task 1777's driver of ErosMax stream clips, proven on yyz2-d30u08) with
a voice reference, for 10 s (243 frames) 1344x768 clips with start + last picture on a lane galaxy (job1783.sh), tree
264031bf5552. A plain token gives the request of drive1777.py (image=, last_image=, the same request keys).
Changed against drive1777.py, nothing else:
  one model load per process, and a label holds several processes (a line of the job's procs file each):
    A1783_PROC its name, A1783_TASK the pipeline task (t2va; ref2va for a plan of voice tokens, built with the parts of
    tt-project/t1760/tmp/drive1756.py:110-116, 1189-1196), A1783_MODEL the file (v1t = ErosMax, clips em-*; card = the
    card's ref2va file, clips ec-*). done and stopped are done-<process> and stopped-<process>;
  a token's voice field (-va the man's recording, -vb the woman's; the files A1783_VA and A1783_VB) makes the clip a
    reference job as drive1756.py builds it (995-1008, 1042): the sound first, then the first and the last picture
    as anchored references. A plan that mixes plain and voice tokens is refused (plan_clips);
  every row also gets <clip>.wav: the generated sound, 16-bit PCM, the samples the mp4's track is encoded from;
  record fields proc, task, voice, ref_audio, sound_forwards, load1_end, audio_peak, stages.reference_*_s;
  `python drive1783.py [procs file]` checks a plan on the CPU and prints each clip's request keys (nothing opened).
Jobs 5 and 6 (order of 15:10 PST 12-13, tree 3eac3ce13fc9: the refine pass of a request with a reference soundtrack
returns its own sound): case wom (the woman scene, voice B); the served file in one pass with a voice at 6 and 8
forwards; and a voice clip of two passes also gets <clip>-p1.wav, the first pass's sound of the same clip (the rows
that went into _denoise_refine, decoded after the timed call with the request's own decoder), with the record fields
sound_differs_from_first_pass, p1_wav, p1_decode_s, p1_peak, p1_over_1.
Made from tt-project/t1460/drive_t1460.py (the proven ErosMax driver of these recipes: tokens, request keys, hooks,
log capture, the refused weight conversion) with the results layout and the stop path of t1712/drive1712.py.

A plan token is <case><s|fl|t>-<seconds>-f<forwards>[r<full forwards>]-<eu|2p>[-x<tag>][-v<a|b>]-s<seed>[-w]:
  shape s = start picture alone, fl = start + last picture (the stream clip), t = text alone
  arm eu  = one pass at full size (no sampler key is sent, as serving: the tree's default, Euler)
  arm 2p  = serving's TWO_PASS_ENV (LCM small forwards at 2/3 size, learned latent upscale) with the token's r<n> full
            refine forwards: 2 on every recipe here
  -x<tag> = more request keys from the table EXTRA (two passes, plain only); the tag is part of the clip name
  -v<a|b> = the voice reference of the clip, see above; part of the clip name
  -w      = the warm-up clip of its shape (no frames kept; rendered again in every process that still has rows of
            its shape to make). A row is never the first clip of its shape in a process. The two voices are one
            shape: a -vb row may follow a -va warm-up (first_of_voice_in_process says so in its record).
Only the recipes of RECIPES run. The request keys of a plain clip are what serving's request_env
sends for that job (ltx_server/h3.py:688-730 at abca0e78c1cc), see served_env; MINIMAX_H3_PROMPT_REUSE=0 is ours
(every clip pays its prompt encode, as in the records these rows are set beside; serving sends no such key).
A1783_BUILD=1: a transformer weight leaf that is missing is converted and written by the resumable writer of
tt-project/t1735/drive1735e.py instead of refused; such a job renders nothing and the next one loads the leaf.

Output, under A1783_ROOT (the lane's t1783/out/<label>/, one folder for all processes of the label), names as
drive1712.py:
  results.jsonl        one row per clip (warm-ups too, warm_up_clip true); a row clip in it with its frames is skipped
  frames/<clip>.yuv    lossless yuv420p frames (rows only), frames/<clip>.audio.npy
  <clip>.mp4 (with its sound), <clip>.wav, <clip>.json (written last; the json also holds the kept log lines),
  setup.jsonl, progress.jsonl
  done-<process> (every row kept; it holds the plan) or stopped-<process> (why the process ended early; the same
  job line run again resumes)
Stage split per clip: call_s (the device seconds: the pipeline call), stages{prompt_encode_s, picture_encode_s,
denoise_span_s, forward_s[], lowres_forward_s[], refine_forward_s[], upscale_s, between_forwards_s, vae_decode_s,
audio_decode_s, rest_s}, step_s[] (DenoiseStep event to event), sections_s, marks. On a voice clip picture_encode_s
(the pipeline's vae_encode section) also holds the encode of the reference sound; stages.reference_encode_s and
stages.reference_prepare_s are the pipeline's own log lines (the prepare lies in rest_s).
"""
import _thread
import faulthandler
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
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference, decode_reference_audio
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

ROOT = Path(os.environ["A1783_ROOT"])
DEADLINE = float(os.environ["A1783_DEADLINE"])
LABEL = os.environ.get("A1783_LABEL", "")
JOB = os.environ.get("A1783_JOB", "")
PROC = os.environ.get("A1783_PROC") or "p"  # the process of the job's procs file: a label holds several
TASK = os.environ.get("A1783_TASK") or "t2va"  # the pipeline task of this process: t2va, or ref2va for voice tokens
PLAN = [t for t in os.environ.get("A1783_PLAN", "").split(",") if t]
KMARK = Path(os.environ.get("A1783_KMARK") or (ROOT / "kernel-shapes"))  # shapes whose kernels are on disk


# t1824: with the key, the key's own clip stands for the warm-up token of a voice row
def _key_warms():
    return bool(os.environ.get("MINIMAX_H3_WARMUP_SPLIT_VOICE")) and TASK == "ref2va"


MODEL = os.environ.get("A1783_MODEL") or None  # v1t = ErosMax's served file, card = the card's ref2va file
SHORT = {"v1t": "em", "card": "ec"}
FILES = {
    "v1t": "EROS_MAX_V1_TURBO"
}  # policy's digest of the file; it has none of the card's (job1783.sh checks its sha256)
XNAME = {"v1t": "v1t.safetensors", "card": "10Eros_Max_8stepTurbo_v1.0_ref2va_orthfix.safetensors"}
VOICES = {"a": ("man", os.environ.get("A1783_VA", "")), "b": ("woman", os.environ.get("A1783_VB", ""))}
# the recipes, by (model, shape, forwards, arm, with a voice): nothing else runs
RECIPES = {
    ("v1t", "fl", 2, "2p", False): "B ErosMax stream clip, start + last picture, two passes: 2 small LCM + learned upscale + 2 full (task 1777's b5)",
    ("v1t", "fl", 4, "eu", False): "b1 ErosMax stream clip, start + last picture, one pass, 4 Euler forwards (as served)",
    ("v1t", "fl", 2, "2p", True): "A ErosMax voice + start + last picture, two passes: 2 small LCM + learned upscale + 2 full",
    ("v1t", "fl", 4, "eu", True): "C ErosMax voice + start + last picture, one pass, 4 Euler forwards",
    ("v1t", "fl", 6, "eu", True): "C6 ErosMax voice + start + last picture, one pass, 6 Euler forwards",
    ("v1t", "fl", 8, "eu", True): "C8 ErosMax voice + start + last picture, one pass, 8 Euler forwards",
    ("card", "fl", 6, "eu", True): "D0 card file, voice + start + last picture, one pass, 6 Euler forwards",
    ("card", "fl", 2, "2p", True): "D1 card file, voice + start + last picture, two passes: 2 small LCM + learned upscale + 2 full",
    ("card", "fl", 3, "2p", True): "D2 card file, voice + start + last picture, two passes: 3 small LCM + learned upscale + 2 full",
    ("card", "fl", 4, "2p", True): "D3 card file, voice + start + last picture, two passes: 4 small LCM + learned upscale + 2 full",
}  # fmt: skip
REFINE = 3
REFINE_OF = {
    (m, "fl", n): 2 for m in SHORT for n in (2, 3, 4)
}  # the full forwards a two-pass recipe names in its token (r<n>), REFINE elsewhere
# -x<tag> of a two-pass token: these request keys on top of the recipe's
EXTRA = {"rd02": {"MINIMAX_H3_REFINE_DENOISE": "0.2"}}
BUILD = os.environ.get("A1783_BUILD", "0") == "1"  # a missing transformer leaf is converted and written, not refused
# serving's TWO_PASS_ENV (h3.py:556-558); MINIMAX_H3_LOWRES_STEPS=<forwards> is added per job (h3.py:716)
TWO_PASS_ENV = {"MINIMAX_H3_SAMPLER": "lcm", "MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_LOWRES_UPSCALE": "learned",
                "MINIMAX_H3_REFINE_STEPS": str(REFINE)}  # fmt: skip
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "H3_SOL_DENSE_STEPS_JOB", "MINIMAX_H3_PROMPT_REUSE", "MINIMAX_H3_LOWRES_STEPS",
                "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE",
                "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_PROMPT_KEYFRAMES", "MINIMAX_H3_CHROMA_RAMP_TRIM")  # fmt: skip
# the load keys serving sets for these models (config.build_worker_env 2353-2445; h3.py:179, 205, 215-216, 234)
MATMUL = {"MINIMAX_H3_QKV_MM_FIDELITY": "hifi2", "MINIMAX_H3_AGMM_MODE": "balanced",
          "MINIMAX_H3_FF_UP_MM_FIDELITY": "lofi", "MINIMAX_H3_SDPA_MM_FIDELITY": "lofi"}  # fmt: skip
SERVED_LOAD = {
    "v1t": {**MATMUL, "H3_TRANSFORMER_LAYOUT": "comfy_pruned", "H3_VAE_TILE_OVERLAP": "32", "H3_SOL_ATTN": "0",
            "MINIMAX_H3_DYNAMIC_LENGTH": "0", "LTX_TRACED": "1"},
    # the card's file under the same load keys (tt-project/t1760/job1760.sh:75-79 loads both files alike)
    "card": {**MATMUL, "H3_TRANSFORMER_LAYOUT": "comfy_pruned", "H3_VAE_TILE_OVERLAP": "32", "H3_SOL_ATTN": "0",
             "MINIMAX_H3_DYNAMIC_LENGTH": "0", "LTX_TRACED": "1"},
}  # fmt: skip
NAMED = tuple(sorted({*MATMUL, *SERVED_LOAD["card"], "H3_SOL_TAU", "H3_SOL_DENSE_STEPS",
                      "MINIMAX_H3_ADALN_PRECOMPUTE_ROWS", "H3_TRANSFORMER_FILE", "MINIMAX_H3_LOWRES_UPSCALER",
                      "MINIMAX_H3_MODEL_PATH", "TT_DIT_CACHE_DIR", "TT_METAL_CACHE", "TT_METAL_HOME",
                      "TT_METAL_KERNEL_PATH", "TT_DIT_CACHE_VERIFY", "H3_STEPS", "H3_SOL_PRESET",
                      "MINIMAX_H3_STEP_CACHE", "MINIMAX_H3_ADALN_PRECOMPUTE", "MINIMAX_H3_DIT_FSDP",
                      "A1783_SHA", "A1783_BUILD", "A1783_BUILD_KEY", "A1783_LABEL", "A1783_PLAN", "A1783_DEADLINE",
                      "A1783_PROC", "A1783_TASK", "A1783_MODEL", "A1783_VA", "A1783_VB"}))  # fmt: skip
assert all(k in REQUEST_KEYS for keys in EXTRA.values() for k in keys), "an EXTRA key is not a request key"
WIDTH, HEIGHT = 1344, 768
H3_BUCKET_STEP, H3_DENSE_TOP = 2048, 131072  # serving's worker.py:1155-1156
# order 5048, the 16:55 PST update: this padded length is a third clip, only if it fits the job it falls in.
# It never stops a job on time, so it is never a reason to send the job again.
OPTIONAL_PADS = (77824,)
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "A1783", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "ref2va")  # fmt: skip


def served_env(c):
    """The request keys serving's request_env sends for this job (ltx_server/h3.py at abca0e78c1cc):
    LOWRES_OFF_CELLS (323-327): MINIMAX_H3_LOWRES_STEPS=0 on a one-pass job of 4 forwards, 4-10 s, only;
    prompt_keyframes (351-377, 712): 1 on a text job; on a picture job 0 where the table lists the shape: the stream
      clip with start + last picture of ErosMax at 1344x768, the web start-picture job at 8 forwards of both models;
    sol_dense (380-385, 499-508): H3_SOL_DENSE_JOB=1 for Mystic's start-picture job at 8 forwards and for ErosMax's
      text job over 6 s at 6 or 8 forwards (not a stream clip);
    two passes (556-558, 716): TWO_PASS_ENV and MINIMAX_H3_LOWRES_STEPS=<forwards>;
    no sampler key on a one-pass job (LCM_BOXES is empty, 541-542).
    Task 1777: MINIMAX_H3_REFINE_STEPS is the token's r<n> (3 on every recipe of task 1712), and a token's -x<tag>
    adds EXTRA[tag] last. Serving sends neither the stream clip nor Mystic's start-picture job in two passes: those
    two arms send their as-served one-pass keys with the two-pass keys in place of the one-pass ones.
    Task 1783, a voice clip (a reference job): one pass sends MINIMAX_H3_LOWRES_STEPS=0, the key the voice records of
    tt-project/t1760/job1760.sh:79 ran under; two passes send the same two-pass keys as a plain clip. No
    MINIMAX_H3_PROMPT_KEYFRAMES: a reference job does not read it (pipeline_minimax_h3.py:3114-3115 encodes the
    prompt with a vision block per picture; the key is read on the frame job's path alone, 2930-2939)."""
    forwards, two, stream, text = c["forwards"], c["arm"] == "2p", c["shape"] == "fl", c["shape"] == "t"
    if c["voice"]:
        if two:
            return {
                **TWO_PASS_ENV,
                "MINIMAX_H3_REFINE_STEPS": str(c["refine"]),
                "MINIMAX_H3_LOWRES_STEPS": str(forwards),
            }
        return {"MINIMAX_H3_LOWRES_STEPS": "0"}
    env = {}
    if forwards == 4 and not two and 4 <= c["dur"] <= 10:
        env["MINIMAX_H3_LOWRES_STEPS"] = "0"
    if text:
        keyframes = "1"
    elif stream:
        keyframes = "0" if MODEL == "v1t" else "1"
    else:
        keyframes = "0" if forwards == 8 else "1"
    env["MINIMAX_H3_PROMPT_KEYFRAMES"] = keyframes
    if MODEL == "v1tm025":
        dense = stream or (c["shape"] == "s" and forwards == 8) or (text and forwards in (4, 8) and c["dur"] > 6)
    else:
        dense = text and forwards in (6, 8) and c["dur"] > 6
    if dense:
        env["H3_SOL_DENSE_JOB"] = "1"
    if two:
        env.update({**TWO_PASS_ENV, "MINIMAX_H3_REFINE_STEPS": str(c["refine"])}, MINIMAX_H3_LOWRES_STEPS=str(forwards))
        env.update(EXTRA[c["extra"]] if c["extra"] else {})
    return env


def clip_of(token):
    m = re.fullmatch(r"(ex4|ex2|man|wom)(s|fl|t)-(10)-f(2|3|4|6|8)(?:r(2|3))?-(eu|2p)(?:-x([a-z0-9]+))?(?:-p(\d+))?(?:-v(a|b))?-s(\d+)(-w)?(?:-q(ex4|ex2|man|wom))?", token)  # fmt: skip
    assert m, f"bad plan token {token}"
    case, shape, dur, forwards, arm, seed = m.group(1), m.group(2), int(m.group(3)), int(m.group(4)), m.group(6), int(m.group(10))  # fmt: skip
    extra = m.group(7)  # task 1777: the tag of EXTRA, part of the clip name
    pad = int(m.group(8)) if m.group(8) else None  # order 5048: the padded length this clip is run at instead
    voice = m.group(9)  # task 1783: a = the man's recording, b = the woman's; None = a plain request
    assert pad is None or (arm == "eu" and pad % 256 == 0), f"{token}: a padded length is a multiple of 256, one pass"
    assert extra is None or (
        arm == "2p" and extra in EXTRA
    ), f"{token}: -x<tag> is one of {sorted(EXTRA)}, two passes only"
    assert not voice or (pad is None and extra is None), f"{token}: a voice clip takes no -x<tag> and no -p<rows>"
    assert (MODEL, shape, forwards, arm, bool(voice)) in RECIPES, f"{token}: not a recipe of file {MODEL}"
    refine = REFINE_OF.get((MODEL, shape, forwards), REFINE) if arm == "2p" else 0
    assert int(m.group(5) or 0) == refine, f"{token}: this recipe names {refine} full forwards" + (f" (r{refine})" if refine else ", no r<n>")  # fmt: skip
    fr = os.environ["A1783_FRAMES"]
    files = {"s": {"image": f"{fr}/{case}-first.png"},
             "fl": {"image": f"{fr}/{case}-first.png", "last_image": f"{fr}/{case}-last.png"}, "t": {}}[shape]  # fmt: skip
    frames = policy.get_num_frames(dur)
    assert frames == 243, f"{token}: {frames} frames, 243 expected for 10 s"
    return {"name": f"{SHORT[MODEL]}-{token}", "token": token, "case": case, "prompt_case": m.group(12) or case, "shape": shape, "dur": dur,
            "kind": {"s": "image", "fl": "first+last", "t": "text"}[shape], "frames": frames, "forwards": forwards,
            "refine": refine, "arm": arm, "extra": extra, "seed": seed, "files": files, "warm": bool(m.group(11)),
            "voice": voice, "wav": VOICES[voice][1] if voice else None,
            # the two voices are one shape (one warm-up serves both); a plain and a voice clip are not
            "pad": pad, "key": (shape, dur, forwards, arm) + ((pad,) if pad else ()) + ((extra,) if extra else ())
                           + (("voice",) if voice else ()),
            "mark": f"{TASK}-{shape}-{dur}-{arm}" + (f"-p{pad}" if pad else ""),  # an extra runs its recipe's kernels
            "recipe": RECIPES[(MODEL, shape, forwards, arm, bool(voice))] + (f", {json.dumps(EXTRA[extra])}" if extra else "")}  # fmt: skip


def plan_clips():
    """The plan check, on the CPU (_run_plan, and `python drive1783.py`): tokens and recipes, one request kind per
    process (a plain request runs on the t2va pipeline, a voice clip on the ref2va one: the two are built apart), and a
    warm-up token of its shape before every row."""
    assert MODEL in SHORT, f"A1783_MODEL {MODEL!r}: v1t (ErosMax) or card (the card's ref2va file)"
    assert TASK in ("t2va", "ref2va"), f"A1783_TASK {TASK!r}: t2va or ref2va"
    clips = [clip_of(t) for t in PLAN]
    assert clips, "no plan"
    kinds = {bool(c["voice"]) for c in clips}
    assert len(kinds) == 1, "the plan mixes plain and voice tokens: one process is one pipeline task, give each its own"
    assert kinds == {TASK == "ref2va"}, f"task {TASK}: " + (
        "every token carries a voice field (-va or -vb)" if TASK == "ref2va" else "no token carries a voice field")  # fmt: skip
    warmed = set()
    for c in clips:  # a row is never the first clip of its shape: its warm-up token comes before it in the plan
        if c["warm"]:
            warmed.add(c["key"])
        else:
            assert (
                c["key"] in warmed or _key_warms()
            ), f"{c['name']}: no warm-up token of its shape before it in the plan"
    return clips


def _read_wav(path):
    """tt-project/t1760/tmp/drive1756.py:259-277."""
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


def _read_audio(path):
    """tt-project/t1760/tmp/drive1756.py:280-288: the tree's reader, the standard library's where PyAV is missing."""
    try:
        wave_, rate = decode_reference_audio(str(path))
        return wave_, int(rate), "decode_reference_audio (PyAV)"
    except ImportError:
        wave_, rate = _read_wav(path)
        return wave_, rate, "wave (standard library; PyAV not importable)"


def _write_wav(path, w, rate):
    """The generated sound as 16-bit PCM: the samples the mp4's track is encoded from (models/tt_dit/utils/video.py:
    120-131, the same layout rule, clip and scale)."""
    import wave

    a = w[:, None] if w.ndim == 1 else w
    if a.shape[1] != 2 and a.shape[0] == 2:
        a = a.T
    pcm = np.ascontiguousarray((np.clip(a, -1.0, 1.0) * 32767.0).astype("<i2"))
    tmp = Path(f"{path}.tmp")
    with wave.open(str(tmp), "wb") as f:
        f.setnchannels(int(pcm.shape[1]))
        f.setsampwidth(2)
        f.setframerate(int(rate))
        f.writeframes(pcm.tobytes())
    os.replace(tmp, path)


class OutOfTime(Exception):
    pass


# Stop path, as drive1712.py (t1649's, proven on a galaxy by task 1639). A stop ends in the device close of the
# fixture's teardown, never in a kill: the handlers are set at import and only record until the test body arms them;
# the first stop also collapses the deadline; outside the test body a signal raises nothing, so the close itself is
# never interrupted; the job body's stop file is read by a thread and handed to the main thread; SIGUSR1 dumps every
# thread's stack to the log.
_STOP = {"why": None, "armed": False, "raised": 0.0}
STOP_FILE = Path(os.environ.get("A1783_STOP_FILE") or (ROOT / "stop-request"))
DONE, STOPPED = ROOT / f"done-{PROC}", ROOT / f"stopped-{PROC}"  # per process: the label's folder holds several
RETRY_S = 0.5


def _term(signum, frame):
    global DEADLINE
    now = time.time()
    if _STOP["why"] is None:
        _STOP["why"] = f"signal {signum}"
        DEADLINE = 0.0
    if _STOP["armed"] and now - _STOP["raised"] >= RETRY_S:
        _STOP["raised"] = now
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
threading.Thread(target=_watch_stop_file, name="a1783-stop-file", daemon=True).start()


def _left():
    return DEADLINE - time.time()


def _append(name, rec):
    rec = {"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "job": JOB, "model": MODEL, "label": LABEL,
           "proc": PROC, "task": TASK, **rec}  # fmt: skip
    with open(ROOT / name, "a") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _plain(v):
    if isinstance(v, (int, float, str, bool, type(None))):
        return v
    if isinstance(v, (tuple, list)):
        return [_plain(x) for x in v]
    return str(v)


def _try(read):
    try:
        return _plain(read())
    except Exception as e:  # noqa: BLE001
        return "unread: " + repr(e)[:120]



def _aiclk():
    """The chips' clock in MHz as the driver's sysfs files give it now: [lowest, highest, chips read]."""
    v = []
    for f in Path("/sys/class/tenstorrent").glob("*/tt_aiclk"):
        try:
            v.append(int(f.read_text().split()[0]))
        except (OSError, ValueError, IndexError):
            pass
    return [min(v), max(v), len(v)] if v else None


def _host():
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":")
        if k in ("MemAvailable", "MemFree"):
            mem[k] = int(v.split()[0]) // 1024
    return {"load1": os.getloadavg()[0], "aiclk": _aiclk(), "mem_available_mb": mem.get("MemAvailable"), "mem_free_mb": mem.get("MemFree")}


def _sha(t):
    return hashlib.sha256(t.float().numpy().tobytes()).hexdigest()


def _kept():
    """The row clips results.jsonl holds whose lossless frames exist: these are never rendered again."""
    names, path = set(), ROOT / "results.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("clip") and not r.get("warm_up_clip") and not r.get("error"):
                if (ROOT / "frames" / f"{r['clip']}.yuv").exists():
                    names.add(r["clip"])
    return names


def served_ladder(pipeline):
    """Serving's h3_dense_ladder (ltx_server/worker.py:1159-1180), its conditions and numbers: a rung every 2048 rows
    up to min(131072, the top rung) on a bucketed, untraced, fixed-length pipeline. The pipeline is built without a
    ladder of ours, as serving builds it."""
    ladder, sp = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None)
    step = H3_BUCKET_STEP
    info = {"tree_rungs": len(ladder or ()), "sp_factor": _plain(sp), "added": 0,
            "trace_denoise": _try(lambda: bool(pipeline.trace_denoise)),
            "bucket_denoise": _try(lambda: bool(pipeline.bucket_denoise)),
            "dynamic_length": _try(lambda: bool(pipeline.dynamic_length))}  # fmt: skip
    if (not ladder or not isinstance(sp, int) or getattr(pipeline, "trace_denoise", False)
            or not getattr(pipeline, "bucket_denoise", False) or getattr(pipeline, "dynamic_length", False)
            or step % (sp * 32)):  # fmt: skip
        return {**info, "applied": False}
    top = min(H3_DENSE_TOP, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    if extra:
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    return {**info, "applied": bool(extra), "added": len(extra), "rungs": len(pipeline.bucket_ladder), "top": top}


def _need(c, first_of_shape):
    """Seconds a clip needs before the deadline. Warm numbers: blx04 records of t1460 and t1431 (one pass 9.7-17.3 s,
    two passes 13.5-14.4 s, plus the export). First clip of a shape in a process: 31-40 s one pass and 33-68 s two
    passes with the kernels on disk; with no kernels on disk 285 s (t1460 job 678)."""
    warm = (22.0 + c["forwards"] * 1.0 + c["refine"] * 2.5) if c["arm"] == "2p" else (18.0 + c["forwards"] * 2.5)
    warm += 0.0 if c["warm"] else 10.0  # frames, sound and the mp4
    if not first_of_shape:
        return warm
    mark = KMARK / c["mark"]
    if mark.exists():
        return warm + (60.0 if c["arm"] == "2p" else 30.0)
    any_mark = KMARK.exists() and any(KMARK.iterdir())
    return warm + ((250.0 if c["arm"] == "2p" else 180.0) if any_mark else 290.0)


# The resumable leaf writer (task 1588's, as tt-project/t1735/drive1735e.py:631-714; only with A1783_BUILD=1). A leaf
# that is missing is converted and written here instead of refused. Each tensor goes to <leaf>.t1588-staging by a
# rename, a tensor already there is kept, and the write stops before the job's deadline, so the job ends by itself;
# the next job converts the weights again and goes on. The manifest and the leaf's rename are the tree's.
_PUBLISH_TREE = pm.cache._publish_cache


def _save_overridden(module):
    from models.tt_dit.layers.module import Module

    return type(module).save is not Module.save or any(_save_overridden(ch) for _, ch in module.named_children())


def _publish_resumable(tt_model, cache_dir, key):
    import shutil

    if _save_overridden(tt_model):
        if time.time() + 60 > DEADLINE:
            raise KeyboardInterrupt("A1783 build deadline: under 60 s left before a leaf the tree writes in one go")
        t0 = time.time()
        _PUBLISH_TREE(tt_model, cache_dir, key)
        rec = {"kind": "leaf built", "leaf": str(cache_dir), "writer": "tree", "seconds": round(time.time() - t0, 1)}
        _append("setup.jsonl", rec)
        logger.info(f"A1783 build {rec}")
        return
    c = pm.cache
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
            rec = {"kind": "build stopped", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
                   "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1)}  # fmt: skip
            _append("setup.jsonl", rec)
            logger.info(f"A1783 build {rec}")
            raise KeyboardInterrupt(
                f"A1783 build deadline: {cache_dir.name}: {had + wrote} of {len(params)} tensors are written; the next job goes on"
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
    rec = {"kind": "leaf built", "leaf": str(cache_dir), "tensors": len(params), "had": had, "wrote": wrote,
           "gb": round(size / 1e9, 2), "seconds": round(time.time() - t0, 1)}  # fmt: skip
    _append("setup.jsonl", rec)
    logger.info(f"A1783 build {rec}")


def _build_alarm():
    """A1783_BUILD: the conversion that runs before the writer has no deadline check of its own. This stops it 5 s
    before the deadline by the stop file's path (an interrupt of the main thread, taken by _term); the writer's own
    check, 10 s before the deadline at each tensor, comes first once it writes."""

    def fire():
        global DEADLINE
        if _STOP["armed"] and _STOP["why"] is None:
            _STOP["why"], DEADLINE = (
                "A1783 build deadline: inside the conversion of the weights; the next job goes on",
                0.0,
            )
            try:
                _thread.interrupt_main(signal.SIGTERM)
            except TypeError:  # Python < 3.10: only SIGINT can be simulated
                _thread.interrupt_main()

    alarm = threading.Timer(max(0.0, DEADLINE - 5.0 - time.time()), fire)
    alarm.daemon = True
    alarm.start()
    return alarm


def _run_plan(mesh_device):
    clips = plan_clips()
    cases = json.load(open(os.environ["A1783_CASES"]))
    for c in clips:
        for k, f in c["files"].items():
            assert Path(f).exists(), f"{c['name']}: no picture for {k}"
            with Image.open(f) as im:
                assert im.size == (WIDTH, HEIGHT), (f, im.size)
        assert not c["voice"] or Path(c["wav"]).is_file(), f"{c['name']}: no voice file {c['wav']!r}"
    rows = [c for c in clips if not c["warm"]]
    if rows and all(c["name"] in _kept() for c in rows if c["pad"] not in OPTIONAL_PADS):
        DONE.write_text(",".join(PLAN) + "\n")
        return
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request key here: unset it at load"
    for k, v in SERVED_LOAD[MODEL].items():
        assert os.environ.get(k) == v, f"load key {k}={os.environ.get(k)!r}, serving loads {MODEL} with {v!r}"
    assert Path(os.environ.get("H3_TRANSFORMER_FILE", "")).name == XNAME[MODEL], "H3_TRANSFORMER_FILE"
    assert Path(os.environ.get("MINIMAX_H3_LOWRES_UPSCALER", "")).is_file(), "no upscaler file (serving loads it)"
    switches = {k: os.environ[k] for k in NAMED if k in os.environ}
    (ROOT / "frames").mkdir(exist_ok=True)

    cached, state = [], {"loaded": False}
    load0 = pm.cache.load_model

    # the transformer's cached weights load as a cache hit or the job fails: no leaf is built. With A1783_BUILD=1 a
    # missing leaf is converted and written by _publish_resumable instead, and nothing is rendered in that process.
    def load(tt_model, **kw):
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if (
            not (sub.startswith("transformer") or sub.startswith("comfy_pruned"))
            or get0 is None
            or tt_model.is_loaded()
        ):
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", "build_leaf": BUILD, **entry})
            if BUILD:
                logger.info(f"A1783 build: no leaf for {sub}, converting ({_left():.0f} s left)")
                return get0()
            raise RuntimeError(
                f"A1783 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written"
            )

        kw["get_torch_state_dict"] = get
        if not BUILD:
            kw["create_cache"] = False
        alarm = _build_alarm() if BUILD else None
        t1 = time.time()
        try:
            out = load0(tt_model, **kw)
        finally:
            if alarm is not None:
                alarm.cancel()
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("A1783 transformer weights " + json.dumps(entry))
        if BUILD and entry["cache"] == "miss" and state["loaded"]:
            raise KeyboardInterrupt(f"A1783 build: {sub} was converted and written inside a clip: nothing more is "
                                    "rendered, the next job loads it as a cache hit")  # fmt: skip
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either (it may with BUILD)
    if BUILD:
        pm.cache._publish_cache = _publish_resumable
    t0 = time.perf_counter()
    # the parts and the task of a reference pipeline with a fused file: tt-project/t1760/tmp/drive1756.py:110-116, 1189-1196
    parts = ("transformer_ref" if TASK == "ref2va" else "transformer", "text_encoder", "vae", "audio_vae")
    pipeline = MiniMaxH3Pipeline.create_pipeline(
        mesh_device=mesh_device, weights_dir=weights_dir(*parts),
        task=TASK, vae_output_type="yuv420", warmup=False)  # fmt: skip
    trace_audio = pipeline.trace_audio  # as drive_t1460.py: no audio trace without the tree's warm-up
    pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    ladder = served_ladder(pipeline)
    load_s = round(time.perf_counter() - t0, 1)
    # t1824: the one change against task 1783's driver. With the key in the job env a reference process runs the
    # key's clip here, after the served ladder is set (as a serving worker would call it), and its seconds are kept.
    if _key_warms():
        tw = time.perf_counter()
        pipeline.warm_split_voice()
        warm_s = round(time.perf_counter() - tw, 3)
        _append("setup.jsonl", {"kind": "warm_split_voice", "seconds": warm_s, "after_load_s": load_s,
                                "key": os.environ["MINIMAX_H3_WARMUP_SPLIT_VOICE"], "host": _host()})  # fmt: skip
        logger.info(f"A1824 warm_split_voice {warm_s} s after a load of {load_s} s ({_left():.0f} s left)")
    weights, vae = _try(pipeline._lowres_weights), pipeline._vae
    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "task": TASK, "parts": list(parts),
        "rendered_by": type(pipeline).__name__, "tree": os.environ.get("A1783_SHA"),
        "build": os.environ.get("A1783_BUILD_KEY"), "build_leaf": BUILD, "plan": PLAN, "transformer_cache": cached or None,
        "transformer_file": _try(lambda: str(pipeline.transformer_file)), "ladder": ladder,
        "upscaler_built": _try(lambda: pipeline._latent_upscaler is not None),
        "dit_weight_mode": _try(pipeline._dit_weight_mode), "trace_audio_at_load": _plain(trace_audio),
        "requested_sol": _try(lambda: str(pipeline._requested_sol_schedule())),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": _try(pipeline._sol_preset),
        "sampler_lcm_default": _try(lambda: repr(dict(policy.SAMPLER_LCM_DEFAULT))[:400]),
        "lowres_defaults": _try(lambda: [[str(k[0])[:12], *k[1:]] for k in pm.LOWRES_DEFAULTS]),
        "video_shift": _try(lambda: pipeline.video_shift), "audio_shift": _try(lambda: pipeline.audio_shift),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
        "decode_tile_overlap": _try(lambda: vae.decode_tile_overlap),
        "warm_up": "warmup=False; with the key, pipeline.warm_split_voice() after the served ladder (t1824)",
        "switches": switches, "host": _host(),
    })  # fmt: skip
    logger.info(f"A1783 loaded in {load_s} s ({_left():.0f} s left), ladder {json.dumps(ladder)}, weights {weights}")
    assert MODEL not in FILES or weights == getattr(
        policy, FILES[MODEL]
    ), f"the loaded file's digest {weights} is not policy.{FILES[MODEL]}"
    state["loaded"] = True
    built = [e["subfolder"] for e in cached if e["cache"] == "miss"]
    if built:  # rows come only from a process whose transformer leaf loaded as a cache hit
        raise OutOfTime(f"build: {built} converted and written at the load; nothing rendered, send the job again")

    req, held, clock, heard = {}, {}, {"t0": 0.0}, set()
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0, refine0 = pipeline._decode_video, ttnn.begin_trace_capture, pipeline._refine_schedulers
    select0, before0 = pipeline._select_bucket, pipeline._before_step
    refine_pass0, decode_audio0 = pipeline._denoise_refine, pipeline._decode_audio

    # t1833: what runs between a stage's entry (_denoise) and its first forward, by name: [name, start s, seconds].
    # _denoise opens the window, the first _before_step closes it; _denoise's own row carries the whole stage.
    def _timed(name, fn, mark=False):
        def call(*args, **kw):
            t0_ = time.perf_counter()
            if mark:
                req["setup_open"] = True
            try:
                return fn(*args, **kw)
            finally:
                if mark or req.get("setup_open"):
                    req.setdefault("setup_calls", []).append(
                        [name, round(t0_ - clock["t0"], 4), round(time.perf_counter() - t0_, 4)]
                    )

        return call

    count_at = [(pipeline, n) for n in ("_denoise", "_vsa_geometry", "_set_sol_attention", "_device_metadata",
                                        "_row_indices", "_assembly_indices", "_output_indices", "_logical_length",
                                        "_adaln_segment", "_pad_host_rows")]  # fmt: skip
    count_at += [(pm, n) for n in ("build_slot_routing", "adaln_indices", "tilerow_remap")]
    count_at += [(getattr(pm, "StateTensor", None), "update"),
                 (getattr(pm, "MiniMaxH3Transformer3DModel", None), "prepare_static_sources"),
                 (ttnn, "synchronize_device")]  # fmt: skip
    count_at = [(o, n) for o, n in count_at if o is not None and callable(getattr(o, n, None))]
    count0 = []

    def _count_on():
        for o, n in count_at:
            f = getattr(o, n)
            count0.append((o, n, f))
            setattr(o, n, _timed(n if o is pipeline or o is pm else f"{getattr(o, '__name__', 'x')}.{n}", f, n == "_denoise"))
        logger.info(f"A1833 timed between a stage's entry and its first forward: {[n for _, n in count_at]}")

    def _count_off():
        while count0:
            o, n, f = count0.pop()
            setattr(o, n, f)

    def _sig(s):
        return [round(float(x), 5) for x in s.sigmas]

    def build(*args, **kw):
        out = build0(*args, **kw)
        try:
            req["video_sigmas"], req["audio_sigmas"] = _sig(out[0]), _sig(out[1])
        except Exception as e:  # noqa: BLE001
            req["sigmas_error"] = repr(e)[:160]
        return out

    def refine(*args, **kw):
        out = refine0(*args, **kw)
        try:
            if out is not None:
                req["refine_video_sigmas"], req["refine_audio_sigmas"] = _sig(out[0]), _sig(out[1])
        except Exception as e:  # noqa: BLE001
            req["sigmas_error"] = repr(e)[:160]
        return out

    def draw(*args, **kw):
        out = draw0(*args, **kw)
        try:
            req.setdefault("noise_sha256", []).append({"video": _sha(out[1]), "audio": _sha(out[2])})
        except Exception as e:  # noqa: BLE001
            req["noise_error"] = repr(e)[:160]
        return out

    def dense_step(*args, **kw):
        out = dense0(*args, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        return out

    def decode(vae_, rows, *args, **kw):
        held["rows"] = rows
        return decode0(vae_, rows, *args, **kw)

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def select(*args, **kw):
        out = select0(*args, **kw)
        n, pad = (args[0] if args else kw.get("seq_len")), req.get("pad")
        if pad and n is not None and out < pad and pad - 16384 < n:  # the pad arm: this rung instead of the served one
            req["pad_from"] = [_plain(n), _plain(out)]
            out = pad
        req.setdefault("buckets", []).append(_plain(out))
        return out

    def before(*args, **kw):
        req.setdefault("forward_start", []).append(time.perf_counter())
        req["setup_open"] = False
        return before0(*args, **kw)

    def refine_pass(transformer, layout, embeds, video_rows, audio_rows, *args, **kw):
        held["p1_rows"] = audio_rows  # the first pass's sound: the pass steps a copy and leaves these rows as they are
        return refine_pass0(transformer, layout, embeds, video_rows, audio_rows, *args, **kw)

    def decode_audio(decoder, rows, num_audio_latents, num_condition_audio_rows=0):
        held["audio_call"] = (decoder, rows, num_audio_latents, num_condition_audio_rows)
        return decode_audio0(decoder, rows, num_audio_latents, num_condition_audio_rows)

    def render(c, first, first_of_shape):
        name, forwards, two = c["name"], c["forwards"], c["arm"] == "2p"
        steps, sigmas, marks, lines = [], [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            rec = {"clip": name, "kind": kind, "t": round(now - clock["t0"], 3)}
            if kind == "DenoiseStep":
                steps.append(now)
                sigmas.append(_try(lambda: float(event.sigma)))
                rec["step"] = len(steps)
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)
                rec["name"] = event.name
            with open(ROOT / "progress.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO")  # fmt: skip
        keys = {k: Image.open(f).convert("RGB") for k, f in c["files"].items()}
        call, ref_audio, first_voice = keys, None, False
        if c["voice"]:  # drive1756.py:995-1008: the two anchored pictures, and the sound put first (a fused file)
            t1 = time.perf_counter()
            wave_, rate, how = _read_audio(c["wav"])  # read again for each clip, as a request would
            refs = [MiniMaxH3Reference(image=keys["image"], anchor="first"),
                    MiniMaxH3Reference(image=keys["last_image"], anchor="last")]  # fmt: skip
            refs.insert(0, MiniMaxH3Reference(audio=wave_, sample_rate=rate))
            ref_audio = {"voice": VOICES[c["voice"]][0], "file": c["wav"], "seconds": round(wave_.shape[-1] / rate, 3),
                         "sample_rate": rate, "channels": int(wave_.shape[0]), "reader": how,
                         "read_s": round(time.perf_counter() - t1, 3)}  # fmt: skip
            call, first_voice = {"references": refs}, c["voice"] not in heard
            heard.add(c["voice"])
        env = {**served_env(c), "MINIMAX_H3_PROMPT_REUSE": "0"}
        ran_forwards = forwards + c["refine"]
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        asked = forwards + 1
        req.clear()
        held.clear()
        req["pad"] = c["pad"]
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["prompt_case"]]["video_prompt"]  # t1833: -q<case>
        logger.info(f"A1783 clip {name} starts ({_left():.0f} s left): {json.dumps(env)}")
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=HEIGHT, width=WIDTH, **call)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        call_s, host_end = end - t, _host()
        start = marks.get("denoising", [t])[0]
        starts = list(req.pop("forward_start", []))
        sections = {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0}
        step_s = [round(y - x, 3) for x, y in zip([start, *steps], steps)]
        forward_s = [round(y - x, 3) for x, y in zip(starts, steps)] if len(starts) == len(steps) else None
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        up = next((re.search(r"learned latent upscale to (\d+x\d+): ([\d.]+)s", x) for x in lines
                   if "learned latent upscale" in x), None)  # fmt: skip
        ref = next((re.search(r"refine pass: (\d+) forwards from sigma ([\d.]+)", x) for x in lines
                    if "refine pass: " in x and "from sigma" in x), None)  # fmt: skip
        upscale_s = float(up.group(2)) if up else None
        # a reference job's own log lines (pipeline_minimax_h3.py:3111, 3164)
        ref_s = {w_: next((float(y.group(1)) for y in (re.search(rf"ref2va: reference {w_} ([\d.]+) s", x) for x in lines) if y), None)
                 for w_ in ("prepare", "encode")}  # fmt: skip
        span = round(steps[-1] - start, 3) if steps else None
        per = forward_s or step_s
        named = [sections.get(n) or 0.0 for n in ("encoder", "vae_encode", "vae", "audio")]
        stages = {
            "prompt_encode_s": sections.get("encoder"), "picture_encode_s": sections.get("vae_encode"),
            "denoise_span_s": span, "forward_s": forward_s,
            "lowres_forward_s": per[:forwards] if two else None, "refine_forward_s": per[forwards:] if two else None,
            "upscale_s": upscale_s,
            "between_forwards_s": round(span - sum(forward_s) - (upscale_s or 0.0), 3) if span and forward_s else None,
            "vae_decode_s": sections.get("vae"), "audio_decode_s": sections.get("audio"),
            "rest_s": round(call_s - sum(named) - (span or 0.0), 3),
            "reference_prepare_s": ref_s["prepare"], "reference_encode_s": ref_s["encode"],
            "note": "call_s = prompt + picture encode + denoise span (forwards, upscale, between) + decodes + rest; "
                    "step_s is DenoiseStep event to event, so a two-pass clip's first full forward holds the upscale; "
                    "on a voice clip picture_encode_s holds the reference sound's encode too (reference_encode_s is "
                    "the pipeline's own number for the references) and reference_prepare_s lies in rest_s",
        }  # fmt: skip
        flags = req.get("dense_steps", [])
        rec = {
            "clip": name, "token": c["token"], "recipe": c["recipe"], "case": c["case"],
            "proc": PROC, "task": TASK, "voice": VOICES[c["voice"]][0] if c["voice"] else None, "ref_audio": ref_audio,
            "first_of_voice_in_process": first_voice,
            # the forwards that made the sound: the small ones of two passes (the full forwards refine the picture
            # rows of the upscaled latent), all of them in one pass
            "sound_forwards": forwards, "sound_from": "the small forwards" if two else "all forwards of the one pass",
            "sound_differs_from_first_pass": None,
            "mode": "voice + start + last frame (references=[audio, image anchor first, image anchor last])" if c["voice"]
                    else {"t": "text alone", "s": "start frame only (image=)",
                          "fl": "start + last frame (image=, last_image=)"}[c["shape"]],
            "end_picture": c["files"].get("last_image"), "decode_geometry": None, "seed": c["seed"],
            "seconds": c["dur"], "size": [WIDTH, HEIGHT], "frames": c["frames"],
            "forwards": forwards, "refine_forwards": c["refine"], "steps_passed": asked, "grid": None, "adapter": None,
            "arm": c["arm"], "sampler": "lcm" if two else "tree default (euler)", "request_env": env,
            "rendered_by": type(pipeline).__name__, "sol_schedule": repr(getattr(pipeline, "_sol_schedule", None)),
            "bucket": (req.get("buckets") or [None])[-1], "buckets_seen": list(req.get("buckets") or []),
            "pad_arm": c["pad"] or "as served", "pad_from": req.get("pad_from"),
            "setup_calls": list(req.get("setup_calls") or []), "prompt_case": c["prompt_case"],
            "packed": [[int(a), int(b)] for a, b in re.findall(r"packed sequence (\d+) -> bucket (\d+)", "\n".join(lines))],
            "dynamic_length": _try(lambda: pipeline.dynamic_length), "events_denoise": len(steps), "sigmas": sigmas,
            "step_t": [round(x - t, 3) for x in steps], "forward_start_t": [round(x - t, 3) for x in starts],
            "marks": {f"{n}:{'start' if i % 2 == 0 else 'end'}": round(x - t, 3) for n, m in marks.items() for i, x in enumerate(m)},
            "noise_sha256": req.get("noise_sha256") or [], "noise_error": req.get("noise_error"),
            "request": {"width": WIDTH, "height": HEIGHT, "num_frames": c["frames"], "num_inference_steps": asked},
            "start_picture": c["files"].get("image"), "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12],
            "first_clip_of_process": first, "first_of_kind_in_process": first_of_shape,
            "first_of_grid_in_process": first_of_shape, "warm_up_clip": c["warm"],
            "call_s": round(call_s, 3), "step_s": step_s, "stages": stages, "sections_s": sections,
            "lowres_forwards": int(low.group(1)) if low else 0, "lowres_latent": low.group(3) if low else None,
            "refine_from_sigma": float(ref.group(2)) if ref else None,
            "video_sigmas": req.get("video_sigmas"), "refine_video_sigmas": req.get("refine_video_sigmas"),
            "dense_flags": flags[-ran_forwards:], "trace_captures": req.get("trace_captures"),
            "program_cache_misses": _try(lambda: dict(getattr(pipeline, "last_program_cache_misses", {}) or {})),
            "overlap_env": os.environ.get("H3_VAE_TILE_OVERLAP"),
            "decode_tile_overlap": _try(lambda: vae.decode_tile_overlap),
            "decode_profile": {k: round(float(v), 4) for k, v in (getattr(vae, "last_decode_profile", None) or {}).items()
                               if isinstance(v, (int, float))},
            "qkv_env": os.environ.get("MINIMAX_H3_QKV_MM_FIDELITY"), "agmm_mode_env": os.environ.get("MINIMAX_H3_AGMM_MODE"),
            "ff_up_env": os.environ.get("MINIMAX_H3_FF_UP_MM_FIDELITY"), "sdpa_env": os.environ.get("MINIMAX_H3_SDPA_MM_FIDELITY"),
            "lowres_env": {k: env.get(k) for k in ("MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_LOWRES_UPSCALE", "MINIMAX_H3_REFINE_STEPS")},
            "build": os.environ.get("A1783_BUILD_KEY"), "overlay_commit": os.environ.get("A1783_SHA"), "host": host,
            "tree": os.environ.get("A1783_SHA"), "load1": host["load1"], "load1_end": host_end["load1"], "aiclk": host.get("aiclk"), "aiclk_end": host_end.get("aiclk"),
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
        }  # fmt: skip
        rec["rows"], rec["padded"] = rec["packed"][-1] if rec["packed"] else (None, None)
        warnings = []
        if c["pad"] and rec["padded"] != c["pad"]:
            warnings.append(f"the pad arm asked for {c['pad']} rows, the log shows {rec['padded']}")
        if len(steps) != ran_forwards:
            warnings.append(f"{len(steps)} forwards ran, {ran_forwards} asked")
        if two and (not low or int(low.group(1)) != forwards or not up or not ref):
            warnings.append("the log does not show the low-res stage, the learned upscale and the refine pass")
        if two and ref and int(ref.group(1)) != c["refine"]:
            warnings.append(f"the refine pass ran {ref.group(1)} forwards, {c['refine']} asked")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if len(req.get("noise_sha256", [])) != (2 if two else 1):
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        if two != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the recipe (lcm on two passes only)")
        if c["shape"] == "t" and two and (rec["lowres_latent"] != "32x56" or rec["refine_from_sigma"] != 0.813):
            warnings.append(f"serving named latent 32x56 and a refine from sigma 0.813 for this recipe; the log shows "
                            f"{rec['lowres_latent']} and {rec['refine_from_sigma']}")  # fmt: skip
        if any("ignored" in x for x in lines):
            warnings.append("a request key was ignored: " + next(x for x in lines if "ignored" in x)[:160])
        # pipeline_minimax_h3.py:3104-3110 names a sound reference audio(+audio)
        if c["voice"] and not any(re.search(r"references=\[audio(\(\+audio\))?\+image\+image\]", x) for x in lines):
            warnings.append("the log does not show the request as references=[audio, image, image]")
        rec["warnings"] = warnings
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("results.jsonl", rec)
            raise error
        video = out.video
        video = video.result() if hasattr(video, "result") else video
        video = np.ascontiguousarray(video.numpy() if hasattr(video, "numpy") else video)
        wave = out.audio[0]
        w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
        rec.update(fps=_plain(out.fps), sampling_rate=_plain(out.sampling_rate),
                   video_format=_plain(getattr(out, "video_format", None)), frames_shape=list(video.shape),
                   frames_dtype=str(video.dtype), frames_sha256=hashlib.sha256(video.tobytes()).hexdigest(),
                   audio_shape=list(w.shape), audio_sha256=hashlib.sha256(w.tobytes()).hexdigest(),
                   # the wav and the mp4's track clip at 1.0: what they lost, if anything, is read here
                   audio_peak=round(float(np.abs(w).max()), 5) if w.size else None,
                   audio_over_1=int((np.abs(w) >= 1.0).sum()))  # fmt: skip
        rows_ = held.get("rows")
        if rows_ is not None:
            try:
                rec["latent_sha256"] = _sha(rows_)[:16]
                rec["latent_shape"] = list(rows_.shape)
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        p1, heard_call = None, held.get("audio_call")
        if held.get("p1_rows") is not None and heard_call:  # two passes: the control, after the timed call
            try:
                decoder, rows_out, n_audio, n_ref = heard_call
                differs = not torch.equal(rows_out[n_ref:], held["p1_rows"][n_ref:])
                rec["sound_differs_from_first_pass"] = differs
                if differs:
                    rec[
                        "sound_from"
                    ] = f"the {c['refine']} full forwards of the refine pass, from the first pass's sound"
                    t1 = time.perf_counter()
                    p1 = decode_audio0(decoder, held["p1_rows"], n_audio, n_ref)[0]
                    p1 = np.ascontiguousarray(p1.detach().float().cpu().numpy())
                    rec.update(p1_decode_s=round(time.perf_counter() - t1, 3), p1_sha256=hashlib.sha256(p1.tobytes()).hexdigest(),
                               p1_peak=round(float(np.abs(p1).max()), 5), p1_over_1=int((np.abs(p1) >= 1.0).sum()))  # fmt: skip
            except Exception as e:  # noqa: BLE001  the row stands without its control
                rec["p1_error"] = f"{type(e).__name__}: {e}"[:300]
        if not c["warm"]:  # a warm-up clip is no row: its frames are not kept
            folder = ROOT / "frames"
            video.tofile(folder / f"{name}.yuv.tmp")
            os.replace(folder / f"{name}.yuv.tmp", folder / f"{name}.yuv")
            np.save(folder / f"{name}.audio.tmp.npy", w)
            os.replace(folder / f"{name}.audio.tmp.npy", folder / f"{name}.audio.npy")
            t1 = time.perf_counter()
            try:
                export_video_audio_yuv(video, str(ROOT / f"{name}.tmp.mp4"), fps=out.fps,
                                       audio=Audio(waveform=wave, sampling_rate=out.sampling_rate))  # fmt: skip
                os.replace(ROOT / f"{name}.tmp.mp4", ROOT / f"{name}.mp4")
            except Exception as e:  # noqa: BLE001  the row and its lossless frames stand without the mp4
                rec["export_error"] = f"{type(e).__name__}: {e}"[:300]
            try:  # the sound alone beside the mp4, same stem
                _write_wav(ROOT / f"{name}.wav", w, out.sampling_rate)
                rec["wav"] = f"{name}.wav"
            except Exception as e:  # noqa: BLE001  frames/<clip>.audio.npy holds the samples
                rec["wav_error"] = f"{type(e).__name__}: {e}"[:300]
            if p1 is not None:
                try:
                    _write_wav(ROOT / f"{name}-p1.wav", p1, out.sampling_rate)
                    rec["p1_wav"] = f"{name}-p1.wav"
                except Exception as e:  # noqa: BLE001
                    rec["p1_error"] = f"{type(e).__name__}: {e}"[:300]
            rec["export_s"] = round(time.perf_counter() - t1, 3)
        _append("results.jsonl", rec)
        (ROOT / f"{name}.json").write_text(
            json.dumps({"job": JOB, "tree": os.environ.get("A1783_SHA"), **rec, "log": lines[:120]}, indent=1) + "\n")  # fmt: skip
        logger.info(f"A1783 kept {name}: call_s {rec['call_s']}, stages {json.dumps(stages)}, warnings {warnings}")
        return time.perf_counter() - t

    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture, pipeline._refine_schedulers = decode, capture, refine
    pipeline._select_bucket, pipeline._before_step = select, before
    pipeline._denoise_refine, pipeline._decode_audio = refine_pass, decode_audio
    _count_on()
    rendered, seen, ran, skipped = 0, set(), [], []
    try:
        kept = _kept()
        for c in clips:
            name, key = c["name"], c["key"]
            if c["warm"]:  # again in every process that still has a row of its shape to make
                if key in seen or all(x["name"] in kept for x in rows if x["key"] == key):
                    continue
            elif name in kept:
                continue
            first_of_shape = key not in seen
            optional = c["pad"] in OPTIONAL_PADS
            if optional and not c["warm"] and first_of_shape:
                skipped.append(name)  # its warm-up did not fit this job
                continue
            assert (
                c["warm"] or not first_of_shape or _key_warms()
            ), f"{name}: a row would be the first clip of its shape"
            need = _need(c, first_of_shape)
            if optional and (rendered == 0 or _left() < need + 30.0):
                skipped.append(name)
                logger.info(f"A1783 optional {name} not run: {_left():.0f} s left, it needs about {need:.0f} s")
                continue
            if rendered == 0 and first_of_shape:
                need = min(need, 60.0)  # the first clip of a process starts: kernels built before a cut stay on disk
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            took = render(c, rendered == 0, first_of_shape)
            rendered += 1
            ran.append([name, round(took, 1)])
            seen.add(key)
            if not c["warm"]:
                kept.add(name)
            try:
                KMARK.mkdir(parents=True, exist_ok=True)
                (KMARK / c["mark"]).write_text(f"{JOB} {name}\n")
            except OSError:
                pass
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture, pipeline._refine_schedulers = decode0, capture0, refine0
        pipeline._select_bucket, pipeline._before_step = select0, before0
        pipeline._denoise_refine, pipeline._decode_audio = refine_pass0, decode_audio0
        _count_off()
        missing = [c["name"] for c in rows if c["name"] not in _kept()]
        _append(
            "setup.jsonl",
            {"kind": "end", "ran": ran, "missing": missing, "skipped_optional": skipped, "stop": _STOP["why"]},
        )
        logger.info(f"A1783 end: ran {ran}, missing {missing}")
    DONE.write_text(",".join(PLAN) + "\n")  # the plan it holds: job1783.sh skips a process only on its own plan


@pytest.fixture(autouse=True)
def _stop_gate():
    # set up before mesh_device (autouse fixtures come first in a scope): a stop that is already there ends the job
    # before the device open
    why = _STOP["why"] or (STOP_FILE.read_text().strip()[:200] or "stop file" if STOP_FILE.exists() else None)
    if why:
        ROOT.mkdir(parents=True, exist_ok=True)
        STOPPED.write_text(f"stop before the device open: {why}\n")
        logger.warning(f"A1783 stopped before the device open: {why}")
        pytest.skip(f"stopped before the device open: {why}")
    logger.info("A1783 gate: no stop, the device opens next")
    yield


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_a1783(mesh_device):
    ROOT.mkdir(parents=True, exist_ok=True)
    STOPPED.unlink(missing_ok=True)
    logger.info("A1783 body: the device is open")
    try:
        try:
            _STOP["armed"] = True
            if _STOP["why"]:
                raise KeyboardInterrupt(_STOP["why"])
            _run_plan(mesh_device)
        except (OutOfTime, KeyboardInterrupt) as e:
            _STOP["armed"] = False
            STOPPED.write_text(f"{type(e).__name__}: {e}\n")
            logger.warning(f"A1783 stopped: {type(e).__name__}: {e}")
        finally:
            _STOP["armed"] = False
    except KeyboardInterrupt as e:  # a second stop that landed inside the handler above
        _STOP["armed"] = False
        STOPPED.write_text(f"KeyboardInterrupt: {e}\n")


if __name__ == "__main__":  # the plan check, on the CPU: nothing is opened, nothing is written

    def _show():
        for c in plan_clips():
            keys = json.dumps({**served_env(c), "MINIMAX_H3_PROMPT_REUSE": "0"}, sort_keys=True)
            voice = f"voice {VOICES[c['voice']][0]} ({c['wav'] or 'no file named'})" if c["voice"] else "no voice"
            print(f"  {c['name']}: {'warm-up' if c['warm'] else 'row'}, arm {c['recipe'].split(' ')[0]}, {voice}, "
                  f"{c['forwards']} + {c['refine']} forwards, keys {keys}")  # fmt: skip

    if len(sys.argv) > 1:  # a procs file of job1783.sh: <name> <t2va|ref2va> <v1t|card> <tokens>
        names = []
        for line in Path(sys.argv[1]).read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            PROC, TASK, MODEL, plan = line.split()
            assert PROC not in names, f"process {PROC} twice"
            names.append(PROC)
            PLAN = [t for t in plan.split(",") if t]
            print(f"{PROC}: task {TASK}, file {MODEL} ({XNAME.get(MODEL)}), {len(PLAN)} tokens")
            _show()
    else:
        print(f"{PROC}: task {TASK}, file {MODEL}, {len(PLAN)} tokens")
        _show()
