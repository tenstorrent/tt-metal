# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive1776.py (task 1776: the audio decoder keeps the trace of each clip length). A copy of task 1772's
drive1772.py; the same file runs on the tree before the change and on the tree with it (it reads nothing that only
the new tree has). New here:
  model letter `x` = ErosMax as served (T1205_FIRST=erosmax): the plain MiniMaxH3Pipeline on the fused file
      H3_TRANSFORMER_FILE (ComfyUI layout), no adapter. Only the stream clip (start + last picture, one pass,
      4 forwards: `xex4s-n243-f4-e-s44`) and the voice clip (6 forwards) are taken. The load keys are the job's.
  mode `v`, scene `vo` = a voice clip (task ref2va: two picture references and an audio reference, as task
      1755's drive_da1755.py calls it): `lvos-n124-f4-v-s44`, `xvos-n124-f6-v-s44`. The pipeline's task is fixed
      when it is built (its transformer folder, arena, ladder and audio encoder are the task's), so a plan is all
      voice clips or has none: a voice plan is a process of its own, built with task="ref2va".
  each clip record: `pid`, `process_start`, `lengths_before` (the frame counts this process rendered before the
      clip), `frame0_sha256`, `audio_traces` (key, live, capture_hold_bytes of each tracer the vocoder holds),
      `device_dram` and `device_trace` (ttnn.get_memory_view), `rss_mb`, `rss_peak_mb`. A read that fails leaves its
      error text in the record and never fails the clip. The load record of setup.jsonl has the same reads.
  frames/<clip>.yuv is kept only with T1776_YUV=1 (the hashes are in the record; the mp4 and the sound are kept).
What follows is the text of the drivers it was copied from.

drive_flash1700.py (task 1700: a copy of task 1686's drive_flash1686.py, itself task 1656's and task 1634's).
The Flash clip driver of job1700.sh, 10 s text 1344x768 at 6 forwards. New here: the arms of task 1700 (T1700_ARM),
a force hook for LoFi on the full-size stage that follows a low-res first forward, and the `blocks` arm, which
switches the keys inside one process. The driver refuses at import, before the device is opened, when the keys in
its environment are not the arm's (None = unset):
  arm             MINIMAX_H3_SDPA_LOFI_FORWARDS  MINIMAX_H3_LOWRES_STEPS  MINIMAX_H3_LOWRES_SCALE  T1700_FORCE_LOFI
  stock           None                           0                        None                     None
  lofi-56         5,6                            0                        None                     None
  lofi-456        4,5,6                          0                        None                     None
  lofi-3456       3,4,5,6                        0                        None                     None
  lofi-last       6                              0                        None                     None
  lr23            None                           1                        2/3                      None
  lr23-lofi-56    None                           1                        2/3                      5,6
  lr23-lofi-last  None                           1                        2/3                      6
  blocks          None                           0                        None                     None
MINIMAX_H3_SDPA_PV_FIDELITY, MINIMAX_H3_SDPA_MM_FIDELITY and MINIMAX_H3_LOWRES_UPSCALE set are refused in every arm,
and so is a clip that is not Flash with 6 forwards, or a swap or overlap token.
Why the hook: the pipeline's own key (MINIMAX_H3_SDPA_LOFI_FORWARDS) acts only on a one-pass request of 6 forwards.
With a low-res first forward the full-size stage has 5 steps and the key does nothing there. So the lr23-lofi arms
leave the key unset and name the forwards in T1700_FORCE_LOFI (1-based, counted over the whole clip). The driver
wraps `pipeline._before_denoise` (it keeps the stage's rung, canvas and steps) and `pipeline._before_step`: after
the pipeline's own call, a forward of the full-size stage after a low-res stage (the stage reports a canvas and 5
steps; the low-res stage reports no canvas and 1 step) whose clip forward (stage step + 2) is in the list gets
`transformer.set_sdpa_matmul_fidelity(ttnn.MathFidelity.LoFi)`. The pipeline sets the fidelity again on every
forward, so nothing has to be undone.
The `blocks` arm (seconds only, one process): plan tokens bA to bF start a block and set its keys in this
process's environment (the pipeline reads all of them per request): A stock; B LOWRES_STEPS=1 with SCALE=2/3;
C the LoFi key = T1700_BLOCK_LOFI; D as B with the force list = T1700_BLOCK_LOFI; E the LoFi key = 4,5,6; F the LoFi
key = 3,4,5,6 (E and F: low-res off, as A and C). A clip of a block is named
<label>-<letter><n>-<token> (a1, b1, ..., a2: the n-th block of that letter), so one seed in two blocks is two
clips. This arm keeps no frames/*.yuv, no sound file and no latent rows file: hashes, json, results.jsonl, mp4.
Every clip record has: `arm`, the keys as read when it ran (`sdpa_lofi_forwards_env`, `lowres_env`, `force_lofi`),
`sdpa_steps` (per forward in order: [the clip's forward counted over its stages from 0, the fidelity set when it
ran, read after the force, softmax @ V's]), `sdpa_stages` (per forward: [forward, rung, canvas, the stage's steps,
the stage's step, forced by the hook]), `forward_start_t` (when each forward's `_before_step` ran), `sdpa_arm_ok`
(6 forwards, LoFi exactly on the arm's or block's forwards, the stages the keys ask for; line `T1700 sdpa`),
`block`, `block_ordinal`, `first_after_key_change` and the host load.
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
SHORT = {"hyperflow": "h", "lightx2v": "l", "erosmax": "x", "flash": ""}
FIRST = os.environ.get("T1205_FIRST", "flash")
# t1776: the inputs of a voice plan (the reference wav, its two pictures, its prompt file) and LightX2V's ref2v adapter
VOICE = {k: os.environ.get(f"T1776_VOICE_{k.upper()}", "") for k in ("wav", "first", "last", "prompt")}
REF_ADAPTER = os.environ.get("T1776_REF_ADAPTER", "")
KEEP_YUV = os.environ.get("T1776_YUV", "") == "1"  # frames/<clip>.yuv is written only when the job asks for it
VOICE_REQ = {}  # the voice request's wave, rate and prompt, read once in `_run_plan`
DEV = {}  # the open mesh device, for the memory reads
VSA = os.environ.get("T1488_VSA", "")  # arm V: the sparsity of the author's VSA config; unset: no vsa_config
LADDER = os.environ.get("T1488_LADDER", "")  # arms LD, LP: padded lengths added as rungs to the tree's 4x8 ladder
SERVED = os.environ.get("T1712_SERVED", "") == "1"  # t1712: the pipeline gets serving's rung every 2048 rows
H3_BUCKET_STEP, H3_DENSE_TOP = 2048, 131072  # serving's ltx_server/worker.py:1155-1156
PLAN = [x for x in os.environ.get("T1205_PLAN", "e").split(",") if x]
CASES = json.loads(Path(os.environ["T1205_CASES"]).read_text())
ARM = os.environ.get("T1700_ARM", "")  # t1700: the arm the job script named; its keys are checked below

# ---- pure1700 begin: needs only `re`; selftest1700.py runs the text down to the end mark by itself, without ttnn ----
KEY_LOFI = "MINIMAX_H3_SDPA_LOFI_FORWARDS"
KEY_PV = "MINIMAX_H3_SDPA_PV_FIDELITY"
KEY_MM = "MINIMAX_H3_SDPA_MM_FIDELITY"
LOWRES_KEYS = ("MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_LOWRES_SCALE", "MINIMAX_H3_LOWRES_UPSCALE")
KEY_FORCE = "T1700_FORCE_LOFI"  # lr23-lofi arms: the clip's forwards (1-based) the driver's hook sets to LoFi
KEY_BLOCK = "T1700_BLOCK_LOFI"  # blocks arm: the forwards blocks C and D run at LoFi
LOFI_LISTS = ("5,6", "6")  # the lists of forwards an arm of this task may run at LoFi
# arm: (MINIMAX_H3_SDPA_LOFI_FORWARDS, MINIMAX_H3_LOWRES_STEPS, MINIMAX_H3_LOWRES_SCALE, T1700_FORCE_LOFI); None = unset
ARM_KEYS = {
    "stock": (None, "0", None, None),
    "lofi-56": ("5,6", "0", None, None),
    "lofi-456": ("4,5,6", "0", None, None),
    "lofi-3456": ("3,4,5,6", "0", None, None),
    "lofi-last": ("6", "0", None, None),
    "lr23": (None, "1", "2/3", None),
    "lr23-lofi-56": (None, "1", "2/3", "5,6"),
    "lr23-lofi-last": (None, "1", "2/3", "6"),
    # t1712: as the serving project loads the model: its two off keys on LightX2V and HyperFlow, neither on Flash
    "served": (None, None if FIRST == "flash" else "0", None, None),
    "blocks": (None, "0", None, None),  # the process starts with block A's keys; a block token sets its block's
}
FORWARDS = 6  # every clip of this task: Flash at 6 forwards
MODEL_OF = {"h": "hyperflow", "l": "lightx2v", "x": "erosmax", None: "flash"}
# t1772: an optional -r<digit> ending gives a repeated clip (the same length, seed and picture again) a name of its own
# t1776: model letter x (ErosMax), scene vo with mode v (the voice clip)
TOKEN = re.compile(
    r"(w)?(h|l|x)?(ex4|mo|sc1|vo)s-n(107|124|158|192|243|362)-f(4|6|8)-(e|a|t|v)-s(42|43|44|45|46|47|48)(?:-r[0-9])?"
)
EROSMAX_MM = ("lofi", "hifi2", "lofi")  # serving's SDPA, QKV and FF-up multiply keys for ErosMax (t1777/job1777.sh)
BLOCK_TOKEN = re.compile(r"b([A-F])")  # no clip token starts with b


def lofi_list(text):
    """'5,6' -> [5, 6] (forwards of the whole clip, 1-based); None or '' -> []."""
    return [int(x) for x in text.split(",")] if text else []


def block_keys(letter, block_lofi):
    """The keys of one block of the `blocks` arm, in ARM_KEYS' order: A stock, B the first forward at two-thirds
    size, C LoFi by the pipeline's own key, D both (LoFi there by the driver's hook), E the pipeline's key = 4,5,6,
    F the pipeline's key = 3,4,5,6 (task 1700's arms lofi-456 and lofi-3456; they do not read `block_lofi`)."""
    return {
        "A": (None, "0", None, None),
        "B": (None, "1", "2/3", None),
        "C": (block_lofi, "0", None, None),
        "D": (None, "1", "2/3", block_lofi),
        "E": ("4,5,6", "0", None, None),
        "F": ("3,4,5,6", "0", None, None),
    }[letter]


def expected(keys):
    """What a clip run under `keys` must show: (the clip's forwards at LoFi, 0-based; each forward's stage steps)."""
    lofi, steps, _scale, force = keys
    return [f - 1 for f in lofi_list(lofi or force)], ([1] + [5] * 5 if steps == "1" else [6] * 6)


def force_decision(force, canvas, steps, step):
    """The hook's choice for one forward: LoFi by force? `force`: the clip's forwards (1-based) to force, empty:
    never. `canvas`, `steps`: what the pipeline's `_before_denoise` reported for the stage the forward is in.
    `step`: the stage's own step, 0-based. Only the full-size stage after a one-forward low-res stage is forced: it
    reports a canvas and 5 steps, and its step i is forward i + 2 of the clip. The low-res stage itself reports no
    canvas and 1 step; a one-pass request reports a canvas and 6 steps (the pipeline's own key works there)."""
    return bool(force) and canvas is not None and steps == 5 and (step + 2) in force


def sdpa_ok(steps, stages, keys):
    """steps: [[forward, fidelity, softmax @ V fidelity], ...] and stages: [[forward, rung, canvas, stage steps,
    stage step, forced], ...] of one clip, in the order the forwards ran, against what `keys` ask for."""
    want_lofi, want_stages = expected(keys)
    return (
        [n for n, _, _ in steps] == list(range(FORWARDS))
        and sorted(n for n, f, _ in steps if f == "LoFi") == want_lofi
        and all(f in (None, "LoFi") for _, f, _ in steps)
        and all(p is None for _, _, p in steps)
        and [x[3] for x in stages] == want_stages
    )


def plan_clips(plan, label, flash_forwards):
    """One dict per plan token: a clip (scene, frame count, forwards, `e`, seed, joined by dashes; a leading `w` marks
    its warm-up, a leading `h` the HyperFlow clip), a swap (swaph, swapf, ov32, ov64) or the start of a block (bA
    to bF: swap = "block"). A clip after a block token carries the block's letter and its ordinal in its name."""
    todo, arm, block, count, fresh = [], "", None, {}, False
    for tok in plan:
        if tok in ("ov32", "ov64"):  # t1633: the decode's tile overlap from here on; the clips after it carry the arm
            arm = {"ov32": "o", "ov64": "b"}[tok]
            todo.append(dict(swap=tok, name=f"{label}{arm}-{tok}"))
            continue
        if tok in ("swaph", "swapf"):
            todo.append(dict(swap={"swaph": "hyperflow", "swapf": "flash"}[tok], name=f"{label}-{tok}"))
            continue
        m = BLOCK_TOKEN.fullmatch(tok)
        if m:
            block, fresh = m.group(1), True
            count[block] = count.get(block, 0) + 1
            name = f"{label}-{block.lower()}{count[block]}-{tok}"
            todo.append(dict(swap="block", block=block, block_ordinal=count[block], name=name))
            continue
        m = TOKEN.fullmatch(tok)
        assert m, f"unknown clip {tok}"
        c = dict(
            swap=None,
            warm=bool(m.group(1)),
            hyper=m.group(2) == "h",
            model=MODEL_OF[m.group(2)],
            scene=m.group(3),
            frames=int(m.group(4)),
            forwards=int(m.group(5)),
            mode=m.group(6),
            seed=int(m.group(7)),
            name=f"{label}-{block.lower()}{count[block]}-{tok}" if block else f"{label}{arm}-{tok}",
            block=block,
            block_ordinal=count[block] if block else None,
            first_after_key_change=fresh,  # the block's first clip; the run loop sets it again from what it rendered
        )
        fresh = False
        ok = {
            "hyperflow": c["forwards"] == 8,
            "lightx2v": c["forwards"] == 4,
            "erosmax": c["forwards"] == (4 if c["mode"] == "e" else 6) and c["mode"] in ("e", "v"),
            "flash": c["forwards"] in flash_forwards,
        }[c["model"]]
        assert ok, f"{tok}: no grid of {c['forwards']} forwards"
        assert (c["scene"] in ("mo", "sc1")) == (
            c["mode"] == "t"
        ), f"{tok}: the tracking shots (mo, sc1) are text alone, the hedgehog has pictures"
        assert (c["scene"] == "vo") == (c["mode"] == "v"), f"{tok}: scene vo and mode v go together (the voice clip)"
        assert c["mode"] != "v" or c["model"] in (
            "lightx2v",
            "erosmax",
        ), f"{tok}: a voice clip is LightX2V's or ErosMax's"
        todo.append(c)
    clips = [c for c in todo if not c["swap"]]
    voice = [c for c in clips if c["mode"] == "v"]
    # t1776: the pipeline's task is fixed at its build, so a voice plan (task ref2va) is a process of its own
    assert not voice or len(voice) == len(clips), "a plan is all voice clips (mode v) or has none"
    assert not voice or len(todo) == len(clips), "a voice plan has no swap, overlap or block token"
    return todo


def arm_refusal(arm, env, todo):
    """t1700: why a process of `arm` with the environment `env` and the plan `todo` must not run, or None."""
    if arm not in ARM_KEYS:
        return f"T1700_ARM='{arm}' is not one of {', '.join(ARM_KEYS)}"
    names = (KEY_LOFI, LOWRES_KEYS[0], LOWRES_KEYS[1], KEY_FORCE)
    got = tuple(env.get(k) for k in names)
    if got != ARM_KEYS[arm]:
        return f"arm {arm} wants {', '.join(names)} = {ARM_KEYS[arm]}, the environment has {got}"
    mm = env.get("T1770_MM")  # task 1770's port arms: the served arm with attention multiplies at HiFi4
    mmk = (KEY_MM, "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY")
    eros = env.get("T1205_FIRST") == "erosmax"  # t1776: ErosMax is loaded with serving's multiply keys
    want = {None: EROSMAX_MM if eros else (None, None, None), "mm4": ("HiFi4", None, None), "mm4all": ("HiFi4",) * 3}
    if mm not in want or (mm and arm != "served") or (mm and eros):
        return f"T1770_MM={mm} on arm {arm}: it is mm4 or mm4all, on the served arm only, never on ErosMax"
    if tuple(env.get(k) for k in mmk) != want[mm]:
        return (
            f"T1770_MM={mm} wants {', '.join(mmk)} = {want[mm]}, the environment has {tuple(env.get(k) for k in mmk)}"
        )
    if eros:  # serving's request key: 0 on the stream clip (start + last picture), 1 on the voice clip (task 1761)
        if arm != "served":
            return f"ErosMax on arm {arm}: it runs as served only"
        modes = {c["mode"] for c in todo if not c["swap"]}
        kf = {"e": "0", "v": "1"}.get(next(iter(modes))) if len(modes) == 1 else None
        if kf is None or env.get("MINIMAX_H3_PROMPT_KEYFRAMES") != kf:
            return f"ErosMax, modes {sorted(modes)}: MINIMAX_H3_PROMPT_KEYFRAMES must be {kf} (one mode a plan), the environment has {env.get('MINIMAX_H3_PROMPT_KEYFRAMES')}"
    for k in (KEY_PV, LOWRES_KEYS[2]):
        if env.get(k) is not None:
            return f"{k}={env.get(k)} is set: no arm of task 1700 sets it"
    clips = [c for c in todo if not c["swap"]]
    if not clips:
        return "the plan has no clip"
    if arm == "blocks":
        if env.get(KEY_BLOCK) not in LOFI_LISTS:
            return f"arm blocks wants {KEY_BLOCK} = {' or '.join(LOFI_LISTS)}, the environment has {env.get(KEY_BLOCK)}"
        if any(c["block"] is None for c in clips):
            return "arm blocks: a clip stands before the first block token (bA to bF)"
    else:
        if env.get(KEY_BLOCK) is not None:
            return f"{KEY_BLOCK}={env.get(KEY_BLOCK)} is set: only the blocks arm reads it"
        if any(c["swap"] == "block" for c in todo):
            return f"arm {arm}: the plan has a block token; only the blocks arm switches keys in a process"
    for c in todo:
        if c["swap"] and c["swap"] != "block":
            return f"plan token {c['name']}: task 1700 has no swap and no overlap token"
        # task 1712: the as-served rows of HyperFlow 8 and LightX2V 4 run here too (arm stock only)
    return None


# ---- pure1700 end -------------------------------------------------------------------------------------------------
BLOCK_LOFI = os.environ.get(KEY_BLOCK)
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


COLD_S = {
    107: 60.0,
    124: 70.0,
    158: 85.0,
    192: 95.0,
    243: 110.0,
    362: 170.0,
}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 158: 20.0, 192: 24.0, 243: 30.0, 362: 50.0}
BLOCK_FIRST_S = (
    90.0  # blocks arm: a block's first clip under keys new to the process (15 s + up to 60 s of new programs + 15 s)
)


def _plan():
    return plan_clips(PLAN, MODEL, set(FLASH_SIGMA_GRIDS))


def _arm_refusal():
    """t1700: why this process must not run (its keys or its plan are not the arm's), or None."""
    try:
        todo = _plan()
    except AssertionError as e:
        return f"plan: {e}"
    if (ARM == "served") != SERVED:
        return f"arm {ARM} with T1712_SERVED={os.environ.get('T1712_SERVED')}: the served arm and that key go together"
    return arm_refusal(ARM, os.environ, todo)


_REFUSED = _arm_refusal()
if _REFUSED:  # at import: pytest ends with a collection error, the device is never opened
    raise RuntimeError(f"T1700 refused: {_REFUSED}")
# the keys the clip at hand runs under (ARM_KEYS' order) and the hook's force list; a block token sets both again
_KEYS = {"now": ARM_KEYS[ARM], "force": lofi_list(os.environ.get(KEY_FORCE))}


def _set_block(c):
    """blocks arm: the keys of the block that starts here, put in this process's environment (the pipeline reads the
    LoFi key and the low-res keys on every request), and the hook's force list."""
    keys = block_keys(c["block"], BLOCK_LOFI)
    lofi, steps, scale, force = keys
    for key, value in ((KEY_LOFI, lofi), (LOWRES_KEYS[0], steps), (LOWRES_KEYS[1], scale)):
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    _KEYS.update(now=keys, force=lofi_list(force))
    rec = {
        "kind": "block",
        "block": c["block"],
        "ordinal": c["block_ordinal"],
        **{k: os.environ.get(k) for k in (KEY_LOFI, *LOWRES_KEYS)},
        "force_lofi": list(_KEYS["force"]),
        "host": _host(),
    }
    _append("setup.jsonl", rec)
    logger.info(f"T1700 block {json.dumps(rec)}")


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
        if (
            frame is not None and len(_STOP["at"]) < 40
        ):  # where each raise went in: the log names the ones that were lost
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
            if key not in PINS:
                PINS[key] = {"class_pin": pins is not None, **{x: _show(y) for x, y in out.items()}}
                logger.info(f"T1700 pins {key}: {json.dumps(PINS[key])}")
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
            logger.info(f"T1700 pins {key}: {json.dumps(PINS[key])}")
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


def _process_start():
    """When this process started (epoch seconds), from /proc; the import time when that cannot be read."""
    try:
        ticks = int(Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19])
        boot = next(int(x.split()[1]) for x in Path("/proc/stat").read_text().splitlines() if x.startswith("btime"))
        return round(boot + ticks / os.sysconf("SC_CLK_TCK"), 2)
    except Exception:  # noqa: BLE001
        return round(time.time(), 2)


PROC = {"pid": os.getpid(), "process_start": _process_start()}


def _mem1776(pipeline, video=None):
    """t1776: what the kept audio traces hold, read after a clip (and once after the load): the vocoder's tracers
    (one a clip length: its key, whether its trace is captured, the bytes its capture holds, a bank), the device's
    DRAM and trace region, this process's memory. Each read in its own try: a failed one leaves its error text."""
    out = dict(PROC)

    def err(e):
        return f"{type(e).__name__}: {e}"[:300]

    if video is not None:
        try:  # the first decoded frame, the same bytes `frames_sha256` starts with
            out["frame0_sha256"] = hashlib.sha256(np.ascontiguousarray(video[0]).tobytes()).hexdigest()
        except Exception as e:  # noqa: BLE001
            out["frame0_error"] = err(e)
    try:
        voc = pipeline._audio_decoder.decoder
        tracers = type(voc)._forward_device._tracers_keyed.get(voc, {})
        out["audio_traces"] = [
            {
                "key": _plain(k),
                "live": bool(getattr(t, "trace_captured", False)),
                "capture_hold_bytes": int(getattr(t, "capture_hold_bytes", 0) or 0),
            }
            for k, t in list(tracers.items())
        ]
    except Exception as e:  # noqa: BLE001
        out["audio_traces_error"] = err(e)
    for kind in ("DRAM", "TRACE"):
        try:
            v = ttnn.get_memory_view(DEV.get("mesh") or pipeline.mesh_device, getattr(ttnn.BufferType, kind))
            names = ("num_banks", "total_bytes_per_bank", "total_bytes_allocated_per_bank", "total_bytes_free_per_bank")
            out[f"device_{kind.lower()}"] = {n: int(getattr(v, n)) for n in names if hasattr(v, n)}
        except Exception as e:  # noqa: BLE001
            out[f"device_{kind.lower()}_error"] = err(e)
    try:
        status = dict(x.split(":", 1) for x in Path("/proc/self/status").read_text().splitlines() if ":" in x)
        out["rss_mb"] = int(status["VmRSS"].split()[0]) // 1024
        out["rss_peak_mb"] = int(status["VmHWM"].split()[0]) // 1024
    except Exception as e:  # noqa: BLE001
        out["rss_error"] = err(e)
    return out


def _cover(img, w, h):
    """drive_da1755.py's crop of the voice pictures: scale to cover w x h, cut the middle."""
    import math

    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def _read_voice(path):
    """drive_da1755.py's read of the reference waveform: (channels, samples) float32 at the file's own rate, by the
    tree's `decode_reference_audio` (PyAV); the standard library's wav reader when PyAV cannot be imported."""
    try:
        from models.tt_dit.pipelines.minimax_h3.packing_ref2va import decode_reference_audio

        wave_, rate = decode_reference_audio(str(path))
        return wave_, int(rate), "decode_reference_audio (PyAV)"
    except ImportError:
        import wave

        import torch

        with wave.open(str(path), "rb") as w:
            channels, width, rate, count = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            raw = w.readframes(count)
        assert width == 2, f"{path}: {width} bytes a sample, this reader takes 16-bit PCM"
        a = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return torch.from_numpy(np.ascontiguousarray(a.reshape(-1, channels).T)), int(rate), "wave (standard library)"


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
        and sub.startswith(("transformer", "text_encoder", "comfy_pruned"))  # t1776: ErosMax's fused file, as t1777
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
    logger.info(f"T1700 overlap {json.dumps(rec)}")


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


def _sdpa_read(req):
    """t1700: what the forwards of the clip just rendered ran, against the keys it ran under (the arm's, or its
    block's). ok is None when the hook saw no forward or could not read the model (the job script then says the arm
    is not confirmed by the log)."""
    steps, stages = list(req.get("sdpa_steps") or []), list(req.get("sdpa_stages") or [])
    if not steps or req.get("sdpa_steps_error"):
        return {"steps": steps, "stages": stages, "ok": None}
    return {"steps": steps, "stages": stages, "ok": bool(sdpa_ok(steps, stages, _KEYS["now"]))}


SWAP1740 = os.environ.get("T1740_SWAP", "")  # t1740: the authors' final rows (npy, the request's own shape)
FLOAT1740 = (0, 1, 8, 24, 48, 96, 106)  # frames of the float decode that are kept


def _swap1740(pipeline, decode0, vae_, rows, geo):
    """t1740's latent swap, in the request's own process and with its own decode call: (a) the authors' final rows
    through the device VAE and its yuv420 output path; (b) the device's own rows through the device VAE read back as
    float RGB (the decoder's pixels before the yuv kernel), a few frames kept. Each part in its own try: the request's
    own clip is never lost to it. Returns what `_render` writes."""
    import torch

    res = {"log": []}
    nlf, lh, lw, ncond = geo
    try:
        a = np.load(SWAP1740)
        res["authors_rows_shape"], res["own_rows_shape"] = list(a.shape), list(rows.shape)
        res["authors_rows_sha256"] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
        assert tuple(a.shape) == tuple(rows.shape), f"rows {tuple(a.shape)} against the request's {tuple(rows.shape)}"
        sw = torch.from_numpy(a).to(dtype=rows.dtype)
        t = time.perf_counter()
        v = decode0(vae_, sw, nlf, lh, lw, ncond)
        v = v.result() if hasattr(v, "result") else v
        res["authors_video"] = np.ascontiguousarray(v)
        res["log"].append(f"authors' rows decoded on the device in {time.perf_counter() - t:.2f} s")
    except Exception as e:  # noqa: BLE001
        res["log"].append(f"authors' rows: {type(e).__name__}: {e}"[:400])
    try:
        t = time.perf_counter()
        lat = pm.unpatchify_video_tokens(
            rows[ncond:], nlf, lh, lw, pipeline.vae_config.latent_channels, pipeline.patch_size
        )
        lat = pipeline._denormalize(lat, pipeline.vae_config.latents_mean, pipeline.vae_config.latents_std)
        f = vae_.decode(lat, output_type="float")
        f = f.result() if hasattr(f, "result") else f
        f = f.detach().float().cpu() if hasattr(f, "detach") else torch.as_tensor(np.asarray(f)).float()
        res["float_shape"] = list(f.shape)
        res["float_min_max_mean"] = [float(f.min()), float(f.max()), float(f.mean())]
        if f.ndim == 5 and f.shape[1] == 3:  # (1, 3, F, H, W)
            keep = [i for i in FLOAT1740 if i < f.shape[2]]
            res["float_frames"] = keep
            res["float_keep"] = f[0, :, keep].numpy().astype(np.float16)
        res["log"].append(f"own rows decoded on the device as float in {time.perf_counter() - t:.2f} s")
    except Exception as e:  # noqa: BLE001
        res["log"].append(f"float decode: {type(e).__name__}: {e}"[:400])
    for line in res["log"]:
        logger.info(f"T1740 swap: {line}")
    return res


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}"
    steps, marks = [], {}
    t = time.perf_counter()
    req["t0"] = t
    lean = ARM == "blocks"  # the seconds arm keeps no frames, no sound file and no latent rows file
    where = f" block={c['block']}{c['block_ordinal']}" if c.get("block") else ""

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
    prompt = VOICE_REQ["prompt"] if mode == "v" else CASES[scene]["video_prompt"]
    if mode == "v":  # t1776: task 1755's voice request; the audio reference goes first for ErosMax, last for LightX2V
        from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference

        refs = [MiniMaxH3Reference(image=image, anchor="first"), MiniMaxH3Reference(image=last, anchor="last")]
        sound = MiniMaxH3Reference(audio=VOICE_REQ["wave"], sample_rate=VOICE_REQ["rate"])
        refs.insert(0 if c["model"] == "erosmax" else len(refs), sound)
        pics = {"references": refs}
    steps_kw = {} if c["hyper"] else {"num_inference_steps": forwards + 1}  # the adapter runs its own grid
    t = time.perf_counter()  # t1776: the clock starts at the call (the voice references are built before it)
    req["t0"] = t
    out = pipeline(prompt, seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
    call_s = time.perf_counter() - t
    sdpa = _sdpa_read(req)
    logger.info(
        f"T1700 sdpa {name} arm={ARM}{where} ok={sdpa['ok']} steps={json.dumps(sdpa['steps'])} "
        f"stages={json.dumps([x[3:] for x in sdpa['stages']])}"
    )
    video = out.video
    video = video.result() if hasattr(video, "result") else video
    video = np.ascontiguousarray(video)
    wave = out.audio[0]
    rec = {
        "clip": name,
        "case": scene,
        "mode": {
            "t": "text alone",
            "a": "start frame only (image=)",
            "e": "start + last frame (image=, last_image=)",
            "v": "voice: first and last picture references and an audio reference (references=, task ref2va)",
        }[mode],
        "voice": {k: v for k, v in VOICE_REQ.items() if k not in ("wave", "prompt")} if mode == "v" else None,
        "frames": REQUEST["num_frames"],
        "lengths_before": list(c.get("lengths_before") or []),  # frame counts this process rendered before this clip
        "end_picture": VOICE["last"] if mode == "v" else END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": forwards + 1,
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]) if c["model"] == "flash" else None,
        "model": c["model"],
        "adapter": {"hyperflow": ADAPTER, "lightx2v": REF_ADAPTER if mode == "v" else LIGHT}.get(c["model"]),
        "transformer_file": os.environ.get("H3_TRANSFORMER_FILE") if c["model"] == "erosmax" else None,
        "prompt_keyframes_env": os.environ.get("MINIMAX_H3_PROMPT_KEYFRAMES"),
        "rendered_by": type(pipeline).__name__,
        "sol_schedule": repr(getattr(pipeline, "_sol_schedule", None)),
        "vsa_sparsity": VSA or None,
        "extra_rungs": LADDER or None,
        "bucket": (req.get("buckets") or [None])[-1],
        "buckets_seen": list(req.get("buckets") or []),
        "packed": list(req.get("packed") or []),  # t1712: [rows, padded length] of each `_select_bucket` call
        "packed_lines": list(req.get("packed_lines") or []),  # the pipeline's own 'packed sequence N -> bucket R' lines
        "rows": (req.get("packed") or [[None, None]])[-1][0],
        "padded": (req.get("packed") or [[None, None]])[-1][1],
        "served_load": SERVED,
        "dynamic_length": getattr(pipeline, "dynamic_length", None),
        "events_denoise": len(steps),
        "sigmas": [s["sigma"] for s in steps],
        "step_t": [s["t"] for s in steps],
        "marks": marks,
        "noise_sha256": req.get("noise_sha256") or {},
        "noise_error": req.get("noise_error"),
        "request": dict(REQUEST),
        "start_picture": VOICE["first"] if mode == "v" else FRAME if mode != "t" else None,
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
        "arm": ARM,  # t1700: the arm and its keys, as this process read them
        "sdpa_lofi_forwards_env": os.environ.get(KEY_LOFI),
        "sdpa_pv_fidelity_env": os.environ.get(KEY_PV),
        "sdpa_mm_fidelity_env": os.environ.get(KEY_MM),
        "sdpa_steps": sdpa["steps"],  # per forward: [the clip's forward from 0, its fidelity or None, softmax @ V's]
        "sdpa_stages": sdpa["stages"],  # per forward: [forward, rung, canvas, stage steps, stage step, forced]
        "forward_start_t": list(req.get("forward_start_t") or []),  # when each forward's `_before_step` ran
        "sdpa_arm_ok": sdpa["ok"],  # the forwards ran what the arm's (or block's) keys say (None: not read)
        "sdpa_steps_error": req.get("sdpa_steps_error"),
        "expected_lofi_forwards": expected(_KEYS["now"])[0],  # 0-based
        "lowres_env": {k: os.environ.get(k) for k in LOWRES_KEYS},
        "force_lofi": list(_KEYS["force"]),  # the clip's forwards (1-based) the hook forces to LoFi
        "force_lofi_env": os.environ.get(KEY_FORCE),
        "block_lofi_env": BLOCK_LOFI,
        "block": c.get("block"),
        "block_ordinal": c.get("block_ordinal"),
        "first_after_key_change": bool(c.get("first_after_key_change")),
        "build": os.environ.get("T1700_BUILD"),  # the lane's build-<key> the job ran on
        "overlay_commit": os.environ.get("T1205_SHA"),  # the commit of the staged Python tree
        "pins": dict(PINS),
        "ff_up_env": os.environ.get("MINIMAX_H3_FF_UP_MM_FIDELITY"),
        "fps": out.fps,
        "sampling_rate": out.sampling_rate,
        "video_format": out.video_format,
        "frames_shape": list(video.shape),
        "frames_dtype": str(video.dtype),
        "frames_sha256": hashlib.sha256(video.tobytes()).hexdigest(),
        "host": _host(),
    }
    try:  # t1776: the kept traces and the memory, read after the clip; never the clip's failure
        rec.update(_mem1776(pipeline, video))
    except Exception as e:  # noqa: BLE001
        rec["mem1776_error"] = f"{type(e).__name__}: {e}"[:300]
    if not lean:
        (ROOT / "frames").mkdir(exist_ok=True)
    if not c["warm"] and not lean and KEEP_YUV:  # t1776: the lossless frames only when the job asks (T1776_YUV=1)
        video.tofile(ROOT / "frames" / f"{name}.yuv.tmp")
        os.replace(ROOT / "frames" / f"{name}.yuv.tmp", ROOT / "frames" / f"{name}.yuv")
    w = np.ascontiguousarray(wave.detach().float().cpu().numpy() if hasattr(wave, "detach") else np.asarray(wave))
    if not lean:
        np.save(ROOT / "frames" / f"{name}.audio.tmp.npy", w)
        os.replace(ROOT / "frames" / f"{name}.audio.tmp.npy", ROOT / "frames" / f"{name}.audio.npy")
    rec["audio_shape"] = list(w.shape)
    rec["audio_sha256"] = hashlib.sha256(w.tobytes()).hexdigest()  # of the samples frames/<clip>.audio.npy holds
    if req.get("rows") is not None and not c["warm"]:
        rows = req.pop("rows")
        if not lean:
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
    sw = req.pop("swap", None)
    if sw is not None and not c["warm"]:  # t1740: after the request's own clip is whole
        try:
            av, fk = sw.pop("authors_video", None), sw.pop("float_keep", None)
            if av is not None:
                sw["authors_video_shape"], sw["authors_video_sha256"] = (
                    list(av.shape),
                    hashlib.sha256(av.tobytes()).hexdigest(),
                )
                av.tofile(ROOT / "frames" / f"{name}.authors-rows.yuv")
                export_video_audio_yuv(
                    av,
                    str(ROOT / f"{name}.authors-rows.tmp.mp4"),
                    fps=out.fps,
                    audio=Audio(waveform=wave, sampling_rate=out.sampling_rate),
                )
                os.replace(ROOT / f"{name}.authors-rows.tmp.mp4", ROOT / f"{name}.authors-rows.mp4")
            if fk is not None:
                np.save(ROOT / "frames" / f"{name}.float-keep.npy", fk)
            (ROOT / f"{name}.swap.json").write_text(json.dumps(sw, indent=1) + "\n")
            logger.info(f"T1740 swap written: {json.dumps(sw)[:900]}")
        except Exception as e:  # noqa: BLE001
            logger.info(f"T1740 swap write failed: {type(e).__name__}: {e}"[:400])
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    logger.info(f"T1770 mm arm={os.environ.get('T1770_MM') or 'stock'} {name} {_mm_line(pipeline)}")
    return time.perf_counter() - t


def _mm4_patch():
    """t1770: every attention's SDPA compute config at HiFi4 (the exp ring op of the served path takes its multiply
    fidelity from it, not from MINIMAX_H3_SDPA_MM_FIDELITY). Class-level, before the pipeline builds its modules."""
    from models.tt_dit.models.transformers.minimax_h3 import attention_minimax_h3 as am

    init0 = am.MiniMaxH3Attention.__init__

    def init(self, *a, **kw):
        init0(self, *a, **kw)
        self.sdpa_compute_kernel_config = ttnn.init_device_compute_kernel_config(
            self.mesh_device.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=False,
        )

    am.MiniMaxH3Attention.__init__ = init


def _mm_line(pipeline):
    """t1770: what the first block's attention is built with (read only; stock logs it too)."""
    try:
        tr = getattr(pipeline, "_transformer", None)
        block = next(iter(getattr(tr, "transformer_blocks", None) or []), None)
        attn = getattr(block, "attn", None)
        f = lambda o, n: str(getattr(getattr(o, n, None), "math_fidelity", None)).split(".")[-1]
        n = sum(1 for b in tr.transformer_blocks if f(b.attn, "sdpa_compute_kernel_config") == "HiFi4")
        return (
            f"exp_ring={getattr(attn, 'use_exp_ring_sdpa', None)} sdpa_cfg={f(attn, 'sdpa_compute_kernel_config')} "
            f"blocks_hifi4={n}/{len(tr.transformer_blocks)} sdpa_mm={str(getattr(attn, 'sdpa_matmul_fidelity', None)).split('.')[-1]} "
            f"qkv={f(attn, 'qkv_compute_kernel_config')} ff1={f(block, 'ff1_compute_kernel_config')}"
        )
    except Exception as e:  # a failed read fails the arm's check in job1740.sh, never the clip
        return f"unread ({type(e).__name__}: {e})"


def served_ladder(pipeline):
    """t1712: serving's h3_dense_ladder (ltx_server/worker.py:1159-1180), its conditions and numbers: a rung every 2048
    rows up to min(131072, the top rung) on a bucketed, untraced, fixed-length pipeline; where a condition fails it does
    nothing, as serving's does."""

    def _try(read):
        try:
            return read()
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {e}"

    ladder, sp = getattr(pipeline, "bucket_ladder", None), getattr(pipeline, "sp_factor", None)
    step = H3_BUCKET_STEP
    info = {
        "tree_rungs": len(ladder or ()),
        "sp_factor": _plain(sp),
        "added": 0,
        "trace_denoise": _try(lambda: bool(pipeline.trace_denoise)),
        "bucket_denoise": _try(lambda: bool(pipeline.bucket_denoise)),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    }
    if (
        not ladder
        or not isinstance(sp, int)
        or getattr(pipeline, "trace_denoise", False)
        or not getattr(pipeline, "bucket_denoise", False)
        or getattr(pipeline, "dynamic_length", False)
        or step % (sp * 32)
    ):
        return {**info, "applied": False}
    top = min(H3_DENSE_TOP, ladder[-1])
    extra = {r for r in range(step * -(-ladder[0] // step), top + 1, step)} - set(ladder)
    if extra:
        pipeline.bucket_ladder = tuple(sorted(set(ladder) | extra))
    return {**info, "applied": bool(extra), "added": len(extra), "rungs": len(pipeline.bucket_ladder), "top": top}


def _run_plan(mesh_device):
    todo = _plan()
    if all((ROOT / f"{c['name']}.mp4").exists() for c in todo if not c["swap"] and not c["warm"]):
        (ROOT / "done").write_text("all clips exist\n")
        return
    try:
        _watch_pins()
    except Exception as e:  # noqa: BLE001 - the clips matter more than the pins record
        logger.warning(f"T1700 pins: not watched: {type(e).__name__}: {e}")
    DEV["mesh"] = mesh_device
    # t1776: a voice plan is task ref2va on the transformer_ref folder (task 1755's build); ErosMax is the plain
    # pipeline on its fused file, built as task 1777's driver builds it (no adapter, no dit_fsdp argument)
    voice = any(c.get("mode") == "v" for c in todo)
    parts = ("transformer_ref",) if voice else ("transformer",) if FIRST == "erosmax" else ()
    common = dict(
        mesh_device=mesh_device,
        weights_dir=weights_dir(*parts, "text_encoder", "vae", "audio_vae"),
        task="ref2va" if voice else "t2va",
        dit_fsdp=False,
        vae_output_type="yuv420",
        warmup=False,
    )
    cache.load_model = _load_model  # stays for the whole run: residency may load a module at its first use
    t0 = time.perf_counter()
    assert FIRST in ("flash", "hyperflow", "lightx2v", "erosmax"), f"T1205_FIRST={FIRST}"
    if FIRST == "erosmax":
        xfile = os.environ.get("H3_TRANSFORMER_FILE", "")
        assert xfile and Path(xfile).is_file(), f"erosmax: no H3_TRANSFORMER_FILE '{xfile}'"
        assert os.environ.get("H3_TRANSFORMER_LAYOUT") == "comfy_pruned", "erosmax: H3_TRANSFORMER_LAYOUT=comfy_pruned"
        del common["dit_fsdp"]
        pipeline = pm.MiniMaxH3Pipeline.create_pipeline(**common)
    elif FIRST in ("hyperflow", "lightx2v"):
        lora = ADAPTER if FIRST == "hyperflow" else REF_ADAPTER if voice else LIGHT
        assert lora and Path(lora).is_file(), f"no adapter file for {FIRST}: '{lora}'"
        if os.environ.get("T1770_MM"):
            _mm4_patch()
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
    served = None
    if SERVED:  # t1712: as serving loads it (MINIMAX_H3_DYNAMIC_LENGTH=0, then its ladder on the built pipeline)
        assert os.environ.get("MINIMAX_H3_DYNAMIC_LENGTH") == "0", "T1712_SERVED=1 needs MINIMAX_H3_DYNAMIC_LENGTH=0"
        assert not LADDER and not VSA, "T1712_SERVED=1 runs serving's ladder only (no T1488_LADDER, no T1488_VSA)"
        served = served_ladder(pipeline)
        logger.info(
            f"T1712 h3 bucket ladder, a rung every {H3_BUCKET_STEP} rows as serving adds them: {json.dumps(served)}"
        )
    setup = {
        "kind": "load",
        "load_s": round(time.perf_counter() - t0, 3),
        "loads": list(loads),
        "tree": os.environ.get("T1205_SHA"),
        "first": FIRST,
        "served_ladder": served,
        "flash_path": FLASH,
        "adapter": {"hyperflow": ADAPTER, "lightx2v": REF_ADAPTER if voice else LIGHT}.get(FIRST),
        "voice_plan": voice,
        "transformer_file": os.environ.get("H3_TRANSFORMER_FILE"),
        "mem1776": _mem1776(pipeline),  # t1776: the memory before any clip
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
    logger.info(  # t1700: the keys the arms differ by, as this process read them (job1700.sh checks this line)
        "T1700 keys "
        + json.dumps(
            {
                **{k: os.environ.get(k) for k in (KEY_LOFI, KEY_PV, KEY_MM, "MINIMAX_H3_AGMM_MODE")},
                **{k: os.environ.get(k) for k in (*LOWRES_KEYS, KEY_FORCE, KEY_BLOCK)},
                "arm": ARM,
                "build": os.environ.get("T1700_BUILD"),
            }
        )
    )
    logger.info(
        f"T1205 loaded in {setup['load_s']} s ({_left():.0f} s left): {json.dumps({k: v for k, v in setup.items() if k != 'switches'})}"
    )

    if voice:  # t1776: the voice request's own pictures (cropped as task 1755 crops them), prompt and reference wav
        image = _cover(Image.open(VOICE["first"]).convert("RGB"), REQUEST["width"], REQUEST["height"])
        wave_, rate, how = _read_voice(VOICE["wav"])
        VOICE_REQ.update(
            wave=wave_,
            rate=rate,
            prompt=Path(VOICE["prompt"]).read_text().split("Generated video:", 1)[-1].strip(),
            file=VOICE["wav"],
            seconds=round(wave_.shape[-1] / rate, 3),
            sample_rate=rate,
            channels=int(wave_.shape[0]),
            reader=how,
            prompt_file=VOICE["prompt"],
        )
        logger.info(f"T1776 voice: {json.dumps({k: v for k, v in VOICE_REQ.items() if k not in ('wave', 'prompt')})}")
    else:
        image = Image.open(FRAME).convert("RGB")
    assert image.size == (REQUEST["width"], REQUEST["height"]), f"{FRAME}: {image.size}"
    req = {}
    logger.add(  # t1712: each row keeps the pipeline's own packed-sequence line
        lambda m: req.setdefault("packed_lines", []).append(m.record["message"])
        if "packed sequence" in m.record["message"]
        else None,
        level="INFO",
    )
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
    if voice:
        last = _cover(Image.open(VOICE["last"]).convert("RGB"), REQUEST["width"], REQUEST["height"])
    elif any(c.get("mode") == "e" for c in todo):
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
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        video = decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )
        if SWAP1740 and "swap" not in req:  # t1740: once a request, after its own decode
            req["swap"] = _swap1740(pipeline, decode0, vae_, rows, held["args"][1:])
        return video

    select0 = pipeline._select_bucket

    def select(*args, **kw):  # the rung each call pads to, kept in the clip's json
        rung = select0(*args, **kw)
        req.setdefault("buckets", []).append(rung if rung is None else int(rung))
        n = args[0] if args else kw.get("seq_len")
        if isinstance(n, int) and rung is not None:  # t1712: the request's row count and its padded length
            req.setdefault("packed", []).append([int(n), int(rung)])
        return rung

    before0 = pipeline._before_step
    denoise0 = pipeline._before_denoise
    stage = {}  # the stage the forwards that follow are in, as the pipeline's `_before_denoise` got it

    def _fid(v):  # a ttnn.MathFidelity as its name; None stays None
        return None if v is None else getattr(v, "name", None) or str(v).rsplit(".", 1)[-1]

    def before_denoise(rung, canvas, steps, *args, **kw):
        out = denoise0(rung, canvas, steps, *args, **kw)
        stage.clear()
        try:
            stage.update(
                rung=None if rung is None else int(rung),
                canvas=None if canvas is None else [int(x) for x in canvas],
                steps=int(steps),
            )
        except Exception as e:  # noqa: BLE001 - no stage is no force: the clip then fails its own check
            req["sdpa_steps_error"] = f"stage: {type(e).__name__}: {e}"[:200]
        return out

    def before(transformer, step, *args, **kw):
        # t1700: the pipeline's own call first (Flash sets the forward's fidelity there, on every forward), then the
        # force for a forward of the full-size stage after a low-res stage, then what the forward is set to is read
        out = before0(transformer, step, *args, **kw)
        n = req.get("forward_n", 0)  # the clip's forwards counted over its stages, from 0; `_render` clears it
        req["forward_n"] = n + 1
        forced = "seed" in req and force_decision(_KEYS["force"], stage.get("canvas"), stage.get("steps"), int(step))
        if forced:
            transformer.set_sdpa_matmul_fidelity(ttnn.MathFidelity.LoFi)
        try:
            block = next(iter(getattr(transformer, "transformer_blocks", None) or []), None)
            attn = getattr(block, "attn", None)
            req.setdefault("sdpa_steps", []).append(
                [
                    n,
                    _fid(getattr(transformer, "_sdpa_step_fidelity", None)),
                    _fid(getattr(attn, "sdpa_pv_fidelity", None)),
                ]
            )
            req.setdefault("sdpa_stages", []).append(
                [n, stage.get("rung"), stage.get("canvas"), stage.get("steps"), int(step), bool(forced)]
            )
            if "t0" in req:
                req.setdefault("forward_start_t", []).append(round(time.perf_counter() - req["t0"], 3))
        except Exception as e:  # noqa: BLE001 - the clip matters more than this record
            req["sdpa_steps_error"] = f"{type(e).__name__}: {e}"[:200]
        return out

    pipeline._before_denoise = before_denoise
    pipeline._before_step = before
    pipeline._decode_video = decode
    pipeline._select_bucket = select
    pm.draw_request_latents = draw
    rendered, fresh = 0, False

    def kind_of(x):
        return (x["model"], x["scene"], x["mode"], x["frames"], x["forwards"], x.get("block"))

    seen, grids, lengths = set(), set(), []
    try:
        for i, c in enumerate(todo):
            name = c["name"]
            if c["swap"]:
                # a swap is redone in every process: the clips after it need it
                if all((ROOT / f"{x['name']}.mp4").exists() for x in todo[i + 1 :] if not x["swap"] and not x["warm"]):
                    continue
                if c["swap"] == "block":
                    _set_block(c)
                    fresh = True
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
            frames, kind = c["frames"], kind_of(c)
            assert c["model"] == live, f"{name}: the live model is {live}"
            if c["warm"]:
                # rendered again in every process, before the first row clip of its kind that is still to make
                later = []
                for x in todo[i + 1 :]:
                    if x["swap"]:
                        break
                    if not x["warm"] and kind_of(x) == kind:
                        later.append(x)
                if kind in seen or all((ROOT / f"{x['name']}.mp4").exists() for x in later):
                    continue
            elif (ROOT / f"{name}.mp4").exists():
                continue
            REQUEST["num_frames"] = frames
            key = f"clip_s_{SHORT[c['model']]}n{frames}_f{c['forwards']}_{c['mode']}"
            key += f"_b{c['block']}" if c.get("block") else ""
            # the first clip of a process compiles or loads every program: it starts with whatever time is left
            need = (
                40.0
                if rendered == 0
                else (BLOCK_FIRST_S if c.get("block") else COLD_S[frames])
                if kind not in seen
                else _times().get(key, WARM_S[frames]) + 15
            )
            if _left() < need:
                raise OutOfTime(f"{name}: {_left():.0f} s left, the clip needs about {need:.0f} s")
            c["first_of_kind"], c["first_of_grid"] = kind not in seen, (c["model"], c["forwards"]) not in grids
            c["first_after_key_change"], fresh = fresh, False  # the first clip rendered after a block token
            c["lengths_before"] = list(lengths)  # t1776: what this process rendered before the clip
            clip_s = _render(pipeline, c, req, image, rendered == 0, last)
            lengths.append(frames)
            rendered += 1
            if not (c["warm"] or c["first_of_kind"]):
                _set_time(key, clip_s)
            seen.add(kind)
            grids.add((c["model"], c["forwards"]))
    finally:
        pm.draw_request_latents = draw0
        pipeline._decode_video = decode0
        pipeline._select_bucket = select0
        pipeline._before_step = before0
        pipeline._before_denoise = denoise0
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
