# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""drive_flash1700.py (task 1700: a copy of task 1686's drive_flash1686.py, itself task 1656's and task 1634's).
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
# READY1882  drive1882.py (task 1882): drive1847.py plus the blocks marked `task 1882`
# READY1895  drive1895.py (task 1895): drive1882.py with the scene list of the clip token widened (ex1..ex6, xa, xb)
# READY1739C  drive1739c.py (task 1739, arm sol5d1 of the as-served Flash text row; job1739c.sh): drive1712.py with
# task 1736's T1736_SOL_ALL added, the block marked `task 1736` below, taken from tt-project/t1736/drive_flash1736.py.
# With T1736_SOL_ALL unset or 0 this file runs as drive1712.py does: nothing is replaced and no record key is added.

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
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3_flash as _pf
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3_flash import FLASH_SIGMA_GRIDS, MiniMaxH3FlashPipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir
from models.tt_dit.utils import cache
from models.tt_dit.utils.video import Audio, export_video_audio_yuv

# task 1736: T1736_SOL_ALL=1 hands the Sol-Attn request to every transformer block (no dense edge blocks), as the
# author's Flash SOL numbers were made: the tree's schedule keeps its first `dense_layers` blocks dense and has no key
# for that count, so the one function that hands the request to the blocks is replaced in this driver (no tree
# change). Unset or 0: the tree's own function. The block count, the dense list and tau of each request go to
# <root>/sol1736.jsonl.
# task 1739: the same records are kept in _SOL_HANDED too, so each clip's json can name the requests of its own call.
# task 1882: T1882_EDGE_LAST=n keeps the LAST n transformer blocks dense as well as the tree's first
# H3_SOL_DENSE_LAYERS blocks (NVIDIA's schedule keeps blocks 0, 1, 48, 49 of 50 dense: ours 0, 1, 45, 46 of 47). The tree
# has a key for the first blocks only, so with it set the one function that hands the request to the blocks is
# replaced by the same loop with the wider dense set (task 1581's patch on today's tree). The records and wrappers of
# task 1736 and task 1762 below are on under it too. 0 or unset: this file runs as drive1847.py does.
EDGE_LAST = int(os.environ.get("T1882_EDGE_LAST", "0") or 0)
DENSE_STEPS_1882 = int(os.environ.get("H3_SOL_DENSE_STEPS", "1") or 1) if EDGE_LAST else 1
_LIFT4 = {"on": False}  # task 1882: set per clip; lifts Flash's rule "4 forwards = every forward dense" for an arm clip
_BLOCKS_SET = []  # task 1882: per forward [dense flag, blocks whose attention holds no Sol-Attn request]
SOL_ALL = os.environ.get("H3_SOL_DENSE_LAYERS") == "0" or EDGE_LAST > 0
_SOL_HANDED = []
if SOL_ALL:
    from models.tt_dit.models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel

    _set_sol_request_tree = MiniMaxH3Transformer3DModel.set_sol_request

    def _set_sol_request_1736(self, request, *, tau=1.0, dense_layers=0, pooled=True):
        count = len(self.transformer_blocks)
        if EDGE_LAST:  # task 1882: the tree's loop, with the last EDGE_LAST blocks dense too
            constants = None if request is None else self._sol_route_constants(request)
            _dense = [i for i in range(count) if i < dense_layers or i >= count - EDGE_LAST]
            for index, block in enumerate(self.transformer_blocks):
                block.attn.set_sol_request(
                    None if index in _dense else request, tau=tau, constants=constants, pooled=pooled
                )
        else:
            _set_sol_request_tree(
                self, request, tau=tau, dense_layers=dense_layers, pooled=pooled
            )  # task 1779: the tree's own
        # task 1882: read back from the blocks, not from what was asked
        _off = [i for i, b in enumerate(self.transformer_blocks) if not b.attn._sol["on"]]
        rec = dict(
            job=os.environ.get("T1205_JOB", ""),
            blocks=count,
            dense=_off if EDGE_LAST else list(range(dense_layers)),
            sparse=None if request is None else (count - len(_off) if EDGE_LAST else count - dense_layers),
            edge_last=EDGE_LAST,
            request=None if request is None else list(request),
            tau=tau,
            pooled=pooled,
            tree_dense_layers=dense_layers,
            t=round(time.time(), 3),
        )
        _SOL_HANDED.append(rec)
        with open(Path(os.environ["T1205_ROOT"]) / "sol1736.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        if request is not None:
            logger.info(
                f"T1736 sol request: tau {tau}, {count} blocks, dense blocks {_off if EDGE_LAST else list(range(dense_layers))} (tree asked {dense_layers})"
            )

    MiniMaxH3Transformer3DModel.set_sol_request = _set_sol_request_1736

# task 1762 tail: T1762_SOL_DENSE_TAIL=n (set by the run loop from each clip's token, read at each denoise) runs the
# last n forwards of the denoise dense as well as the schedule's own dense ones: the tree has a key for dense FIRST
# steps only (H3_SOL_DENSE_STEPS), none for the last ones, so the one function that decides a step is wrapped here (no
# tree change). Warm-up, a low-res first stage and a pipeline without a schedule are left alone; 0 or unset: the
# tree's own answer. Both traces (dense, sparse) exist after the warm-up clip, so nothing is captured again. What
# each forward was set to goes to _DENSE_SET (the flag the transformer got), and from there to the clip's json.
_DENSE_SET = []
if SOL_ALL:
    _set_dense_tree = MiniMaxH3Transformer3DModel.set_sol_dense_step

    def _set_sol_dense_step_1762(self, dense):
        _DENSE_SET.append(bool(dense))
        out = _set_dense_tree(self, dense)
        if EDGE_LAST:  # task 1882: after the tree set the flag, what each block would run on this forward
            _off = [i for i, b in enumerate(self.transformer_blocks) if not b.attn._sol["on"]]
            _flag = [bool(b.attn._sol["dense_step"]) for b in self.transformer_blocks]
            assert all(f == bool(dense) for f in _flag), "a block did not take the dense flag"
            _BLOCKS_SET.append([bool(dense), _off])
            logger.info(f"T1882 forward: dense={bool(dense)}, {len(_off)} of {len(_flag)} blocks hold no request: {_off if len(_off) < 9 else 'all' if len(_off) == len(_flag) else _off}")
        return out

    MiniMaxH3Transformer3DModel.set_sol_dense_step = _set_sol_dense_step_1762


ROOT = Path(os.environ["T1205_ROOT"])
DEADLINE = float(os.environ["T1205_DEADLINE"])
MODEL = os.environ["T1205_LABEL"]
JOB = os.environ.get("T1205_JOB", "")
FLASH = os.environ["MINIMAX_H3_FLASH_PATH"]  # the folder that holds fl2va_bf16/
FRAME = os.environ["T1205_FRAME"]
END = os.environ.get("T1205_END", "")
ADAPTER = os.environ.get("T1205_ADAPTER", "")
LIGHT = os.environ.get("T1205_LIGHTX2V", "")  # the LightX2V 4-step adapter (FIRST=lightx2v, `l` clips)
SHORT = {"hyperflow": "h", "lightx2v": "l", "flash": ""}
FIRST = os.environ.get("T1205_FIRST", "flash")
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
# task 1801 key check: on a tree that has the per-job steps key (MINIMAX_H3_FLASH_STEPS_JOB) a Flash clip's forwards
# come from the key alone: a clip of 4 forwards sets the key to 4 and passes the 6-step request's own count (7), a clip
# of 6 forwards sets no key and passes no count. On a tree without the key nothing changes.
STEPS_KEY = getattr(_pf, "FLASH_STEPS_JOB_ENV", None)
# task 1882: since commit fd342a5f7f68 a Flash request of 4 forwards runs every forward dense
# (MiniMaxH3FlashPipeline._is_sol_dense_step). Arm B and arm C need forwards 3-4 sparse, so for a clip whose token asks
# it (_LIFT4, set and cleared by the run loop) the decision goes to the base pipeline's function, as a 6-forward
# request gets it. Every other clip, the 4-step dense twin too, keeps the tree's rule.
if EDGE_LAST:
    _flash_dense_tree = MiniMaxH3FlashPipeline._is_sol_dense_step

    def _is_sol_dense_step_1882(self, step, first_stage=False, **kwargs):
        if _LIFT4["on"]:
            return super(MiniMaxH3FlashPipeline, self)._is_sol_dense_step(step, first_stage, **kwargs)
        return _flash_dense_tree(self, step, first_stage, **kwargs)

    MiniMaxH3FlashPipeline._is_sol_dense_step = _is_sol_dense_step_1882
MODEL_OF = {"h": "hyperflow", "l": "lightx2v", None: "flash"}
# job1762: a copy of t1739/drive1739c.py; the still-camera scenes st1, st2, st3 are added here and in the assert below
# task 1762 tail: an ending -d<n> (n = 1..5) runs the clip's last n forwards dense as well (T1 = d1, T2 = d2)
# task 1801: the clip may have 4 forwards (-f4-, the card's 4-step grid); -d0 names "forwards 2 to the last sparse"
# by the key (H3_SOL_SPARSE_STEPS_JOB=2-<forwards>), -d<forwards - 1> every forward dense (H3_SOL_DENSE_JOB=1)
TOKEN = re.compile(
    r"(w)?(h|l)?(ex1|ex2|ex3|ex4|ex5|ex6|xa|xb|mo|sc1|st1|st2|st3)s-n(107|124|243|362)-f(4|6|8)-(e|a|t)-s(4[2-9]|5[0-3])(?:-d([0-5]))?(-r)?"
)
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


def expected(keys, forwards=FORWARDS):
    """What a clip run under `keys` must show: (the clip's forwards at LoFi, 0-based; each forward's stage steps)."""
    lofi, steps, _scale, force = keys
    return [f - 1 for f in lofi_list(lofi or force)], ([1] + [forwards - 1] * (forwards - 1) if steps == "1" else [forwards] * forwards)


def force_decision(force, canvas, steps, step):
    """The hook's choice for one forward: LoFi by force? `force`: the clip's forwards (1-based) to force, empty:
    never. `canvas`, `steps`: what the pipeline's `_before_denoise` reported for the stage the forward is in.
    `step`: the stage's own step, 0-based. Only the full-size stage after a one-forward low-res stage is forced: it
    reports a canvas and 5 steps, and its step i is forward i + 2 of the clip. The low-res stage itself reports no
    canvas and 1 step; a one-pass request reports a canvas and 6 steps (the pipeline's own key works there)."""
    return bool(force) and canvas is not None and steps == 5 and (step + 2) in force


def sdpa_ok(steps, stages, keys, forwards=FORWARDS):
    """steps: [[forward, fidelity, softmax @ V fidelity], ...] and stages: [[forward, rung, canvas, stage steps,
    stage step, forced], ...] of one clip, in the order the forwards ran, against what `keys` ask for."""
    want_lofi, want_stages = expected(keys, forwards)
    return (
        [n for n, _, _ in steps] == list(range(forwards))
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
            tail=int(m.group(8) or 0),  # task 1762 tail
            tailset=m.group(8) is not None,  # task 1801: a -d<n> ending was given (-d0 too)
            lowres=bool(m.group(9)),  # task 1815: forward 1 at two-thirds size, by the request keys
            name=f"{label}-{block.lower()}{count[block]}-{tok}" if block else f"{label}{arm}-{tok}",
            block=block,
            block_ordinal=count[block] if block else None,
            first_after_key_change=fresh,  # the block's first clip; the run loop sets it again from what it rendered
        )
        fresh = False
        ok = {
            "hyperflow": c["forwards"] == 8,
            "lightx2v": c["forwards"] == 4,
            "flash": c["forwards"] in flash_forwards,
        }[c["model"]]
        assert ok, f"{tok}: no grid of {c['forwards']} forwards"
        # job1762: st1, st2, st3 are text alone, as mo and sc1
        assert (c["scene"] in ("mo", "sc1", "st1", "st2", "st3")) == (
            c["mode"] == "t"
        ), f"{tok}: the tracking shots (mo, sc1) are text alone, the hedgehog has pictures"
        todo.append(c)
    return todo


def arm_refusal(arm, env, todo):
    """t1700: why a process of `arm` with the environment `env` and the plan `todo` must not run, or None."""
    if arm not in ARM_KEYS:
        return f"T1700_ARM='{arm}' is not one of {', '.join(ARM_KEYS)}"
    names = (KEY_LOFI, LOWRES_KEYS[0], LOWRES_KEYS[1], KEY_FORCE)
    got = tuple(env.get(k) for k in names)
    if got != ARM_KEYS[arm]:
        return f"arm {arm} wants {', '.join(names)} = {ARM_KEYS[arm]}, the environment has {got}"
    for k in (KEY_PV, KEY_MM, LOWRES_KEYS[2]):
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


COLD_S = {107: 60.0, 124: 70.0, 243: 110.0, 362: 170.0}  # time a first clip of its kind must still have
WARM_S = {107: 14.0, 124: 16.0, 243: 30.0, 362: 50.0}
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


def _sdpa_read(req, forwards=FORWARDS):
    """t1700: what the forwards of the clip just rendered ran, against the keys it ran under (the arm's, or its
    block's). ok is None when the hook saw no forward or could not read the model (the job script then says the arm
    is not confirmed by the log)."""
    steps, stages = list(req.get("sdpa_steps") or []), list(req.get("sdpa_stages") or [])
    if not steps or req.get("sdpa_steps_error"):
        return {"steps": steps, "stages": stages, "ok": None}
    return {"steps": steps, "stages": stages, "ok": bool(sdpa_ok(steps, stages, _KEYS["now"], forwards))}


def _render(pipeline, c, req, image, first, last):
    seed, name, mode, scene, forwards = c["seed"], c["name"], c["mode"], c["scene"], c["forwards"]
    req.clear()
    req["seed"] = seed
    req["kind"] = f"{scene}{mode}"
    steps, marks = [], {}
    t = time.perf_counter()
    req["t0"] = t
    sol0 = len(_SOL_HANDED)  # t1739: the requests handed to the blocks from here on are this clip's
    dense0 = len(_DENSE_SET)  # task 1762 tail: the flags set from here on are this clip's forwards
    # task 1779: the tree's per-job keys name the clip's arm (no rule in the driver)
    for _k in ("H3_SOL_SPARSE_STEPS_JOB", "H3_SOL_DENSE_JOB", "H3_SOL_COUNT_LOWRES"):
        os.environ.pop(_k, None)
    _tail = c.get("tail", 0)
    blocks0 = len(_BLOCKS_SET)
    # task 1882: an arm clip (-d<n> with n under forwards - 1) of 4 forwards lifts Flash's all-dense rule; with -r the
    # two-thirds forward counts as schedule step 0, so the full-size stage runs dense, sparse, sparse
    _arm_clip = bool(EDGE_LAST) and bool(c.get("tailset")) and _tail < forwards - 1
    _LIFT4["on"] = _arm_clip and forwards == 4 and c["model"] == "flash"
    if _arm_clip and c.get("lowres"):
        os.environ["H3_SOL_COUNT_LOWRES"] = "1"
    if SOL_ALL and c.get("tailset") and _tail == forwards - 1:  # task 1801: by the clip's own forwards
        os.environ["H3_SOL_DENSE_JOB"] = "1"
    elif SOL_ALL and c.get("tailset"):
        assert 0 <= _tail < forwards - 1, f"{name}: -d{_tail} with {forwards} forwards"
        os.environ["H3_SOL_SPARSE_STEPS_JOB"] = f"2-{forwards - _tail}"
    # task 1815: an -r clip asks for its first forward at two-thirds size by the request keys; any other clip
    # runs with them unset, as the served arm starts
    for _k in LOWRES_KEYS[:2]:
        os.environ.pop(_k, None)
    if c.get("lowres"):
        os.environ[LOWRES_KEYS[0]], os.environ[LOWRES_KEYS[1]] = "1", "2/3"
        _KEYS["now"] = (None, "1", "2/3", None)
    else:
        _KEYS["now"] = ARM_KEYS[ARM]
    _by_key = bool(STEPS_KEY) and c["model"] == "flash"
    if STEPS_KEY:
        os.environ.pop(STEPS_KEY, None)
    if _by_key:
        assert forwards in (4, 6), f"{name}: the key check runs clips of 4 and 6 forwards"
        if forwards == 4:
            os.environ[STEPS_KEY] = "4"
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
    steps_kw = {} if c["hyper"] else {"num_inference_steps": forwards + 1}  # the adapter runs its own grid
    if _by_key:
        steps_kw = {"num_inference_steps": 7} if forwards == 4 else {}
    out = pipeline(CASES[scene]["video_prompt"], seed=seed, on_event=on_event, **steps_kw, **pics, **REQUEST)
    _steps_job = os.environ.pop(STEPS_KEY, None) if STEPS_KEY else None
    _lift4, _LIFT4["on"] = _LIFT4["on"], False
    _count_lowres = os.environ.pop("H3_SOL_COUNT_LOWRES", None)
    assert c["hyper"] or len(steps) == forwards, f"{name}: {len(steps)} denoise steps, the clip has {forwards} forwards"
    call_s = time.perf_counter() - t
    sdpa = _sdpa_read(req, forwards)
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
        "mode": {"t": "text alone", "a": "start frame only (image=)", "e": "start + last frame (image=, last_image=)"}[
            mode
        ],
        "end_picture": END if mode == "e" else None,
        "decode_geometry": req.get("decode_geometry"),
        "seed": seed,
        "forwards": forwards,
        "steps_passed": steps_kw.get("num_inference_steps"),
        "steps_job_env": _steps_job,  # MINIMAX_H3_FLASH_STEPS_JOB as the request read it (None: unset or no such key)
        "steps_by_key": _by_key,
        "grid": _plain(FLASH_SIGMA_GRIDS[forwards]) if c["model"] == "flash" else None,
        "model": c["model"],
        "adapter": {"hyperflow": ADAPTER, "lightx2v": LIGHT, "flash": None}[c["model"]],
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
        "lowres_clip": bool(c.get("lowres")),  # task 1815: the token ends in -r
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
    if SOL_ALL:  # t1739, arm sol5d1 only: the Sol-Attn request went to every block; what this clip's call handed
        rec["sol_all"] = True
        rec["sol_handed"] = [{k: v for k, v in x.items() if k != "job"} for x in _SOL_HANDED[sol0:]]
        # task 1762 tail: the dense flag each forward of this call was set to, and the tail asked
        rec["dense_tail"] = c.get("tail", 0)
        rec["sol_dense_set"] = list(_DENSE_SET[dense0:])
        want = [i < DENSE_STEPS_1882 or i >= forwards - c.get("tail", 0) for i in range(forwards)]
        # judged on the call's last denoise (a warm-up denoise inside the call, if any, comes before it)
        rec["sol_dense_ok"] = rec["sol_dense_set"][-forwards:] == want
        if c.get("lowres"):  # task 1815: every flag set in this call is dense; the low-res stage may set none
            _got = rec["sol_dense_set"]
            rec["sol_dense_ok"] = all(_got) and forwards - 1 <= len(_got) <= forwards
            if EDGE_LAST:  # task 1882: the full-size stage's forwards are the call's last forwards - 1 flags
                _full = _got[-(forwards - 1) :]
                rec["sol_dense_ok"] = len(_got) >= forwards - 1 and _full == (
                    [i < DENSE_STEPS_1882 - 1 for i in range(forwards - 1)] if _arm_clip else [True] * (forwards - 1)
                ) and all(_got[: -(forwards - 1)][-1:])
        logger.info(
            f"T1762 tail {name}: tail {rec['dense_tail']}, dense flags {rec['sol_dense_set']}, ok={rec['sol_dense_ok']}"
        )
        if EDGE_LAST:  # task 1882: which blocks held no request on each forward of this call
            _bs = _BLOCKS_SET[blocks0:]
            _nb = _bs[-1][1] and max(max(x[1]) for x in _bs if x[1]) + 1 if _bs else 0
            _edge = [0, 1, _nb - 2, _nb - 1] if _nb else None
            rec["edge_last"] = EDGE_LAST
            rec["lift4"] = bool(_lift4)
            rec["count_lowres_env"] = _count_lowres
            rec["dense_steps_env"] = DENSE_STEPS_1882
            rec["sol_blocks_set"] = [[d, off if len(off) < 9 else len(off)] for d, off in _bs]
            # every sparse forward: exactly the four edge blocks hold no request, the others hold it
            _sparse = [off for d, off in _bs if not d]
            rec["edge_ok"] = bool(_bs) and all(off == _edge for off in _sparse) and (
                len(_sparse) == sum(1 for x in rec["sol_dense_set"] if not x)
            )
            rec["sparse_forwards"] = len(_sparse)
            logger.info(
                f"T1882 edge {name}: lift4={rec['lift4']}, count_lowres={_count_lowres}, sparse forwards "
                f"{len(_sparse)}, blocks without a request on them {_sparse[-1] if _sparse else None}, ok={rec['edge_ok']}"
            )
    if not lean:
        (ROOT / "frames").mkdir(exist_ok=True)
    if not c["warm"] and not lean:  # a warm-up clip is no row: its lossless frames are not kept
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
    logger.info(f"T1205 clip {name}: {json.dumps({k: v for k, v in rec.items() if k not in ('step_t', 'marks')})}")
    return time.perf_counter() - t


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
        req["rows"] = rows.detach().cpu().float().numpy().copy()
        return decode0(
            vae_, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows, *args, **kw
        )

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
        return (x["model"], x["scene"], x["mode"], x["frames"], x["forwards"], x.get("block"), x.get("lowres"))

    seen, grids = set(), set()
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
            key += "_r" if c.get("lowres") else ""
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


# END1739C
