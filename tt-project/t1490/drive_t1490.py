# READY1490
# Task 1490's own arm is 2c (C): arm 2p with MINIMAX_H3_NOISE_DRAW=comfy set for the clip's own request only (the tree
# of commit 4eb1de6f4081 draws the start noise, the refine noise and the LCM step noise as ComfyUI draws them). The
# draws of each 2c clip are recorded (pm.ComfyNoise.start and .steps are wrapped here, no change to served code) and,
# after the timed part, hashed in ComfyUI's layout and compared with comfy_ref1490.json (the record's comfy_draws and
# comfy_draws_ok, the log's COMFY_DRAWS line). Label v1tp. The rest is task 1485's driver (tt-project/t1485/
# drive_t1485.py) with its number replaced by 1490; its text follows, where "task 1490" means task 1485 or older.
# Task 1485's own addition (Addendum 15 of /home/smarton/fasth3/private/head-dip/RULE.txt): a plan token that ends in
# -n2 or -n3 renders its clip with the LCM step noise redrawn: MiniMaxH3Scheduler.lcm_noise_generator(x), which seeds
# x + 1, is wrapped here (no change to served code) so that the clip's generators are seeded x + 1 + k, k = 1 for n2 and
# 2 for n3, in both passes (small pass x = seed, refine pass x = seed + 1000). The request's first draw, the refine draw
# and every switch stay (see clip_of, lcm_gen and the record's step_noise). Label v1tp, as jobs 706 and 990.
# The rest is task 1480's driver (tt-project/t1480/drive_t1480.py, job 990; its -p tokens of Addendum 14 still parse)
# with its number replaced by 1490, so "task 1490" in the older text below means task 1369, 1431, 1462 or 1480.
"""Task #1490, head dip in the first frames of two-pass start-picture clips (rule
/home/smarton/fasth3/private/head-dip/RULE.txt and its dated addenda). This file is task 1369's driver
(tt-project/t1369/drive_t1369.py, job 070) by way of task 1431's copy (tt-project/t1431/drive_t1431.py, jobs 592 and
635), with their numbers replaced by 1490, so "task 1490" in the older text below means task 1369 or task 1431. This
task's own arm is 2x (K: arm 2p with the start picture's keyframe latents taken as the VAE posterior's mean, as the
card's ComfyUI code takes them, instead of our seed-42 draw; Addendum 10), beside 2p twins, label v1tp, on the tree of the task branch's commit 1159a1ab1349. Every arm here sends MINIMAX_H3_PROMPT_KEYFRAMES=0, as serving does for these cells. Arms of this task:
  2p   S, as served for ErosMax: 8 LCM forwards at 2/3 size, the learned upscaler, 3 LCM forwards at full size.
  lc   P, the control: one pass of 8 LCM forwards at full size.
  eu   one pass of 8 Euler forwards at full size (what serving sends for a Mystic start-picture job).
  2m   A: arm 2p with MINIMAX_H3_LOWRES_SCALE=5/6 (the small pass at 1120x640, latent 40x70).
  2k   B1: arm 2p with MINIMAX_H3_FIRST_LATENT_HOLD=1 (the start picture's latent held in every forward).
  2j   B6: arm 2p with MINIMAX_H3_FIRST_LATENT_HOLD=small (the hold in the small pass's forwards only; task 1431's
       label v1ts, the tree of its branch's commit 7c2391aefdba).
  2u   B7: arm 2p with MINIMAX_H3_FIRST_LATENT_HOLD=small:4 (the hold in the first 4 of the 8 small forwards only).
  2v   B8: arm 2p with MINIMAX_H3_FIRST_LATENT_HOLD=small:2 (the hold in the first 2 of the 8 small forwards only).
  2f   B2: arm 2p with the clean full-size encode of the start picture put back at latent frame 0 of the upscaled
       latent before the refine (done in this driver's hand-off hook; the tree has no such switch).
  Every two-pass arm records how far latent frame 0 of the hand-off is from that clean encode (handoff_first_latent).
  Arms 2a and 2l (MINIMAX_H3_FIRST_LATENT_HOLD=full) belong to task 1369's unlanded branch: never planned here.
  2d   B3 (RULE.txt Addendum 3): arm 2p with MINIMAX_H3_REFINE_DENOISE=0.5 (the tree's limit; 0.3 when unset).
  2s   B4: arm 2p with MINIMAX_H3_LOWRES_SCALE=1/2 (the small pass at 672x384, latent 24x42).
  2t   B5: arm 2p with 12 small forwards instead of 8 (the token keeps f8: it names the cell; 12 + 3 forwards run).
  Labels: v1t, v1tb, v1tc (ErosMax, the v1t file); mys, mysb (Mystic 0.25, the v1tm025 file).
The older text follows.
Task #1369 (its number reads 1490 below), the device rows of the first-latent hold in the full-size forwards only (rule
/home/smarton/fasth3/private/head-dip-rate/RULE-HOLD.txt, arm A, and RULE-HOLD-ADD-1490.txt). This file is task 1356's
driver (tt-project/t1356/drive_t1356.py, jobs 014 and 021) with its number replaced. Added here:
  arm 2a   arm 2e (8 small + learned upscaler + 3 full, Euler) with MINIMAX_H3_FIRST_LATENT_HOLD=full: the rule's A.
  arm 2l   arm 2p (the same under the LCM step, what serving sends) with MINIMAX_H3_FIRST_LATENT_HOLD=full.
  Arms sn and 2n (the clean-keyframe switch) are gone: this task's tree has no such switch.
  The hand-off latent of the two-pass arms is not decoded here (USHOT is empty). An arm whose clip raised is not
  rendered again in the job.
Task 1356 added arms sh and 2h (MINIMAX_H3_FIRST_LATENT_HOLD=1, the hold in both passes). Task 1324's text follows.
Task #1324, start-picture arms of the head-dip rate (rule /home/smarton/fasth3/private/head-dip-rate/RULE-RATE.txt).
This file is task 1317's driver (tt-project/t1317/drive_t1317.py, job 723) with its number replaced, so every line below
that says "task 1324" about arms 2e, 2b, 2q, se and sl was written for task 1317. Added here:
  arm lc   ONE pass of 8 LCM forwards at 1344x768 (arm eu with MINIMAX_H3_SAMPLER=lcm): the rule's F-L.
  arm me   ONE pass of 8 Euler forwards at 1120x640 (latent 40x70), through arm se's three hooks at that size: M-E.
  arm ml   arm me under the LCM step: M-L.
  The small arms' final rows (<name>.rows.npy) are not kept here.
Task 1317's text follows (its rule: /home/smarton/fasth3/private/head-dip/RULE-DIP.txt): where the head
dip of the 8+3 recipe enters. A copy of task 1280's driver with these arms added (ex4s-10-f8-<arm>-s<seed>):
  arm 2e   the rule's C: 8 small + learned upscaler + 3 full, Euler (as task 1280's 2e).
  arm 2b   the rule's A: arm 2e with MINIMAX_H3_LOWRES_UPSCALE=bicubic.          arm 2q: arm 2p (LCM) with bicubic.
  arm se   the rule's B: ONE pass of 8 Euler forwards at 896x512 (latent 32x56) from the small pass's own inputs:
           the request is height=512, width=896 with the 1344x768 start picture (the pipeline resizes it with the
           same call the two-pass path uses for its small picture); three hooks, for this arm only, give it what the
           two-pass request's small pass gets: (1) the canvas snap is skipped (896x512 is not a served size);
           (2) the start noise is drawn at FULL size (latent 48x84, the same draw as the two-pass clip, hash kept)
           and cut with the pipeline's own lowres_noise_rows, conditioning noise included; (3) the prompt is encoded
           with the full-size picture as its keyframe, as the two-pass request does. No low-res or refine key is set.
  arm sl   arm se with MINIMAX_H3_SAMPLER=lcm (the pipeline's own seeded LCM noise).
  U        the rule's U cannot be asked by keys (MINIMAX_H3_REFINE_STEPS=0 with 8 low-res forwards of 8: the tree
           renders one pass at full size instead). It is made inside the learned two-pass clips (2e, 2p): the
           hand-off's return value (the upscaler's output; the hand-off sigma is recorded and is 0, so no noise is
           added) is decoded once more after the clip's own decode and kept as <name>.u.yuv (untimed part: u_decode_s).
Kept for the equality check of arm se/sl against the small pass: <name>.small.npy (two-pass clips: the small pass's
final video rows, the hand-off's first argument) and <name>.rows.npy (small arms: the rows handed to the decode).

Task #1236 (user order, message id 2802): ErosMax one pass against the card's two-pass recipe, from the same seed.

One model load of the low-step ErosMax file (label v1t) or of the Mystic fuse (v1tm025), then the plan's clips, 10 s
at 1344x768 from the ex4 start picture. A plan token is ex4s-10-f<forwards>-<arm>-s<seed>[-w]:
  arm eu   one pass as serving renders the mode: MINIMAX_H3_SAMPLER=euler, <forwards> forwards at full size, and the
           per-request switch serving sets for the cell (sulphur ltx_server/h3.py at 53b0d6c93: H3_SOL_DENSE_JOB=1
           for the Mystic 8-forward start-picture clip, nothing for ErosMax).
  arm 2p   the card's two-pass recipe as one request, the settings of task 1106's driver (its L1344, task 1104's
           request): MINIMAX_H3_SAMPLER=lcm, MINIMAX_H3_LOWRES_STEPS=<forwards>, MINIMAX_H3_LOWRES_SCALE=2/3 (896x512,
           latent 32x56), MINIMAX_H3_LOWRES_UPSCALE=learned (the 2D conv upscaler named at load by
           MINIMAX_H3_LOWRES_UPSCALER), MINIMAX_H3_REFINE_STEPS=3 at the default denoise 0.3. <forwards> + 3 forwards.
  -w       the warm-up render of the arm (kept, marked untimed): every arm is rendered twice, as a block.
The upscaler is built at load, so the one-pass clips of a job run in a process that also holds it.
Kept per clip: lossless yuv420p frames (<name>.yuv), the waveform, the record <name>.json (start-noise sha256 of
every draw, sigmas, time per step, sections, decode profile, the upscaler and refine lines of the log).
A structure copy of task 1230's drive_t1230.py with task 1106's two-pass request.

Task #1280: a copy of task 1271's driver with the label v1te and the case ex2 (cases1280.json); nothing else differs.
Task #1271 (the head dip of frames 2-6, tt-project/t1271/RULE-DIP.txt (4)): arm 2e = arm 2p's two-pass keys with
MINIMAX_H3_SAMPLER=euler (the Euler step in both passes; the same start noise and refine noise), label v1td.

Task #1260 (follow-up of message id 2848 part B): a chain of first+last-frame clips per arm. Token tails:
  -w, -w2  warm-up renders of the arm (kept, marked untimed, dropped from the read);
  -c1..-c4 the chain: c1 starts from the case's first picture; cK (K > 1) starts from the last frame of the same
           arm's c(K-1), taken from that clip's lossless frames (<name>.yuv) just before the request and saved as
           <name>.start.png; every clip gets the case's last picture as its last picture.
The record names each picture, where it came from and why (picture_notes). A chain clip whose previous clip left no
frames is skipped with an .error file. A process that has not yet rendered an arm (a job after a preempt) renders
that arm's warm-up again (<base>-wr, untimed) before its first chain clip, so the times stay warm ones.
"""
import hashlib
import json
import os
import re
import signal
import time
import types
import zlib
from pathlib import Path

import numpy as np
import pytest
from loguru import logger
import torch
from PIL import Image

import ttnn
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm
from models.tt_dit.pipelines.minimax_h3 import conditioning as cond
from models.tt_dit.pipelines.minimax_h3 import policy
from models.tt_dit.pipelines.minimax_h3.packing import unpack_audio_tokens, unpatchify_video_tokens
from models.tt_dit.pipelines.minimax_h3.packing_ref2va import MiniMaxH3Reference
from models.tt_dit.pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from models.tt_dit.tests.models.minimax_h3.common import GALAXY_MESHES
from models.tt_dit.tests.models.minimax_h3.common_av import weights_dir

ROOT = Path(os.environ["T1490_ROOT"])
DEADLINE = float(os.environ["T1490_DEADLINE"])
LABEL = os.environ.get("T1490_LABEL", "v1t")
JOB = os.environ.get("T1490_JOB", "")
PLAN = [t for t in os.environ.get("T1490_PLAN", "").split(",") if t]
OPT = [t for t in os.environ.get("T1490_OPT", "").split(",") if t]
LOAD_KEYS = tuple(os.environ.get("T1490_LOAD_KEYS", "").split())
REF = LABEL.endswith("ref")
MODEL = LABEL[:-3] if REF else LABEL
MODEL = {"v1tf": "v1t", "v1ts": "v1t", "v1tp": "v1t", "v1tc": "v1t", "v1td": "v1t", "v1te": "v1t",
         "v1tb": "v1t", "mys": "v1tm025", "mysb": "v1tm025"}.get(MODEL, MODEL)  # the follow-up cells render the v1t file under their own label
FILES = {"v1t": "EROS_MAX_V1_TURBO", "v1tm025": "EROS_MAX_V1_TURBO_MYSTIC_025"}
# serving's per-request H3_SOL_DENSE_JOB=1 cells (h3.py 875cd5289): (kind, forwards) -> over this many seconds (None: any)
SERVED_DENSE = {
    "v1t": {("text", 6): 6, ("text", 8): 6},
    "v1tm025": {("image", 8): None, ("text", 8): 6, ("text", 4): 6},
}
ARMS = {"eu": "euler", "2p": "lcm", "2e": "euler",  # task 1271: 2e = the two-pass keys under the Euler step
        "2b": "euler", "2q": "lcm", "se": "euler", "sl": "lcm",  # task 1317: bicubic two-pass arms, one-pass small arms
        "lc": "lcm", "me": "euler", "ml": "lcm",
        "sh": "euler", "2h": "euler", "2a": "euler", "2l": "lcm",
        "2m": "lcm", "2k": "lcm", "2f": "lcm", "2d": "lcm", "2s": "lcm", "2t": "lcm", "2j": "lcm", "2u": "lcm", "2v": "lcm", "2x": "lcm", "2c": "lcm"}  # task 1490; task 1324: one pass at full size under LCM; one pass at 1120x640
TWO = ("2p", "2e", "2b", "2q", "2h", "2a", "2l", "2m", "2k", "2f", "2d", "2s", "2t", "2j", "2u", "2v", "2x", "2c")
COMFY = ("2c",)  # task 1490 (the real one), arm C: arm 2p with MINIMAX_H3_NOISE_DRAW=comfy for the clip's own request
COMFY_REF = os.environ.get("T1490_COMFY_REF", "/home/smarton/fasth3/tt-metal/tt-project/t1490/comfy_ref1490.json")
DRAWS = []  # ("start" | "step", (latent_frames, latent_height, latent_width, audio_latents), tensors) of the clip's ComfyNoise calls
PASS_OF = {32: "small", 48: "full"}  # by latent height
MEANKF = ("2x",)  # task 1490 (the real one), arm K: the keyframe latents are the VAE posterior's mean, as the card's ComfyUI code takes them
SMALL = ("se", "sl", "me", "ml", "sh")  # one pass at a small pass's size from the small pass's inputs (task 1324: me, ml)
UPSCALE = {"2b": "bicubic", "2q": "bicubic"}  # the other two-pass arms: learned
USHOT = ()  # task 1490: no decode of the hand-off latent
SCALE_OF = {"2m": "5/6", "2s": "1/2"}  # the small pass's size; the other two-pass arms: 2/3
DENOISE_OF = {"2d": "0.5"}  # the refine's denoise (policy: above 0 and at most 0.5; 0.3 when unset)
STEPS_OF = {"2t": 12}  # the small pass's forwards, whatever the token's f<n> says
HALF_LATENT = (24, 42)  # the small pass at 1/2 size, 672x384
PUTBACK = ("2f",)  # the clean full-size start-picture latent put back at latent frame 0 before the refine
HOLD_COUNT = {"2u": 4, "2v": 2}  # the small pass's forwards that see the hold; the other hold arms: all of them
HOLD, HOLD_FULL, HOLD_SMALL = ("sh", "2h", "2k"), ("2a", "2l"), ("2j", "2u", "2v")  # task 1490: the clean-keyframe switch; the first-latent hold  # the learned two-pass arms also decode their hand-off latent (the rule's U)
SMALL_SIZE, SMALL_LATENT, FULL_LATENT = (896, 512), (32, 56), (48, 84)  # (width, height); latent (height, width)
MID_SIZE, MID_LATENT = (1120, 640), (40, 70)  # task 1324, rule addition A1: the candidate size, 5/6 of the full size
SIZE_OF = {"se": (SMALL_SIZE, SMALL_LATENT), "sl": (SMALL_SIZE, SMALL_LATENT), "me": (MID_SIZE, MID_LATENT), "ml": (MID_SIZE, MID_LATENT),
           "sh": (SMALL_SIZE, SMALL_LATENT)}  # fmt: skip
FAMILY = {**{a: "two" for a in TWO}, "se": "small", "sl": "small", "me": "mid", "ml": "mid", "lc": "eu",
          "sh": "smallh", "2h": "twoh", "2a": "twoa", "2l": "twoa", "2m": "twom", "2k": "twoh", "2s": "twos", "2j": "twoj", "2u": "twoj", "2v": "twoj"}  # arms that share compiled shapes
REFINE = 3
# task 1106's L1344 (task 1104's request): the card's recipe as one request; MINIMAX_H3_LOWRES_STEPS = the forwards
TWO_PASS = {"MINIMAX_H3_LOWRES_SCALE": "2/3", "MINIMAX_H3_REFINE_STEPS": str(REFINE), "MINIMAX_H3_LOWRES_UPSCALE": "learned"}
TREE_4X8 = (18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736,
            56832, 61184, 66048)  # fmt: skip
LADDER = tuple(sorted(set(TREE_4X8) | set(range(20480, 70000, 2048)) | {76800, 77824, 120320}))
REQUEST_KEYS = ("H3_SOL_DENSE_JOB", "MINIMAX_H3_LOWRES_STEPS", "MINIMAX_H3_SAMPLER", "MINIMAX_H3_LOWRES_SCALE",
                "MINIMAX_H3_REFINE_STEPS", "MINIMAX_H3_REFINE_DENOISE", "MINIMAX_H3_LOWRES_UPSCALE",
                "MINIMAX_H3_LOWRES_KEYFRAME_CLEAN", "MINIMAX_H3_FIRST_LATENT_HOLD", "MINIMAX_H3_PROMPT_KEYFRAMES",
                "MINIMAX_H3_NOISE_DRAW")
WIDTH, HEIGHT = 1344, 768
KEEP = ("packed sequence", "adaLN tables", "program cache misses", "denoise breakdown", "VAE decode profile",
        "attention: ", "anchors=", "keyframe", "prompt encode", "ignored", "T1490", "low-res", "lowres", "LoFi",
        "fidelity", "step cache", "skipped", "sampler", "trace", "recaptur", "refine", "upscale", "does not run",
        "one pass")  # fmt: skip


def _record_comfy_noise():
    """Task 1490 (the real one), arm C: every ComfyNoise.start and every step's noise rows go on DRAWS. The refine
    pass's start runs on the pipeline's helper thread, so the wrappers only append to the list."""
    start0, steps0 = pm.ComfyNoise.start, pm.ComfyNoise.steps

    def start(self, *size):
        video, audio = start0(self, *size)
        DRAWS.append(("start", size, (video.clone(), audio.clone())))
        return video, audio

    def steps(self, *size):
        rows0 = steps0(self, *size)

        def rows(shape):
            noise = rows0(shape)
            DRAWS.append(("step", size, noise))
            return noise

        return rows

    pm.ComfyNoise.start, pm.ComfyNoise.steps = start, steps


_record_comfy_noise()


def _comfy_sha(rows, size, video):
    """The first 16 hex of the sha256 of a draw's rows in ComfyUI's layout: the picture [1, 24, T, H, W], the sound
    [1, 32, 2, T]. size = (latent frames, latent height, latent width, audio latents)."""
    if video:
        t = unpatchify_video_tokens(rows, size[0], size[1], size[2], 24, (1, 2, 2))
    else:
        t = unpack_audio_tokens(rows, size[3]).permute(1, 0, 2)[None]
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def comfy_draws(seed):
    """Task 1490 (the real one), arm C: the draws on DRAWS a pass (small: latent height 32, full: 48) as hashes, set
    beside comfy_ref1490.json's for the seed. Returns (the hashes a pass, all equal, what differs)."""
    passes, bad, out = {}, [], {}
    for kind, size, value in list(DRAWS):
        size = tuple(int(x) for x in size)
        p = passes.setdefault(PASS_OF.get(size[1], f"latent height {size[1]}"), {"size": size, "start": [], "step": []})
        p[kind].append(value)
        if p["size"] != size and f"two sizes in one pass: {p['size']} and {size}" not in bad:
            bad.append(f"two sizes in one pass: {p['size']} and {size}")
    for name, p in passes.items():
        size, got = p["size"], {"size": list(p["size"])}
        if len(p["start"]) != 1:
            bad.append(f"{name}: {len(p['start'])} start draws")
        if p["start"]:
            got["start_video"] = _comfy_sha(p["start"][0][0], size, True)
            got["start_audio"] = _comfy_sha(p["start"][0][1], size, False)
        if len(p["step"]) % 2:
            bad.append(f"{name}: {len(p['step'])} step tensors, not video and audio pairs")
        got["step_draws"] = [[_comfy_sha(v, size, True), _comfy_sha(a, size, False)]
                             for v, a in zip(p["step"][0::2], p["step"][1::2])]  # a step asks for its video rows, then its audio rows
        out[name] = got
    try:
        ref = json.load(open(COMFY_REF))["seeds"][str(seed)]
    except Exception as e:  # noqa: BLE001
        ref = {}
        bad.append(f"no reference for seed {seed} in {COMFY_REF}: {type(e).__name__}: {e}"[:200])
    for name in ("small", "full"):
        got, want = out.get(name), ref.get(name)
        if got is None:
            bad.append(f"{name}: nothing recorded")
        elif want is None:
            bad.append(f"{name}: no reference")
        else:
            for k in ("start_video", "start_audio"):
                if got.get(k) != want.get(k):
                    bad.append(f"{name} {k} {got.get(k)}, reference {want.get(k)}")
            mine, theirs = got["step_draws"], [list(x) for x in want.get("step_draws", [])]
            if mine != theirs:
                first = next((i for i, (x, y) in enumerate(zip(mine, theirs)) if x != y), min(len(mine), len(theirs)))
                bad.append(f"{name} step_draws: {len(mine)} pairs, reference {len(theirs)}, first difference at pair {first}")
    bad += [f"{name}: a pass the reference does not have" for name in out if name not in ("small", "full")]
    return out, not bad, "; ".join(bad)


def served_env(c):
    env = {}
    if c["kind"] in ("first+last", "reference"):  # serving sets no per-request switch for an ErosMax stream clip or reference job
        return env
    cells, cell = SERVED_DENSE.get(MODEL, {}), (c["kind"], c["forwards"])
    if cell in cells and (cells[cell] is None or c["dur"] > cells[cell]):
        env["H3_SOL_DENSE_JOB"] = "1"
    return env


def _applied(pipeline):
    out = {}
    try:
        b = pipeline._transformer.transformer_blocks[0]
    except Exception as e:  # noqa: BLE001
        return {"error": repr(e)[:200]}
    for name, read in (
        ("ff1_pins", lambda: b._ff1_pins is not None),
        ("use_fused_agmm", lambda: bool(b.use_fused_agmm)),
        ("ff1_fidelity", lambda: str(b.ff1_compute_kernel_config.math_fidelity)),
        ("qkv_fidelity", lambda: str(b.attn.qkv_compute_kernel_config.math_fidelity)),
        ("sdpa_fidelity", lambda: str(b.attn.sdpa_matmul_fidelity)),
    ):
        try:
            out[name] = read()
        except Exception as e:  # noqa: BLE001
            out[name] = "unread: " + repr(e)[:120]
    return out


def _term(signum, frame):
    raise KeyboardInterrupt("SIGTERM")


def _append(name, rec):
    with open(ROOT / name, "a") as f:
        f.write(json.dumps({"job": JOB, "label": LABEL, **rec}) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _host():
    mem = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        if k in ("MemFree", "MemAvailable"):
            mem[k] = round(int(v.split()[0]) / 2**20, 1)
    return {**mem, "load1": os.getloadavg()[0]}


def _crc(frames):
    return f"{zlib.crc32(memoryview(np.ascontiguousarray(frames)).cast('B')):08x}"


def _numbers(profile):
    if not isinstance(profile, dict):
        return None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in profile.items() if isinstance(v, (int, float, str))}


def last_frame_rgb(path):
    """The last frame of a planar yuv420p dump (BT.601, limited range) as 8-bit RGB: task 1205's function."""
    size = HEIGHT * 3 // 2 * WIDTH
    m = np.memmap(path, np.uint8, "r")
    n = m.size // size
    assert n and m.size == n * size, f"{path}: {m.size} bytes is no whole number of {WIDTH}x{HEIGHT} yuv420p frames"
    f = np.array(m[(n - 1) * size:n * size]).reshape(HEIGHT * 3 // 2, WIDTH)
    q = HEIGHT // 4  # a chroma plane is HEIGHT/2 x WIDTH/2 bytes = HEIGHT/4 rows of the planar frame
    y = (f[:HEIGHT].astype(np.float32) - 16.0) * (255.0 / 219.0)
    u, v = ((np.asarray(Image.fromarray(f[HEIGHT + i * q:HEIGHT + (i + 1) * q].reshape(HEIGHT // 2, WIDTH // 2)).resize(
        (WIDTH, HEIGHT), Image.BILINEAR), np.float32) - 128.0) * (255.0 / 224.0) for i in (0, 1))
    rgb = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), n - 1


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def clip_of(token):
    # task 1249: f<small forwards>r<full forwards> names a split of the two-pass arm (r2 or r3; no r = the card's 3)
    # task 1260: -w2 a second warm-up, -c1..-c4 the clips of a chain
    full, pert, redraw = token, None, None
    mn = re.fullmatch(r"(.+)-n([23])", token)  # task 1490 (the real one): the step-noise redraw of Addendum 15
    if mn:
        token, redraw = mn.group(1), {"cell": "n" + mn.group(2), "k": int(mn.group(2)) - 1}
    mp = re.fullmatch(r"(.+)-p([13])([ab])", token)  # task 1480: the start-noise change of Addendum 14
    if mp:
        token, cell = mp.group(1), "p" + mp.group(2) + mp.group(3)
        pert = {"cell": cell, "e": int(mp.group(2)) / 100, "k": ("p1a", "p1b", "p3a", "p3b").index(cell) + 1}
    m = re.fullmatch(r"(ex4|ex1|ex2)(s|fl)-10-f(3|4|6|8)(?:r(2|3))?-(eu|2p|2e|2b|2q|se|sl|lc|me|ml|sh|2h|2a|2l|2m|2k|2f|2d|2s|2t|2j|2u|2v|2x|2c)-s(\d+)(-w2?|-wr|-c[1-4])?", token)
    assert m, f"bad plan token {token}"
    case, shape, forwards, arm, seed = m.group(1), m.group(2), int(m.group(3)), m.group(5), int(m.group(6))
    refine = int(m.group(4) or REFINE)
    assert arm in TWO or not m.group(4), f"{token}: a refine count goes with the two-pass arm only"
    fr = os.environ["T1490_FRAMES"]  # follow-up cells: the pictures of the token's case
    assert (shape == "r") == REF, f"{token}: a reference clip runs under a ...ref label only"
    files = {
        "s": {"image": f"{fr}/{case}-first.png"},
        "fl": {"image": f"{fr}/{case}-first.png", "last_image": f"{fr}/{case}-last.png"},
        "r": {"reference": os.environ.get("T1490_REFPIC")},
    }[shape]
    tail = m.group(7) or ""
    assert not pert or (arm == "2p" and not tail), f"{full}: the start-noise change goes with a plain arm 2p clip only"
    assert not redraw or (arm == "2p" and not tail and not pert), f"{full}: the step-noise redraw goes with a plain arm 2p clip only"
    if pert:  # four independent draws a seed, each from a generator of its own
        pert["g_seed"] = 149000000 + 100 * seed + pert["k"]
    chain = int(tail[2:]) if tail.startswith("-c") else 0
    base = token[:len(token) - len(tail)]
    assert not chain or shape == "fl", f"{token}: a chain is of first+last-frame clips"
    prev = f"{LABEL}-{base}-c{chain - 1}" if chain > 1 else None
    if prev:  # made from the previous clip's lossless frames just before the request
        files["image"] = str(ROOT / f"{LABEL}-{token}.start.png")
    return {"name": f"{LABEL}-{full}", "token": full, "pert": pert, "redraw": redraw, "case": case, "shape": shape, "dur": 10,
            "kind": {"s": "image", "fl": "first+last", "r": "reference"}[shape], "frames": policy.get_num_frames(10),
            "forwards": forwards, "refine": refine, "arm": arm, "seed": seed, "files": files,
            "warmup": tail.startswith("-w"), "chain": chain, "base": base, "prev": prev}  # fmt: skip


def change_start_noise(n, pert):
    """Task 1490 (the real one), Addendum 14: n' = (n + e s g) / sqrt(1 + e^2), with s the measured std of the
    picture start noise n and g a standard Gaussian of n's shape from a generator of its own. Returns n' and its record."""
    e = pert["e"]
    g = torch.randn(n.shape, generator=torch.Generator().manual_seed(pert["g_seed"]), dtype=n.dtype)
    s_n = float(n.std())
    changed = ((n + e * s_n * g) / (1.0 + e * e) ** 0.5).to(n.dtype)
    sha = lambda x: hashlib.sha256(x.float().numpy().tobytes()).hexdigest()[:16]  # noqa: E731
    return changed, {
        "cell": pert["cell"], "e": e, "g_seed": pert["g_seed"], "shape": list(n.shape), "std": round(s_n, 6),
        "std_changed": round(float(changed.std()), 6),
        "corr": round(float(torch.corrcoef(torch.stack([n.flatten().double(), changed.flatten().double()]))[0, 1]), 6),
        "video_unchanged": sha(n), "g": sha(g)}  # fmt: skip


def plan_check1490():
    """CPU only, no device (run1490.sh with T1490_COLLECT=2 calls it directly): the plan's tokens (six arm 2c clips,
    seeds 44, 43, 42, 45, 46, 47) and, a seed, the tree's ComfyNoise draws of both passes through this file's recorder
    and hashes against comfy_ref1490.json (the sizes are the reference's; the small pass draws 7 steps, the full 2)."""
    clips = [clip_of(t) for t in PLAN]
    assert len({c["name"] for c in clips}) == len(clips), "a token twice"
    ref = json.load(open(COMFY_REF))["seeds"]
    for c in clips:
        assert c["arm"] == "2c" and c["case"] == "ex4" and c["shape"] == "s" and c["forwards"] == 8, c["token"]
        assert not c["pert"] and not c["redraw"] and c["refine"] == 3 and not c["warmup"], c["token"]
        assert c["seed"] in (44, 43, 42, 45, 46, 47), c["token"]
        DRAWS.clear()
        noise = pm.ComfyNoise(c["seed"], 24, 32, (1, 2, 2))
        for name, pairs in (("small", 7), ("full", 2)):
            want = ref[str(c["seed"])][name]
            size = (want["video_shape"][2], want["video_shape"][3], want["video_shape"][4], want["audio_shape"][3])
            assert PASS_OF.get(size[1]) == name and len(want["step_draws"]) == pairs, (c["token"], name, size)
            start, rows = noise.start(*size), noise.steps(*size)
            for _ in range(pairs):
                for s in start:  # a step asks for its video rows, then its audio rows
                    rows(s.shape)
        got, ok, what = comfy_draws(c["seed"])
        DRAWS.clear()
        assert ok, (c["token"], what)
        print(f"plan {c['name']}: seed {c['seed']}, arm 2c: start noise and step noise of the small pass "
              f"{got['small']['size']} ({len(got['small']['step_draws'])} steps) and the full pass {got['full']['size']} "
              f"({len(got['full']['step_draws'])} steps) equal comfy_ref1490.json's")
    assert sorted(c["seed"] for c in clips) == [42, 43, 44, 45, 46, 47], [c["seed"] for c in clips]
    print(f"plan check ok: {len(clips)} clips, arm 2c, seeds {[c['seed'] for c in clips]}")


@pytest.mark.parametrize(("mesh_device", "device_params"), GALAXY_MESHES[:1], indirect=["mesh_device", "device_params"])
def test_t1490(mesh_device):
    signal.signal(signal.SIGTERM, _term)
    ROOT.mkdir(parents=True, exist_ok=True)
    cases = json.load(open(os.environ["T1490_CASES"]))
    clips = [(clip_of(t), True) for t in PLAN] + [(clip_of(t), False) for t in OPT]
    assert clips, "no plan"
    for c, _ in clips:
        for k, f in c["files"].items():
            if k == "image" and c["prev"]:
                continue  # a chain clip's start picture is made when its turn comes
            assert f and Path(f).exists(), f"{c['name']}: no picture for {k}"
            if k != "reference":
                with Image.open(f) as im:
                    assert im.size == (WIDTH, HEIGHT), (f, im.size)
    for k in REQUEST_KEYS:
        assert k not in os.environ, f"{k} is a per-request switch here: unset it at load"
    for k in LOAD_KEYS:
        assert k in os.environ, f"load switch {k} is not set"
    assert os.environ.get("H3_SOL_ATTN") == "0", "serving loads these modes with H3_SOL_ATTN=0"
    assert Path(os.environ["MINIMAX_H3_LOWRES_UPSCALER"]).exists(), "no upscaler file"
    switches = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("MINIMAX_H3_", "H3_", "LTX_", "T1490_", "TT_DIT_"))}

    cached = []
    load0 = pm.cache.load_model

    def load(tt_model, **kw):  # the transformer's cached weights load as a cache hit or the job fails: no leaf is built
        sub, get0 = str(kw.get("subfolder", "")), kw.get("get_torch_state_dict")
        if not (sub.startswith("transformer") or sub.startswith("comfy_pruned")) or get0 is None or tt_model.is_loaded():
            return load0(tt_model, **kw)
        entry = {"subfolder": sub, "cache": "read"}

        def get():
            entry["cache"] = "miss"
            _append("setup.jsonl", {"kind": "transformer cache miss", **entry})
            raise RuntimeError(f"T1490 the cached weights of {sub} did not load as a cache hit: nothing converted, nothing written")

        kw["get_torch_state_dict"], kw["create_cache"] = get, False
        t1 = time.time()
        out = load0(tt_model, **kw)
        entry["load_s"] = round(time.time() - t1, 1)
        cached.append(entry)
        logger.info("T1490 transformer weights " + json.dumps(entry))
        return out

    pm.cache.load_model = load  # stays for the whole process: a later reload must not write either
    t0 = time.perf_counter()
    if REF:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("text_encoder", "vae", "audio_vae"), task="ref2va",
            vae_output_type="yuv420", warmup=False)  # fmt: skip
        pipeline.trace_audio, pipeline._warming_audio_trace = False, True  # the ref2va worker decodes audio eagerly
    else:
        pipeline = MiniMaxH3Pipeline.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir("transformer", "text_encoder", "vae", "audio_vae"),
            task="t2va", vae_output_type="yuv420", warmup=False, bucket_ladder=LADDER)  # fmt: skip
        trace_audio = pipeline.trace_audio
        pipeline._warming_audio_trace, pipeline.trace_audio = trace_audio, False
    load_s = round(time.perf_counter() - t0, 1)
    weights, vae = pipeline._lowres_weights(), pipeline._vae
    assert pipeline._latent_upscaler is not None, "the learned latent upscaler was not built at load"
    try:
        preset = pipeline._sol_preset()
    except Exception as e:  # noqa: BLE001
        preset = "unread: " + repr(e)[:120]
    def _try(read):
        try:
            return read()
        except Exception as e:  # noqa: BLE001
            return "unread: " + repr(e)[:120]

    _append("setup.jsonl", {
        "kind": "load", "load_s": load_s, "weights": weights, "task": "ref2va" if REF else "t2va",
        "transformer_file": str(getattr(pipeline, "transformer_file", None)), "transformer_cache": cached or None,
        "dit_weight_mode": _try(pipeline._dit_weight_mode), "trace_denoise": _try(lambda: pipeline.trace_denoise),
        "switches": switches, "load_keys": list(LOAD_KEYS),
        "requested_sol": _try(lambda: str(pipeline._requested_sol_schedule())),
        "sol_schedule": str(getattr(pipeline, "_sol_schedule", None)), "sol_preset": preset,
        "sampler_lcm_default": _try(lambda: repr(dict(policy.SAMPLER_LCM_DEFAULT))[:400]),
        "lowres_defaults": _try(lambda: [[str(k[0])[:12], *k[1:]] for k in pm.LOWRES_DEFAULTS]),
        "video_shift": _try(lambda: pipeline.video_shift), "audio_shift": _try(lambda: pipeline.audio_shift),
        "host": _host(), "applied": _applied(pipeline),
        "adaln_curve": _try(lambda: bool(getattr(pipeline._transformer, "adaln_curve", False))),
        "step_cache_serves": _try(lambda: bool(pipeline._step_cache_serves())),
        "dynamic_length": _try(lambda: bool(pipeline.dynamic_length)),
    })  # fmt: skip
    assert weights == getattr(policy, FILES[MODEL]), weights

    req, held, clock = {}, {}, {"t0": 0.0}
    cur = {"small": False, "ushot": False, "name": "", "picture": None, "latent": SMALL_LATENT}  # task 1324: the clip the hooks act for
    build0, draw0, dense0 = pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step
    decode0, capture0 = pipeline._decode_video, ttnn.begin_trace_capture
    refine0 = pipeline._refine_schedulers
    canvas0, prompt0, handoff0 = pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pm.lowres_handoff_rows
    posterior0 = cond.sample_posterior

    def posterior(moments, seed=cond.MINIMAX_H3_KEYFRAME_ENCODE_SEED):
        # Task 1490 (the real one), arm K (token 2x): encode_keyframes calls sample_posterior by its module name; for
        # this arm the keyframe latent is the posterior's mean (ComfyUI's H3 VAE encode), not our seed-42 draw. Every
        # arm records the call, so the as-served twin shows the draw it kept.
        z = posterior0(moments, seed=seed)
        mean = moments.chunk(2, dim=1)[0]
        as_mean = cur.get("arm") in MEANKF
        try:
            req.setdefault("keyframe_posterior", []).append({
                "moments": list(moments.shape), "mean_taken": as_mean,
                "draw_minus_mean_abs": round(float((z.float() - mean.float()).abs().mean()), 6),
                "mean_abs": round(float(mean.float().abs().mean()), 6),
            })  # fmt: skip
        except Exception as e:  # noqa: BLE001  the record only
            req["keyframe_posterior_unread"] = repr(e)[:120]
        return mean if as_mean else z

    cond.sample_posterior = posterior

    def canvas(height, width):  # task 1324: a small arm's 896x512 is not a served size; it is rendered as asked
        if cur["small"]:
            req["canvas_asked"] = [int(height), int(width)]
            return height, width
        return canvas0(height, width)

    def prompt_encode(flavor, prompt, keyframes):  # a small arm's prompt sees the full-size picture, as the two-pass request's does
        if cur["small"]:
            req["prompt_keyframe"] = [list(k.size) for k in keyframes] + [list(cur["picture"].size)]
            keyframes = [cur["picture"]] * len(keyframes)
        return prompt0(flavor, prompt, keyframes)

    def handoff(*args, **kw):  # the small pass's final rows are kept; the return value is the rule's U latent
        small = args[0].detach().float().cpu().numpy()
        np.save(ROOT / f"{cur['name']}.small.npy", small)
        req["small_latent"] = {"shape": list(small.shape), "sha256": hashlib.sha256(small.tobytes()).hexdigest()[:16]}
        req["handoff_sigma"] = float(args[2])
        req["handoff_mode"] = str(args[10]) if len(args) > 10 else str(kw.get("mode"))
        out = handoff0(*args, **kw)
        clean = held.get("clean_full")  # the start picture's clean full-size rows (one latent frame), from scale_noise below
        if clean is not None and out.dim() == 2 and out.shape[0] >= clean.shape[0] and out.shape[1] == clean.shape[1]:
            try:
                a, b = out[:clean.shape[0]].detach().float().cpu().flatten(), clean.float().cpu().flatten()
                req["handoff_first_latent"] = {
                    "pcc": round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 5),
                    "mean_abs_diff": round(float((a - b).abs().mean()), 5), "mean_abs_clean": round(float(b.abs().mean()), 5)}
            except Exception as e:  # noqa: BLE001  the record only
                req["handoff_first_latent"] = {"unread": repr(e)[:120]}
        if cur.get("arm") in PUTBACK:
            assert clean is not None and out.dim() == 2 and out.shape[1] == clean.shape[1], "put-back arm: no clean full-size block"
            out = out.clone()
            out[:clean.shape[0]] = clean.to(out.dtype)
            req["putback"] = {"rows": int(clean.shape[0]),
                              "sha256": hashlib.sha256(clean.float().cpu().numpy().tobytes()).hexdigest()[:16]}
        held["handoff"] = out.detach().clone()
        req["handoff_latent"] = {"shape": list(out.shape),
                                 "sha256": hashlib.sha256(out.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]}
        return out

    def refine():
        got = refine0()
        if got is not None:
            req["refine_video_sigmas"] = [round(float(x), 5) for x in got[0].sigmas]
            req["refine_audio_sigmas"] = [round(float(x), 5) for x in got[1].sigmas]
        return got

    def capture(*args, **kw):
        req.setdefault("trace_captures", []).append(round(time.perf_counter() - clock["t0"], 2))
        return capture0(*args, **kw)

    def build(num_inference_steps):
        scheduler, audio_scheduler = build0(num_inference_steps)
        req["video_sigmas"] = [round(float(x), 5) for x in scheduler.sigmas]
        req["audio_sigmas"] = [round(float(x), 5) for x in audio_scheduler.sigmas]
        noise0 = scheduler.scale_noise

        def scale_noise(sample, timestep, noise):
            # task 1490: the keyframe rows' noising (t = MINIMAX_H3_KEYFRAME_NOISE_AUG; the canvas is noised at the
            # schedule's first timestep): every arm records the call.
            if not (isinstance(timestep, float) and timestep == pm.MINIMAX_H3_KEYFRAME_NOISE_AUG):
                return noise0(sample, timestep, noise)
            out = noise0(sample, timestep, noise)
            call = {"rows": list(sample.shape), "as_encoded": out is sample}
            full_block = FULL_LATENT[0] * FULL_LATENT[1] // 4
            if sample.dim() == 2 and sample.shape[0] in (full_block, 2 * full_block):  # the full-size request's keyframe rows
                held["clean_full"] = sample[:full_block].detach().clone()
            try:
                call["rows_sha256"] = hashlib.sha256(sample.float().numpy().tobytes()).hexdigest()[:16]
                call["out_sha256"] = hashlib.sha256(out.float().numpy().tobytes()).hexdigest()[:16]
            except Exception as e:  # noqa: BLE001  the record only
                call["unread"] = repr(e)[:120]
            req.setdefault("keyframe_noise", []).append(call)
            return out

        scheduler.scale_noise = scale_noise
        return scheduler, audio_scheduler

    def draw(generator, **kw):
        small = cur["small"] and (kw["latent_height"], kw["latent_width"]) == cur["latent"]
        if small:  # the two-pass request's own draw (full size), then the pipeline's cut to the small pass's size
            n, asked = len(kw["condition_latent_shapes"]), dict(kw)
            kw = {**kw, "condition_latent_shapes": ((1, *FULL_LATENT),) * n,
                  "latent_height": FULL_LATENT[0], "latent_width": FULL_LATENT[1]}
        out = draw0(generator, **kw)
        pert = cur.get("pert")
        if pert and "noise_sha256" not in req:  # task 1490 (the real one): the request's first draw only; the refine draw stays
            changed, req["start_noise_change"] = change_start_noise(out[1], pert)
            out = (out[0], changed, out[2])
        req.setdefault("noise_sha256", []).append({
            "video": hashlib.sha256(out[1].float().numpy().tobytes()).hexdigest()[:16],
            "audio": hashlib.sha256(out[2].float().numpy().tobytes()).hexdigest()[:16]})  # fmt: skip
        if small:
            cut = (kw["latent_channels"], kw["patch_size"], *cur["latent"])
            cond = None if out[0] is None else pm.lowres_noise_rows(out[0], n, *FULL_LATENT, *cut)
            video = pm.lowres_noise_rows(out[1], kw["num_latent_frames"], *FULL_LATENT, *cut)
            req["small_noise"] = {"video_sha256": hashlib.sha256(video.float().numpy().tobytes()).hexdigest()[:16],
                                  "video_shape": list(video.shape), "cond_shape": None if cond is None else list(cond.shape),
                                  "asked_latent": [asked["latent_height"], asked["latent_width"]]}
            out = (cond, video, out[2])
        return out

    def dense_step(step, first_stage=False, **kw):
        out = dense0(step, first_stage, **kw)
        req.setdefault("dense_steps", []).append(bool(out))
        req.setdefault("first_stage", []).append(bool(first_stage))
        return out

    def decode(vae_, rows, *args, **kw):
        held["rows"] = rows
        out = decode0(vae_, rows, *args, **kw)
        if cur["ushot"] and held.get("handoff") is not None and "u" not in held:
            # the rule's U: the same decode of the hand-off latent (the upscaler's output), before any refine forward
            req["decode_profile_clip"] = _numbers(getattr(vae_, "last_decode_profile", None))
            t1 = time.perf_counter()
            try:
                ncond = int(args[3])
                up = held["handoff"].to(rows.dtype)
                assert up.shape == rows[ncond:].shape, (list(up.shape), list(rows.shape), ncond)
                u = decode0(vae_, torch.cat([rows[:ncond], up]), *args)
                held["u"] = (u.numpy() if hasattr(u, "numpy") else np.asarray(u)).copy()
            except Exception as e:  # noqa: BLE001  the clip itself is kept
                req["u_error"] = f"{type(e).__name__}: {e}"[:300]
            req["u_decode_s"] = round(time.perf_counter() - t1, 3)
        return out

    gen0 = pm.MiniMaxH3Scheduler.lcm_noise_generator  # seeds x + 1 (scheduler.py)

    def lcm_gen(x):  # task 1490 (the real one), Addendum 15: a redraw clip's step-noise generators are seeded x + 1 + k
        k = (cur.get("redraw") or {}).get("k", 0)
        req.setdefault("step_noise", []).append({"asked": int(x), "k": k, "seed": int((x + 1 + k) % 2**64)})
        return gen0(x + k)

    pm.MiniMaxH3Scheduler.lcm_noise_generator = staticmethod(lcm_gen)  # the pipeline's three calls read the class
    pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build, draw, dense_step
    pipeline._decode_video, ttnn.begin_trace_capture = decode, capture
    pipeline._refine_schedulers = refine
    pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pm.lowres_handoff_rows = canvas, prompt_encode, handoff
    stopped, errors, ran, warmed = [], [], [], {}

    def out_of_time(name, need):
        if time.time() + need > DEADLINE:
            stopped.append(f"{name}: {need:.0f} s needed, {DEADLINE - time.time():.0f} s left")
            return True
        return False

    def render(c):
        name, forwards = c["name"], STEPS_OF.get(c["arm"], c["forwards"])
        steps, marks, lines = [], {}, []

        def on_event(event):
            now, kind = time.perf_counter(), type(event).__name__
            if kind == "DenoiseStep":
                last_t = steps[-1] if steps else marks.get("denoising", [t])[0]
                steps.append(now)
                _append("progress.jsonl", {"name": name, "step": len(steps), "step_s": round(now - last_t, 3)})
            elif kind in ("SectionStart", "SectionEnd"):
                marks.setdefault(event.name, []).append(now)

        sink = logger.add(
            lambda m: lines.append(m.record["message"][:300]) if any(k in m.record["message"] for k in KEEP) else None,
            level="INFO")  # fmt: skip
        keys, notes = {}, {}
        if c["prev"]:
            rgb, last = last_frame_rgb(ROOT / f"{c['prev']}.yuv")
            Image.fromarray(rgb).save(c["files"]["image"])
            notes["image"] = {"from": f"frame {last} (the last) of {c['prev']}.yuv", "why": "clip %d of the chain starts "
                              "from the last frame of the same arm's clip %d, from its lossless frames (BT.601 limited "
                              "range to RGB, chroma bilinear, 8 bits)" % (c["chain"], c["chain"] - 1)}  # fmt: skip
        elif "image" in c["files"]:
            notes["image"] = {"from": Path(c["files"]["image"]).name, "why": "the case's first picture (first.jpg fitted "
                              "to 1344x768)" + (": clip 1 of the chain" if c["chain"] else "")}  # fmt: skip
        if "last_image" in c["files"]:
            notes["last_image"] = {"from": Path(c["files"]["last_image"]).name, "why": "the case's last picture (last.jpg "
                                   "fitted to 1344x768) for every clip: sulphur's reference stream client sends the same "
                                   "request body with each chain clip (peer data, not checked)"}  # fmt: skip
        for k, f in c["files"].items():
            if k in notes:
                notes[k]["sha256"] = _sha(f)
            img = Image.open(f).convert("RGB")
            if k == "reference":
                keys["references"] = [MiniMaxH3Reference(image=img)]
            else:
                keys[k] = img
        env = {**served_env(c), "MINIMAX_H3_SAMPLER": ARMS[c["arm"]], "MINIMAX_H3_PROMPT_KEYFRAMES": "0"}
        two, small_arm = c["arm"] in TWO, c["arm"] in SMALL
        upscale = UPSCALE.get(c["arm"], "learned") if two else None
        if two:
            env.update(TWO_PASS, MINIMAX_H3_LOWRES_STEPS=str(forwards), MINIMAX_H3_REFINE_STEPS=str(c["refine"]),
                       MINIMAX_H3_LOWRES_UPSCALE=upscale)  # fmt: skip
        if c["arm"] in SCALE_OF:
            env["MINIMAX_H3_LOWRES_SCALE"] = SCALE_OF[c["arm"]]
        if c["arm"] in DENOISE_OF:
            env["MINIMAX_H3_REFINE_DENOISE"] = DENOISE_OF[c["arm"]]
        if c["arm"] in HOLD:
            env["MINIMAX_H3_FIRST_LATENT_HOLD"] = "1"
        if c["arm"] in HOLD_FULL:
            env["MINIMAX_H3_FIRST_LATENT_HOLD"] = "full"
        if c["arm"] in HOLD_SMALL:
            env["MINIMAX_H3_FIRST_LATENT_HOLD"] = "small" + (f":{HOLD_COUNT[c['arm']]}" if c["arm"] in HOLD_COUNT else "")
        if c["arm"] in COMFY:  # set with the request's other switches just below, popped in the call's finally
            env["MINIMAX_H3_NOISE_DRAW"] = "comfy"
        (w, h), lat = SIZE_OF[c["arm"]] if small_arm else ((WIDTH, HEIGHT), FULL_LATENT)
        ran_forwards = forwards + (c["refine"] if two else 0)
        for k in REQUEST_KEYS:
            os.environ.pop(k, None)
        os.environ.update(env)
        asked = forwards + 1
        req.clear()
        held.clear()
        DRAWS.clear()
        cur.update(small=small_arm, ushot=c["arm"] in USHOT, name=name, picture=keys.get("image"), latent=lat, arm=c["arm"], pert=c.get("pert"), redraw=c.get("redraw"))
        vae.last_decode_profile = None
        host, error, out = _host(), None, None
        prompt = cases[c["case"]]["video_prompt"]
        t = clock["t0"] = time.perf_counter()
        try:
            out = pipeline(prompt, seed=c["seed"], on_event=on_event, num_inference_steps=asked, num_frames=c["frames"],
                           height=h, width=w, **keys)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            error = e
        finally:
            end = time.perf_counter()
            logger.remove(sink)
            for k in REQUEST_KEYS:
                os.environ.pop(k, None)
        start = marks.get("denoising", [t])[0]
        flags, first = req.get("dense_steps", []), req.get("first_stage", [])
        low = next((re.search(r"low-res first stage: (\d+) of (\d+) forwards at latent (\d+x\d+)", x) for x in lines
                    if "low-res first stage" in x), None)  # fmt: skip
        schedule = getattr(pipeline, "_sol_schedule", None)
        anchors = {"image": ("first",), "first+last": ("first", "last"), "reference": ()}[c["kind"]]
        try:
            step_cache_default = policy.step_cache_default(asked, pm.video_latent_num_frames(c["frames"]), weights,
                                                           keyframe_anchors=anchors)  # fmt: skip
        except Exception as e:  # noqa: BLE001
            step_cache_default = "unread: " + repr(e)[:120]
        rec = {
            "name": name, "token": c["token"], "redraw": c.get("redraw"), "case": c["case"], "kind": c["kind"], "seconds": c["dur"],
            "seed": c["seed"], "forwards": forwards, "arm": c["arm"], "sampler": ARMS[c["arm"]], "request_env": env,
            "warmup": c["warmup"], "timed": not c["warmup"], "refine_forwards": c["refine"] if two else 0,
            "upscale_log": [x for x in lines if "upscale" in x or "refine" in x][:6],
            "size": [w, h], "upscale": upscale, "frames": c["frames"], "pictures": c["files"], "picture_notes": notes,
            "chain": c["chain"], "chain_prev": c["prev"], "arm_renders_before_in_process": warmed.get(c["arm"], 0),
            "prompt_encode": "reused" if any("prompt encode reused" in x for x in lines) else "paid",
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:12], "weights": weights,
            "lowres_forwards": int(low.group(1)) if low else 0, "lowres_latent": low.group(3) if low else None,
            "sol_schedule": str(schedule), "dense_flags": flags[-ran_forwards:], "first_stage_flags": first[-ran_forwards:],
            "step_cache_default": step_cache_default,
            "sampler_log": [x for x in lines if "sampler" in x][:4],
            "program_cache_misses": dict(getattr(pipeline, "last_program_cache_misses", {}) or {}),
            **req, "num_inference_steps": asked, "render_s": round(end - t, 3), "to_denoise_s": round(start - t, 3),
            "step_s": [round(y - x, 3) for x, y in zip([start, *steps], steps)],
            "sections_s": {n: round(sum(m[1::2]) - sum(m[0::2]), 3) for n, m in marks.items() if len(m) % 2 == 0},
            "decode_profile": _numbers(getattr(vae, "last_decode_profile", None)), "host": host, "log": lines[:80],
        }  # fmt: skip
        warnings = []
        if len(steps) != ran_forwards:
            warnings.append(f"{len(steps)} forwards ran, {ran_forwards} asked")
        learned_ran = any("learned latent upscale" in x for x in lines)
        if two and (not low or int(low.group(1)) != forwards or not any("refine pass" in x for x in lines)):
            warnings.append("the log does not show the low-res stage and the refine pass")
        if two and learned_ran != (upscale == "learned"):
            warnings.append(f"the learned upscale ran: {learned_ran}; the arm's upscale is {upscale}")
        if two and (req.get("handoff_sigma") != 0.0 or req.get("handoff_mode") != upscale):
            warnings.append(f"hand-off at sigma {req.get('handoff_sigma')}, mode {req.get('handoff_mode')}")
        if small_arm and (req.get("canvas_asked") != [h, w] or "small_noise" not in req or "handoff_sigma" in req):
            warnings.append(f"small arm: canvas {req.get('canvas_asked')}, small noise {'small_noise' in req}, "
                            f"hand-off {'handoff_sigma' in req}")
        if c["arm"] in USHOT and (held.get("u") is None or "u_error" in req):
            warnings.append(f"no decode of the hand-off latent: {req.get('u_error')}")
        if not two and low:
            warnings.append("a low-res stage ran in the one-pass clip")
        if bool(c.get("pert")) != ("start_noise_change" in req):
            warnings.append("the start-noise change does not match the cell")
        k = (c.get("redraw") or {}).get("k", 0)  # task 1490 (the real one): one generator a pass, seeded as the cell says
        # arm 2c: the request's generator and one a pass from ComfyNoise.steps, all three seeded seed + 1; the refine
        # pass's noise is ComfyNoise.start's, so the tree's own refine draw (the second noise_sha256) does not run
        gens = [c["seed"] + 1] * 3 if c["arm"] in COMFY else [c["seed"] + 1 + k, c["seed"] + 1001 + k]
        if two and ARMS[c["arm"]] == "lcm" and [x["seed"] for x in req.get("step_noise", [])] != gens:
            warnings.append(f"step-noise generators {req.get('step_noise')}, expected seeds {gens}")
        if len(req.get("noise_sha256", [])) != (2 if two and c["arm"] not in COMFY else 1):
            warnings.append(f"{len(req.get('noise_sha256', []))} noise draws")
        if (ARMS[c["arm"]] == "lcm") != any("sampler: lcm" in x for x in lines):
            warnings.append("the log's sampler line does not match the arm")
        # task 1490: one noising call for the request's keyframe rows and one for the low-res stage's; under the switch
        # the stage's rows skip the call (arm 2n) or come back as encoded (arm sn); the hold doubles the block
        low_latent = {"2s": HALF_LATENT}.get(c["arm"], MID_LATENT) if c["arm"] in SCALE_OF else SMALL_LATENT
        calls, block = req.get("keyframe_noise", []), low_latent[0] * low_latent[1] // 4
        if two and low and low.group(3) not in (f"{low_latent[0]}x{low_latent[1]}", f"{low_latent[1]}x{low_latent[0]}"):
            warnings.append(f"the low-res stage ran at latent {low.group(3)}, the arm's is {low_latent[0]}x{low_latent[1]}")
        if c["arm"] in PUTBACK and "putback" not in req:
            warnings.append("the put-back arm shows no put-back")
        if len(calls) != (2 if two else 1) or any(k["as_encoded"] for k in calls):
            warnings.append(f"keyframe noising calls: {[(k['rows'], k['as_encoded']) for k in calls]}")
        if c["arm"] in HOLD and not any(2 * block in k["rows"] for k in calls):
            warnings.append(f"the hold arm shows no doubled keyframe block: {[k['rows'] for k in calls]}")
        # arm A: the full-size request's block is doubled (2 x 1008 rows), the low-res stage's is single (448 rows)
        full_block = FULL_LATENT[0] * FULL_LATENT[1] // 4
        if c["arm"] in HOLD_FULL and not (any(2 * full_block in k["rows"] for k in calls)
                                          and any(block in k["rows"] for k in calls)
                                          and not any(2 * block in k["rows"] for k in calls)):
            warnings.append(f"arm A: the keyframe blocks are not 2 x {full_block} and {block} rows: {[k['rows'] for k in calls]}")
        # arm 2j (B6): the low-res stage's block is doubled, the full-size request's is single
        if c["arm"] in HOLD_SMALL and not (any(2 * block in k["rows"] for k in calls)
                                           and any(full_block in k["rows"] for k in calls)
                                           and not any(2 * full_block in k["rows"] for k in calls)):
            warnings.append(f"arm 2j: the keyframe blocks are not 2 x {block} and {full_block} rows: {[k['rows'] for k in calls]}")
        # arms 2u, 2v: the log names the forward after which the hold's block left the small pass; no other arm's does
        ends = [int(m.group(1)) for m in (re.search(r"hold ends after forward (\d+) of", x) for x in lines) if m]
        if ends != ([HOLD_COUNT[c["arm"]]] if c["arm"] in HOLD_COUNT else []):
            warnings.append(f"the hold ended after forwards {ends}, the arm's count is {HOLD_COUNT.get(c['arm'])}")
        if c["arm"] not in HOLD + HOLD_FULL + HOLD_SMALL and any(n in k["rows"] for k in calls for n in (2 * block, 2 * full_block)):
            warnings.append(f"an arm without the hold shows a doubled keyframe block: {[k['rows'] for k in calls]}")
        rec["warnings"] = warnings
        if c["arm"] in COMFY:  # after the timed part; a mismatch is recorded and printed, the job goes on
            try:
                rec["comfy_draws"], rec["comfy_draws_ok"], what = comfy_draws(c["seed"])
            except Exception as e:  # noqa: BLE001  the record only
                rec["comfy_draws"], rec["comfy_draws_ok"], what = {}, False, f"unread: {type(e).__name__}: {e}"[:300]
            if not rec["comfy_draws_ok"]:
                rec["comfy_draws_mismatch"] = what
            print(f"COMFY_DRAWS {c['token']} " + ("ok" if rec["comfy_draws_ok"] else f"MISMATCH {what}"), flush=True)
            DRAWS.clear()
        if error is not None:
            rec["error"] = f"{type(error).__name__}: {error}"[:600]
            _append("renders.jsonl", rec)
            raise error
        rows = held.get("rows")
        if rows is not None:
            try:
                rec["latent_sha256"] = hashlib.sha256(rows.float().numpy().tobytes()).hexdigest()[:16]
                rec["latent_shape"] = list(rows.shape)
                if small_arm:  # task 1324: set beside the two-pass clip's small latent (<name>.small.npy)
                    if rec["latent_shape"][0] != (74 if c["arm"] in HOLD else 73) * (lat[0] * lat[1] // 4):  # task 1324: the rows are not kept
                        warnings.append(f"small arm: {rec['latent_shape']} rows at the decode")
            except Exception as e:  # noqa: BLE001
                rec["latent_sha256"] = "unread: " + repr(e)[:120]
        rec.update(sampling_rate=int(out.sampling_rate), fps=float(out.fps))
        frames = out.video.numpy() if hasattr(out.video, "numpy") else np.asarray(out.video)
        frames.tofile(ROOT / f"{name}.yuv")
        rec["raw"] = {"shape": list(frames.shape), "dtype": str(frames.dtype)}
        rec["crc32"] = _crc(frames)
        if held.get("u") is not None:  # task 1324: the hand-off latent decoded (the rule's arm U), no refine
            held["u"].tofile(ROOT / f"{name}.u.yuv")
            rec["u_raw"] = {"shape": list(held["u"].shape), "dtype": str(held["u"].dtype)}
            rec["u_crc32"] = _crc(held["u"])
            if rec["u_crc32"] == rec["crc32"] or rec["u_raw"]["shape"] != rec["raw"]["shape"]:
                warnings.append("the decode of the hand-off latent equals the clip or differs in shape")
        wave = out.audio[0].detach().cpu().float().numpy()
        np.save(ROOT / f"{name}.aud.npy", wave)
        _append("renders.jsonl", rec)
        kept = {k: v for k, v in rec.items() if k != "log"}
        kept["attention_log"] = [x for x in lines if "attention: " in x][:6]
        tmp = ROOT / f"{name}.json.tmp"
        tmp.write_text(json.dumps(kept, indent=1))
        os.replace(tmp, ROOT / f"{name}.json")
        logger.info(f"T1490 kept {name}: {rec['render_s']} s, steps {rec['step_s']}, captures {req.get('trace_captures')}")

    compiled, skipped, bad_arms = set(), [], set()  # task 1490: bad_arms, the arms a clip of which raised

    def need_of(c):
        # task 1249: a split changes no tensor shape, only the count of forwards; task 1324: nor does the sampler or
        # the upscaler, so the two-pass arms share one compiled set and the small arms another
        shape = (c["shape"], FAMILY.get(c["arm"], c["arm"]))
        # task 1490: sized on task 1324's jobs 740, 754 and 795 (a warm 896x512 clip 7.9 s of wall and 27 s when the
        # process is cold, a warm two-pass clip 14 s and 36.5 s cold); an arm with the hold has shapes no job compiled
        cold = 0.0 if shape in compiled else {"small": 25.0, "smallh": 80.0, "two": 30.0, "twoh": 110.0, "twoa": 110.0, "twom": 130.0}.get(shape[1], 90.0)
        if c["arm"] in TWO:  # low-res forwards, the upscaler, the refine forwards
            return 5.0 + STEPS_OF.get(c["arm"], c["forwards"]) * (1.3 if c["arm"] in SCALE_OF else 0.75) + c["refine"] * 2.0 + cold
        if c["arm"] in SMALL:  # the forwards of the small size
            per = 1.0 if FAMILY[c["arm"]] in ("small", "smallh") else 1.6  # task 1324: 1120x640 has 700 tokens a frame to 448
            return 2.0 + c["forwards"] * per + cold
        return 16.0 + c["forwards"] * 2.5 + (0.0 if shape in compiled else 45.0)

    try:
        for c, required in clips:
            name = c["name"]
            if (ROOT / f"{name}.json").exists():
                continue
            if c["prev"] and not (ROOT / f"{c['prev']}.yuv").exists():
                skipped.append(f"{name}: no frames of {c['prev']}, the clip before it in the chain")
                (ROOT / f"{name}.error").write_text(skipped[-1] + "\n")
                logger.error(f"T1490 clip skipped: {skipped[-1]}")
                continue
            if c["arm"] in bad_arms:
                skipped.append(f"{name}: an earlier clip of arm {c['arm']} raised")
                (ROOT / f"{name}.error").write_text(skipped[-1] + "\n")
                logger.error(f"T1490 clip skipped: {skipped[-1]}")
                continue
            shape = (c["shape"], FAMILY.get(c["arm"], c["arm"]))
            if c["chain"] and not warmed.get(c["arm"]):  # a job after a preempt: the arm's warm-up again, untimed
                w = clip_of(c["base"] + "-wr")
                if out_of_time(name, need_of(w) + need_of(c) - (110.0 if c["arm"] in TWO else 45.0)):
                    break
                try:
                    render(w)
                    warmed[c["arm"]] = warmed.get(c["arm"], 0) + 1
                    compiled.add(shape)
                except Exception as e:  # noqa: BLE001
                    errors.append(f"{w['name']}: {type(e).__name__}: {e}"[:400])
                    logger.error(f"T1490 clip {w['name']} failed: {type(e).__name__}: {e}")
                    break
            if out_of_time(name, need_of(c)):
                break
            try:
                render(c)
                ran.append(name)
                warmed[c["arm"]] = warmed.get(c["arm"], 0) + 1
            except Exception as e:  # noqa: BLE001  the next clip still runs: a refused two-pass clip is an answer
                errors.append(f"{name}: {type(e).__name__}: {e}"[:400])
                logger.error(f"T1490 clip {name} failed: {type(e).__name__}: {e}")
                (ROOT / f"{name}.error").write_text(errors[-1] + "\n")
                bad_arms.add(c["arm"])
                if len(errors) >= 3:
                    break
            compiled.add(shape)
    except KeyboardInterrupt as e:
        stopped.append(f"signal: {e}")
    finally:
        pipeline._build_schedulers, pm.draw_request_latents, pipeline._is_sol_dense_step = build0, draw0, dense0
        pipeline._decode_video, ttnn.begin_trace_capture = decode0, capture0
        pipeline._refine_schedulers = refine0
        pipeline._resolve_explicit_canvas, pipeline._encode_request_prompt, pm.lowres_handoff_rows = canvas0, prompt0, handoff0
        cond.sample_posterior = posterior0
    # an optional clip the clock cut is not worth one more job (the task's cap is 4 jobs): only the plan's clips count
    missing = [c["name"] for c, needed in clips
               if needed and not (ROOT / f"{c['name']}.json").exists() and not (ROOT / f"{c['name']}.error").exists()]
    _append("setup.jsonl", {"kind": "end", "ran": ran, "errors": errors, "skipped": skipped, "stopped": stopped, "missing": missing})
    if missing:
        (ROOT / "stopped").write_text("; ".join(stopped or ["missing: " + ",".join(missing)]) + "\n")
    else:
        (ROOT / "done").write_text(f"{JOB}\n")
    logger.info(f"T1490 end: ran {ran}, errors {errors}, stopped {stopped}, missing {missing}")
