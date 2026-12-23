# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 serving policy: the envelope of requests a deployment commits to serving."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

import numpy as np
from PIL import Image

# MINIMAX_H3_SHORT_EDGE, MINIMAX_H3_MAX_REFERENCE_AUDIOS and MINIMAX_H3_MAX_REFERENCES are unused here:
# they are re-exported for the server, which imports every H3 value from this module.
from .packing import MINIMAX_H3_SHORT_EDGE  # noqa: F401
from .packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_CANVAS_MULTIPLE,
    MINIMAX_H3_FPS,
    MINIMAX_H3_FRAMES_PER_CHUNK,
    MINIMAX_H3_LATENTS_PER_CHUNK,
    MINIMAX_H3_MAX_ASPECT_RATIO,
    MINIMAX_H3_MAX_PIXELS,
    MINIMAX_H3_MIN_ASPECT_RATIO,
    resolve_canvas_size,
    video_latent_num_frames,
)
from .packing_ref2va import (  # noqa: F401
    MINIMAX_H3_MAX_REFERENCE_AUDIOS,
    MINIMAX_H3_MAX_REFERENCE_IMAGES,
    MINIMAX_H3_MAX_REFERENCE_VIDEOS,
    MINIMAX_H3_MAX_REFERENCES,
    MiniMaxH3Reference,
    check_reference_aspect_ratio,
    check_reference_kinds,
    resolve_reference_image_size,
    sample_reference_video_frames,
)

MINIMAX_H3_ASPECT_RATIOS = ((21, 9), (16, 9), (4, 3), (1, 1), (3, 4), (9, 16))
MINIMAX_H3_DEFAULT_ASPECT_RATIO = (16, 9)


def align_num_frames(num_frames: int) -> int:
    """Snap a frame count up to the next ``17n + 5`` the video VAE can encode."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    while num_frames % MINIMAX_H3_FRAMES_PER_CHUNK != MINIMAX_H3_LATENTS_PER_CHUNK:
        num_frames += 1
    return num_frames


def get_num_frames(duration_s: float) -> int:
    """Frames generated for `duration_s` seconds: the 24 fps count, snapped up to the next `17n + 5`."""
    return align_num_frames(round(duration_s * MINIMAX_H3_FPS))


MINIMAX_H3_DURATIONS_S = tuple(range(4, 16))
MINIMAX_H3_DEFAULT_DURATION_S = 5
# Frame counts the shortest and longest served durations resolve to: 107 and 362.
MINIMAX_H3_MIN_NUM_FRAMES = get_num_frames(MINIMAX_H3_DURATIONS_S[0])
MINIMAX_H3_MAX_NUM_FRAMES = get_num_frames(MINIMAX_H3_DURATIONS_S[-1])


@dataclass(frozen=True)
class SolSchedule:
    """Where one generation's ring attention runs Sol-Attn: the first `dense_steps` denoise steps, the first
    `dense_layers` blocks and the blocks `dense_blocks` names stay dense, the rest route with threshold `tau`.
    `sinks` keeps the prefix in front of the target video (text, condition and audio rows) exact for every query;
    without it only the routing rule decides.
    A clip of more than `max_frames` frames runs every step dense.
    `pooled` folds the blocks a query does not keep into its softmax through their mean K/V (Sol's pooled term);
    without it a query attends to its kept blocks only (Sol's `tail=False`), and no query sees a shard's partly
    filled last block (`SolPrepass.forward`)."""

    tau: float = 1.0
    dense_steps: int = 2
    dense_layers: int = 2
    sinks: bool = True
    max_frames: int | None = None
    pooled: bool = True
    dense_blocks: tuple[int, ...] = ()

    def is_dense_step(self, step: int) -> bool:
        return step < self.dense_steps


#: Sol-Attn settings per model. A model with no entry runs `SolSchedule()` behind `H3_SOL_ATTN=1`.
SOL_PRESETS = {
    # The 10Eros-Max card's setting (13% sparsity on all blocks, 2 of the 8 forwards dense) with a third dense forward.
    "10eros-max": SolSchedule(tau=1.13, dense_steps=3, dense_layers=0),
    # NVIDIA's HyperFlow recipe (no sinks) with a third dense forward: with two, the served audio is quieter than dense.
    "hyperflow": SolSchedule(dense_steps=3, sinks=False),
    # The LightX2V fl2v 4-step adapter: 2 of its 4 forwards dense.
    "lightx2v": SolSchedule(),
    # LightX2V's 4-step reference adapter, which takes reference and text jobs on the ref2va task: the same.
    "lightx2v-ref": SolSchedule(),
}

#: Presets whose model runs Sol-Attn with `H3_SOL_ATTN` unset, each with the longest clip (frames) it then runs sparse.
#: 10Eros-Max: at 6 s the served audio is level with dense; at 10 s it stays about 2 LU under, which the default
#: accepts. Longer clips are not checked.
#: HyperFlow is not listed: its card has Sol-Attn off by default and says to check its output before adopting it.
#: `H3_SOL_ATTN=1` runs its preset.
#: LightX2V's two adapters are not listed: with Sol-Attn a 10 s start-frame clip of the fl2v adapter changes 0.26 and
#: 0.30 grey levels from frame to frame in two windows of its still background, against 0.14 and 0.13 on tt-metal
#: main, which has no Sol-Attn. `H3_SOL_ATTN=1` runs their presets.
SOL_DEFAULT_ON = {"10eros-max": get_num_frames(10)}

#: The task a preset was measured on, where that is not t2va (text and image jobs): it holds there only.
SOL_PRESET_TASK = {"lightx2v-ref": "ref2va"}

# 10Eros-Max v1.0 Turbo with the MysticXXX LoRA fused in at 0.75, the file served as `v1tm`, named as the pipeline names
# weights: the sha256 of the transformer file's safetensors header.
EROS_MAX_V1_TURBO_MYSTIC = "2a0104fd67b0cf40d35db8e38a95b32d8bd422463ae265e2424e1c54d478c383"
# The same with the LoRA fused in at 0.25, the file `v1tm025`.
EROS_MAX_V1_TURBO_MYSTIC_025 = "f0e1d2f0ad0c04edc35c446b05d48bc69d5c2859ea0768ccd1c35ec7451e7b70"
# 10Eros-Max v1 Turbo without the LoRA, the file `v1t`.
EROS_MAX_V1_TURBO = "3b00e4c4ffc1176d81f07b8ff9e317ed82676bf7adbc36359b99a064c6ea0386"
# 10Eros-Max 8-step Turbo beta 7 fix 1, the file served as `h3-10eros`.
EROS_MAX_BETA7_FIX1 = "d17bd72c3ed451da8bbb04b904d70121315efd4c4918e91c4858b1d7ee67c146"

#: File stems whose Sol-Attn default holds only for the weights it was judged on, each with those weights. Mystic is
#: served as `v1tm` at whatever strength its LoRA was fused in, so a file of that stem with other weights runs dense
#: with `H3_SOL_ATTN` unset until it is listed; `H3_SOL_ATTN=1` runs it with the stem's preset. The 0.25 fuse is
#: listed under both names it may be served by.
#: The low-step ErosMax file (`v1t`) lists no weights, so on a t2va pipeline it runs dense with `H3_SOL_ATTN` unset:
#: on the one start-frame clip it was judged on, Sol-Attn made the still background flicker more than dense did.
_MYSTIC_FUSES = (EROS_MAX_V1_TURBO_MYSTIC, EROS_MAX_V1_TURBO_MYSTIC_025)
SOL_DEFAULT_ON_WEIGHTS = {"v1t": (), "v1tm": _MYSTIC_FUSES, "v1tm025": _MYSTIC_FUSES}

#: Pruned checkpoints, matched by file stem (not by weights), that drop the pruned speed defaults (the BALANCED
#: all-gather pins and the LoFi to_qkv, FF up and ring attention matmuls) unless their flags ask: the low-step ErosMax
#: file (`v1t`), which with them drifts from ComfyUI's own fp32 run of the file, and the 50-step builds (`v1n`, and
#: `v1nm` and `v1nm025` with the MysticXXX LoRA fused in), the full-steps baseline the low-step files are judged
#: against.
PRUNED_SPEED_DEFAULTS_OFF = ("v1t", "v1n", "v1nm", "v1nm025")

#: The default on a ref2va pipeline, which serves text, image and reference jobs: per weights, the longest clip
#: (frames) of each job kind and denoise step count that runs Sol-Attn with `H3_SOL_ATTN` unset. A job with no entry
#: runs dense. An entry is a quality verdict of that job on that pipeline: VBench not under dense, a side-by-side
#: look, a background as steady as dense's and the served audio.
SOL_DEFAULT_ON_REF = {
    EROS_MAX_V1_TURBO_MYSTIC: {
        ("reference", 4): get_num_frames(10),
        ("reference", 8): get_num_frames(10),
        ("text", 4): get_num_frames(10),
        ("text", 8): get_num_frames(10),
        ("image", 4): get_num_frames(10),
        ("image", 8): get_num_frames(10),
    },
    # The 0.25 fuse starts with the 0.75 fuse's entries, ahead of its own rows: an entry that does not hold on these
    # weights is taken out. Its reference jobs at 4 and at 8 steps reach 15 s on rows of their own: at 768x1344 and
    # at 1344x768, 3 seeds each, VBench, the background and the served audio stay level with dense. Its start-frame
    # jobs at 8 steps have no entry: on 20 seeds at 6 s and at 10 s, read blind on stills, Sol-Attn blurs the print on
    # a moving object (a can's label) more often than dense does. Its text jobs at 8 steps stop at 6 s for the same
    # reason: at 10 s that look fails too (the can's print, a door's lettering, an object drawn twice). On a t2va
    # pipeline (`SOL_DEFAULT_ON_T2VA`) its start-frame jobs at 8 steps run dense too: the can look fails there at
    # 6 s and at 10 s. Its text jobs at 4 steps stop at 6 s there, on the same look at 10 s; its text jobs at 8 steps
    # and its start-frame jobs at 4 steps pass that look at 10 s and keep what a t2va pipeline ran.
    EROS_MAX_V1_TURBO_MYSTIC_025: {
        ("reference", 4): get_num_frames(15),
        ("reference", 8): get_num_frames(15),
        ("text", 4): get_num_frames(10),
        ("text", 8): get_num_frames(6),
        ("image", 4): get_num_frames(10),
    },
    # The low-step ErosMax file (`v1t`) has no entry: on the one same-noise pair its reference jobs at 4 steps were
    # judged on (10 s, a still camera, 2 seeds), Sol-Attn on the last step made the still background change about
    # 1.2 times as much from frame to frame as dense did.
}

#: Jobs of a t2va pipeline whose default does not stop at its preset's clip length (`SOL_DEFAULT_ON`): per weights,
#: the longest clip (frames) of a job kind (`sol_ref_job_kind`) and denoise step count that runs Sol-Attn with
#: `H3_SOL_ATTN` unset, past the preset's length or short of it. An entry of 0 runs the job dense at every length. An
#: entry is a quality verdict as in `SOL_DEFAULT_ON_REF`, of the whole schedule at full resolution: the steps a
#: low-res first stage leaves do not count as that job.
#: The 0.25 Mystic fuse's start-frame jobs at 4 steps, 15 s: at 768x1344 and at 1344x768, 3 seeds each, VBench, the
#: background and the served audio stay level with dense; the clip renders in 16.40 s against 17.61 s, and in
#: 15.27 s against 16.30 s. Its text jobs at 4 steps had 15 s the same way and now stop at 6 s: at 10 s, 1344x768, a
#: hand moving a drink can on 4 seeds, read blind on stills, Sol-Attn's label is the softer one on 2 or 3 of 4 and
#: dense's on none. Its start-frame jobs at 8 steps run dense: that look reads the label smeared on 4 of 4 at 10 s
#: and on 3 of 4 at 6 s.
SOL_DEFAULT_ON_T2VA = {
    EROS_MAX_V1_TURBO_MYSTIC_025: {
        ("text", 4): get_num_frames(6),
        ("image", 4): get_num_frames(15),
        ("image", 8): 0,
    }
}


#: `MINIMAX_H3_FIRST_LATENT_HOLD=1` makes a request with a start image anchor latent 1 (frames 1-4) on it too: the
#: same encoded image again, under the start block's noise, at latent 1's rotary time (anchor `first_hold`).
#: With only frame 0 conditioned, few-step turbo clips can hold the start image briefly and then jump; holding latent 1 to the start image smooths that hand-off.
#: Read per request; any other value, or unset, keeps the single frame-0 anchor. A request whose anchors would overflow
#: `condition_video_rows` (a first and a last image at 1344x768) keeps its anchors without the hold.
FIRST_LATENT_HOLD_ENV = "MINIMAX_H3_FIRST_LATENT_HOLD"


def image_keyframe_anchors(
    has_first: bool, has_last: bool, env: Mapping[str, str], block_rows: int = 0, cap_rows: int | None = None
) -> tuple[str, ...]:
    """The conditioning anchors of an image job, in packed order: `first` and/or `last`, plus `first_hold` after
    `first` when `MINIMAX_H3_FIRST_LATENT_HOLD=1` and the blocks (`block_rows` each) fit in `cap_rows`."""
    anchors = tuple(a for a, given in (("first", has_first), ("last", has_last)) if given)
    if has_first and env.get(FIRST_LATENT_HOLD_ENV) == "1":
        held = ("first", "first_hold") + anchors[1:]
        if cap_rows is None or len(held) * block_rows <= cap_rows:
            return held
    return anchors


def policy_anchors(keyframe_anchors: Sequence[str]) -> tuple[str, ...]:
    """`keyframe_anchors` as the job-kind tables read them: a `first_hold` block conditions the same start image as
    `first`, so a held start-frame job is the `image` kind it was without the hold."""
    return tuple(a for a in keyframe_anchors if a != "first_hold")


#: A request with a start or a last frame shows each frame to the prompt encoder ahead of its text, as the base model's
#: own code does, and conditions the clip on the frame's VAE rows. `MINIMAX_H3_PROMPT_KEYFRAMES=0` sends its prompt as
#: text alone, the request of the 10Eros-Max card's ComfyUI workflow: the frames reach the clip through their VAE rows
#: only. Read per request; `1` keeps the frames in the prompt (the off switch of `PROMPT_TEXT_ONLY`). Unset,
#: `prompt_keyframes` picks per job. On a `ref2va` request `0` leaves its anchored first and last pictures out of the
#: prompt the same way (`prompt_references`); unset or `1` keeps them in.
PROMPT_KEYFRAMES_ENV = "MINIMAX_H3_PROMPT_KEYFRAMES"
LOWRES_SCALE_ENV = "MINIMAX_H3_LOWRES_SCALE"
#: `MINIMAX_H3_LOWRES_UPSCALE`: how the low-res stage's latent is upscaled, `bicubic` or `trilinear`. Unset, a stage
#: that ran every forward of the schedule (a refine pass follows it) hands off bicubic, any other trilinear.
#: `learned` is the two-pass workflow's latent upscaler on the mesh, in a process that loaded its weights, for a
#: latent whose full-size rows split over the mesh's rows.
LOWRES_UPSCALE_ENV = "MINIMAX_H3_LOWRES_UPSCALE"

#: The frame jobs whose prompt is text alone when the env is unset: per transformer file (header digest), each
#: `((width, height), seconds, anchors, low-res forwards, forwards, refine forwards, sampler)` a request asks for:
#: low-res 0 for one pass, `seconds` None for every length, and the sampler `MINIMAX_H3_SAMPLER` names, Euler when it
#: is unset. Every other frame job keeps its frames in the prompt. Each was judged against the frames-in-prompt
#: request from the same noise at 10 s 1344x768 on three seeds (background kept, still-pixel flicker, fur detail,
#: motion) under the listed sampler alone, the start-frame jobs (8 + 3 forwards, LCM) at 5 s on one seed too; no other
#: length is measured. Every low-res first pass ran at `PROMPT_TEXT_ONLY_FIRST_PASS`: a request that names another
#: scale or upscale keeps its frames in the prompt.
#: ErosMax's start-frame job of 4 + 3 forwards (LCM) keeps its background there on all three seeds (on none with the
#: frame in the prompt) with 30% less flicker on the fur, and is listed at that length alone.
#: ErosMax's jobs with a start and a last frame (3 + 1 forwards and one pass of 4, Euler) are level with their
#: frames-in-prompt clips there (background kept, last frame within 0.2 dB) with 23% and 7% less flicker on the fur,
#: and are listed at that length alone.
#: Mystic 0.25's 8 + 3 start-frame job is listed for its flicker at 10 s, cut by over 60% on three seeds, though two
#: lines miss there: the background is kept on 1 of 3 seeds (on none with the frames in the prompt) and the head fur
#: at frame 120 falls 18%.
#: Mystic 0.25's start-frame job of 4 + 3 forwards (Euler) is listed at that length alone, on a still scene's rows
#: against one pass of 4 with the frame in the prompt (three seeds: 7 grey levels brighter at frame 120, 33% less fur
#: flicker, background kept 0.43 against 0.23). On an orbit three lines miss: the still pixels are darker at frame
#: 120 (by 2.4 grey levels, by more than 2.0 on one seed), flicker is 5% higher in the detail window and 17% higher
#: over the whole frame beside 11% more motion, and the background kept is lower on one seed of three (0.24 against
#: 0.36).
#: Neither 8 + 3 start-frame job is listed at 768x1344: on a second picture and two seeds there, Mystic's text-only
#: clip kept less background than its frames-in-prompt clip on both seeds, and ErosMax's kept half as much and
#: flickered twice as much on one.
PROMPT_TEXT_ONLY: Mapping[str, tuple[tuple[tuple[int, int], int | None, tuple[str, ...], int, int, int, str], ...]] = {
    EROS_MAX_V1_TURBO: (
        ((1344, 768), None, ("first",), 8, 8, 3, "lcm"),
        ((1344, 768), 10, ("first",), 4, 4, 3, "lcm"),
        ((1344, 768), 10, ("first", "last"), 3, 3, 1, "euler"),
        ((1344, 768), 10, ("first", "last"), 0, 4, 0, "euler"),
    ),
    EROS_MAX_V1_TURBO_MYSTIC_025: (
        ((1344, 768), None, ("first",), 8, 8, 3, "lcm"),
        ((1344, 768), 10, ("first",), 4, 4, 3, "euler"),
    ),
}
#: The low-res first pass of every two-pass job in `PROMPT_TEXT_ONLY`: its `MINIMAX_H3_LOWRES_SCALE` and its
#: `MINIMAX_H3_LOWRES_UPSCALE`.
PROMPT_TEXT_ONLY_FIRST_PASS = (Fraction(2, 3), "learned")


def _lists(
    table: Mapping[str, tuple[tuple, ...]],
    env: Mapping[str, str],
    weights: str | None,
    keyframe_anchors: Sequence[str],
    recipe: tuple[int, int, int],
    size: tuple[int, int],
    num_latent_frames: int,
) -> bool:
    """Whether `table`, in `PROMPT_TEXT_ONLY`'s form, lists `size` (width, height), the clip's length, the job's
    anchors, `recipe` and the sampler the request names for `weights`, and a two-pass request names
    `PROMPT_TEXT_ONLY_FIRST_PASS`. `recipe` is the forwards the request asks for (low-res first pass, whole request,
    refine pass), so a shape whose first pass cannot run follows its request."""
    job = (size, policy_anchors(keyframe_anchors), *recipe, env.get(SAMPLER_ENV, "euler"))
    if not any(
        (listed_size, *listed) == job
        and (seconds is None or video_latent_num_frames(get_num_frames(seconds)) == num_latent_frames)
        for listed_size, seconds, *listed in table.get(weights, ())
    ):
        return False
    # A two-pass request's first pass: the low-res stage read its scale already, 1/2 when the request names none.
    return not recipe[0] or PROMPT_TEXT_ONLY_FIRST_PASS == (
        Fraction(env.get(LOWRES_SCALE_ENV, "1/2")),
        env.get(LOWRES_UPSCALE_ENV),
    )


def prompt_keyframes(
    env: Mapping[str, str],
    weights: str | None,
    keyframe_anchors: Sequence[str],
    recipe: tuple[int, int, int],
    size: tuple[int, int],
    num_latent_frames: int,
) -> bool:
    """Whether a frame job's prompt encode sees its keyframes: what `MINIMAX_H3_PROMPT_KEYFRAMES` says, else yes
    unless `PROMPT_TEXT_ONLY` lists the job (`_lists`)."""
    asked = _prompt_keyframes_asked(env)
    if asked is not None:
        return asked == "1"
    return not _lists(PROMPT_TEXT_ONLY, env, weights, keyframe_anchors, recipe, size, num_latent_frames)


def prompt_references(env: Mapping[str, str], references: Sequence) -> list:
    """The references a `ref2va` request's prompt encode sees: every one, or with `MINIMAX_H3_PROMPT_KEYFRAMES=0` only
    those that are no anchored first or last picture, which then reach the clip through their VAE rows alone, as a
    frame job's keyframes do under the key. Anchored pictures sort last, so no other reference's label shifts."""
    asked = _prompt_keyframes_asked(env)
    return [reference for reference in references if asked != "0" or reference.anchor is None]


def _prompt_keyframes_asked(env: Mapping[str, str]) -> str | None:
    """`MINIMAX_H3_PROMPT_KEYFRAMES` as set: '0', '1' or None (unset); any other value raises."""
    asked = env.get(PROMPT_KEYFRAMES_ENV)
    if asked not in (None, "0", "1"):
        raise ValueError(f"{PROMPT_KEYFRAMES_ENV} is '0' or '1', got {asked!r}")
    return asked


def sol_ref_job_kind(reference_kinds: Sequence[str] | None, keyframe_anchors: Sequence[str]) -> str:
    """The job kind `SOL_DEFAULT_ON_REF` is keyed by. `reference_kinds` is each reference's kind for a reference job,
    None for the others; `keyframe_anchors` is `first` or `last` per keyframe of an image job. The reference entries
    were judged with image references only and the image entries with a start frame only, so a job with a video or
    audio reference, one with a reference picture anchored as its first or last frame (`anchored-image`) and a job
    with a last frame (alone or beside a first frame) are kinds of their own: they have no entry and run dense."""
    if reference_kinds is not None:
        return "reference" if all(kind == "image" for kind in reference_kinds) else "media-reference"
    if not keyframe_anchors:
        return "text"
    return "image" if policy_anchors(keyframe_anchors) == ("first",) else "last-frame"


#: `H3_SOL_DENSE_JOB=1` runs every denoise step of this request dense under the Sol-Attn schedule in force, on the
#: dense trace a Sol job runs its dense steps on, as a clip over the schedule's length does. `sol_schedule` does not
#: read it: the schedule, each rung's Sol request and both denoise traces stay, so a worker switching between a
#: dense job and a Sol job recaptures and compiles nothing. Any other value, or unset, changes nothing.
SOL_DENSE_JOB_ENV = "H3_SOL_DENSE_JOB"
#: `H3_SOL_DENSE_STEPS_JOB=<n>` keeps only the first n denoise steps of this request dense, for n from 1 to the
#: `dense_steps` of the Sol-Attn schedule in force, and runs the schedule's other dense steps sparse. `sol_schedule`
#: does not read it either, so a worker whose jobs ask for different counts recaptures and compiles nothing. It adds
#: no sparse step to a job the schedule runs dense on every step, and `H3_SOL_DENSE_JOB=1` wins over it. Any other
#: value is ignored, and unset changes nothing.
SOL_DENSE_STEPS_JOB_ENV = "H3_SOL_DENSE_STEPS_JOB"
#: `H3_SOL_SPARSE_STEPS=<first>-<last>` names the forwards that may run sparse under the Sol-Attn schedule in force,
#: counted from 1 as `H3_SOL_DENSE_STEPS` counts them: every other forward runs dense, on the dense trace, so the
#: forwards after `<last>` are dense again (`2-4` beside `H3_SOL_DENSE_STEPS=1`: forwards 1, 5 and 6 of 6 dense).
#: `H3_SOL_SPARSE_STEPS_JOB` is its per-job twin and wins over it. `sol_schedule` reads neither, so a worker whose
#: jobs name different forwards recaptures and compiles nothing. They add no sparse step to a forward the schedule
#: runs dense, and unset or empty changes nothing. Any other value is refused (`sol_sparse_steps`).
SOL_SPARSE_STEPS_ENV = "H3_SOL_SPARSE_STEPS"
SOL_SPARSE_STEPS_JOB_ENV = "H3_SOL_SPARSE_STEPS_JOB"


def sol_sparse_steps(env: Mapping[str, str]) -> range | None:
    """The steps `H3_SOL_SPARSE_STEPS_JOB`, else `H3_SOL_SPARSE_STEPS`, lets run sparse. None, every step: unset."""
    name = SOL_SPARSE_STEPS_JOB_ENV if env.get(SOL_SPARSE_STEPS_JOB_ENV) else SOL_SPARSE_STEPS_ENV
    if not env.get(name):
        return None
    first, _, last = env[name].partition("-")
    if not (first.isdecimal() and last.isdecimal() and 1 <= int(first) <= int(last)):
        raise ValueError(f"{name}={env[name]!r}: expected <first>-<last>, the forwards that run sparse, such as 2-4")
    return range(int(first) - 1, int(last))


#: `H3_SOL_DENSE_BLOCKS=<i>,<i>,...` names blocks that stay dense on every forward, beside the first
#: `H3_SOL_DENSE_LAYERS`: indices from 0 over the blocks the loaded transformer runs (HyperFlow-Flash, built without
#: one block, runs 49). The engine's reference names its dense layers the same way (`vsa_dense_layers`). It is a field
#: of the schedule, so a worker that changes it recaptures. Unset or empty changes nothing; any other value is refused.
SOL_DENSE_BLOCKS_ENV = "H3_SOL_DENSE_BLOCKS"


def sol_dense_blocks(env: Mapping[str, str], default: tuple[int, ...] = ()) -> tuple[int, ...]:
    """The blocks `H3_SOL_DENSE_BLOCKS` keeps dense. `default`: unset or empty."""
    value = env.get(SOL_DENSE_BLOCKS_ENV)
    if not value:
        return default
    if not all(index.isdecimal() for index in value.split(",")):
        raise ValueError(f"{SOL_DENSE_BLOCKS_ENV}={value!r}: expected block indices from 0, such as 0,1,47,48")
    return tuple(sorted({int(index) for index in value.split(",")}))


#: `H3_SOL_SINKS=1` keeps the rows in front of the target video exact for every query and `0` leaves them to the
#: routing rule (`SolSchedule.sinks`), whatever the preset says. It is a field of the schedule, so a worker that
#: changes it recaptures. Unset or empty changes nothing; any other value is refused.
SOL_SINKS_ENV = "H3_SOL_SINKS"


def sol_schedule(env: Mapping[str, str], preset: str | None = None, *, default_on: bool = True) -> SolSchedule | None:
    """The Sol-Attn schedule `env` asks for, or None for dense ring attention.

    `H3_SOL_ATTN=1` turns it on for every clip length and any other value is the off switch; unset, it is on only for
    a pipeline whose `preset` is in `SOL_DEFAULT_ON` (and only with `default_on`), up to that entry's clip length.
    The schedule is the `SOL_PRESETS` entry of `preset`, the model the pipeline reads from its files; `H3_SOL_TAU`,
    `H3_SOL_DENSE_STEPS`, `H3_SOL_DENSE_LAYERS` (0: Sol-Attn on every block), `H3_SOL_DENSE_BLOCKS` and `H3_SOL_SINKS`
    override their field and `H3_SOL_POOLED=0` drops the pooled term.
    """
    by_default = default_on and "H3_SOL_ATTN" not in env and preset in SOL_DEFAULT_ON
    if not by_default and env.get("H3_SOL_ATTN") != "1":
        return None
    base = SOL_PRESETS[preset] if preset else SolSchedule()
    sinks = env.get(SOL_SINKS_ENV)
    if sinks not in (None, "", "0", "1"):
        raise ValueError(f"{SOL_SINKS_ENV}={sinks!r}: expected 0 or 1")
    return replace(
        base,
        tau=float(env.get("H3_SOL_TAU", base.tau)),
        dense_steps=int(env.get("H3_SOL_DENSE_STEPS", base.dense_steps)),
        dense_layers=int(env.get("H3_SOL_DENSE_LAYERS", base.dense_layers)),
        sinks=sinks == "1" if sinks else base.sinks,
        max_frames=SOL_DEFAULT_ON[preset] if by_default else None,
        pooled=env["H3_SOL_POOLED"] != "0" if "H3_SOL_POOLED" in env else base.pooled,
        dense_blocks=sol_dense_blocks(env, base.dense_blocks),
    )


# Served denoising step count.
MINIMAX_H3_NUM_INFERENCE_STEPS = 50

# 10Eros-Max Mystic Full (the MysticXXX LoRA at 0.75 in 10Eros-Max v1.0 Non-Turbo), named as the pipeline names weights:
# the sha256 of the transformer file's safetensors header.
EROS_MAX_V1_MYSTIC_FULL = "7b8f8d02852c6bccc1fbaf45e3e9be61bacb2eb2dbc952a06762ded29e04e2f5"
# The same with the LoRA fused in at 0.25, the file `v1nm025`.
EROS_MAX_V1_MYSTIC_FULL_025 = "efef1467a6968d9c4b9ed4e3a8ecb2edf22b3c2d0ec9ac709896d92346a503cc"
# 10Eros-Max v1.0 Non-Turbo itself, named the same way.
EROS_MAX_V1_NON_TURBO = "df4ddb87d1a361f31120bfb7533671245380722c9bf2663ebcdcb19af3b4d1d4"
# MINIMAX_H3_STEP_CACHE values a model's text-only requests run with at the served step count where the variable is
# unset, by its weights (None: the base model) and the clip's latent frames: the lengths whose look and VBench held
# against the dense denoise. MINIMAX_H3_STEP_CACHE=0 turns the cache off. The base model has no 6 s entry: at 6 s its
# tracking shots came out softer with the cache (10 of 10 seeds), so those requests run every step.
MINIMAX_H3_STEP_CACHE_DEFAULTS = {
    None: {video_latent_num_frames(get_num_frames(10)): "0.06276"},
    EROS_MAX_V1_MYSTIC_FULL: {video_latent_num_frames(get_num_frames(6)): "0.06276"},
    # The 0.25 fuse starts with the 0.75 fuse's entry, ahead of its own row: taken out if it does not hold there.
    EROS_MAX_V1_MYSTIC_FULL_025: {video_latent_num_frames(get_num_frames(6)): "0.06276"},
    EROS_MAX_V1_NON_TURBO: {video_latent_num_frames(get_num_frames(6)): "0.06276"},
}
# The same for a model's start-frame requests (image jobs). They were judged with a start frame only: a request with a
# last frame, alone or beside a first frame, has no entry and runs every step.
MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS = {
    EROS_MAX_V1_NON_TURBO: {video_latent_num_frames(get_num_frames(6)): "0.06276"},
}


def step_cache_default(
    num_inference_steps: int,
    num_latent_frames: int,
    weights: str | None = None,
    *,
    keyframe_anchors: Sequence[str] = (),
) -> str:
    """MINIMAX_H3_STEP_CACHE for a clip that sets none, of the transformer file whose header digest is `weights`
    (None: the base model), text-only or with a start frame (`keyframe_anchors` is `first` or `last` per keyframe);
    "" is off."""
    anchors = policy_anchors(keyframe_anchors)
    if num_inference_steps != MINIMAX_H3_NUM_INFERENCE_STEPS or anchors not in ((), ("first",)):
        return ""
    table = MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS if anchors else MINIMAX_H3_STEP_CACHE_DEFAULTS
    return table.get(weights, {}).get(num_latent_frames, "")


#: `MINIMAX_H3_SAMPLER=euler` or `=lcm` sets the sampler of every job of the process. Unset, `sampler` picks per job.
SAMPLER_ENV = "MINIMAX_H3_SAMPLER"

#: Jobs that step with LCM (the 10Eros-Max card's sampler, ComfyUI's `sample_lcm`) when `MINIMAX_H3_SAMPLER` is
#: unset: per weights, `(job kind, forwards)` with the attention it was judged under: `dense` on every step, or `sol`,
#: the job's Sol-Attn schedule. Every other job steps with Euler, and so does every job with a low-res first stage or
#: the step cache. `prompt_keyframes` counts a frame job with the env unset as Euler: none is listed here.
SAMPLER_LCM_DEFAULT: Mapping[str, Mapping[tuple[str, int], tuple[str, ...]]] = {}


def sampler(env: Mapping[str, str], weights: str | None, job: tuple[str, int], attention: str | None) -> str:
    """The sampler of one job, `euler` or `lcm`: what `MINIMAX_H3_SAMPLER` says, else LCM where
    `SAMPLER_LCM_DEFAULT` lists the job `(kind, forwards)` of the transformer file whose header digest is `weights`
    under `attention` (`dense`, `sol`, or None for a job with a low-res first stage or the step cache)."""
    forced = env.get(SAMPLER_ENV)
    if forced is not None:
        if forced not in ("euler", "lcm"):
            raise ValueError(f"{SAMPLER_ENV} is 'euler' or 'lcm', got {forced!r}")
        return forced
    return "lcm" if attention in SAMPLER_LCM_DEFAULT.get(weights, {}).get(job, ()) else "euler"


#: `MINIMAX_H3_LCM_DEVICE_STEP=1`: every LCM job of an untraced pipeline keeps its latents on the device and uploads
#: each step's noise instead of the stepped latents. They then round to bf16 at every step, so its clips are close to
#: the host step's, not its bytes. `=0`: none does (the off switch of `LCM_DEVICE_STEP_ON`). Unset, `lcm_device_step`
#: picks per job. Any other value raises.
LCM_DEVICE_STEP_ENV = "MINIMAX_H3_LCM_DEVICE_STEP"
#: The jobs whose LCM steps run on the device by default, in `PROMPT_TEXT_ONLY`'s form (its first pass is
#: `PROMPT_TEXT_ONLY_FIRST_PASS` too): ErosMax's 3 + 2 job with a start and a last frame, judged against the host step
#: from the same noise on three seeds: VBench subject / background / imaging 0.9723 / 0.9769 / 0.7243 against
#: 0.9723 / 0.9759 / 0.7215, the background as stable, the sound alike, the denoise 0.27 s shorter. And its 8 + 3
#: job (the web default), the same way: the background as stable, the clip 0.77 s shorter in both job orders, the
#: still-pixel flicker 6% higher on one seed of three, inside the seed spread. And its 8 + 3 start-frame job, the clip
#: 0.76 s shorter with the off arm first and 0.86 s with the on arm first. And its 8 + 3 text-only job: 0.72 s and
#: 0.82 s shorter, the three-seed means of its misses inside the host step's spread. And its 5 s 8 + 3 start-frame job,
#: the clip 0.74 s shorter in both job orders, VBench, the background ratio and the look as with the host step. And
#: its 5 s 8 + 3 text-only job: 0.78 s shorter in both job orders, the same lines. The picker's 10 s 4 + 3
#: first+last job is off: its still-quarter flicker, on minus off, was +0.0068 on seeds 45-50 against a bar of +0.004.
#: And its 6 s 8 + 3 start-frame job: 0.78 s shorter in both job orders, the same lines. And its 15 s 8 + 3 job with
#: a start and a last frame: 0.79 s and 0.84 s shorter in the two job orders, VBench, the background ratio and the
#: look as with the host step; one row missed its bar, the head shift in frames 1-8 at seed 42 (+0.10 against 0.09),
#: landed with the numbers told.
LCM_DEVICE_STEP_ON: Mapping[
    str, tuple[tuple[tuple[int, int], int | None, tuple[str, ...], int, int, int, str], ...]
] = {
    EROS_MAX_V1_TURBO: (
        ((1344, 768), 10, ("first", "last"), 3, 3, 2, "lcm"),
        ((1344, 768), 10, ("first", "last"), 8, 8, 3, "lcm"),
        ((1344, 768), 10, ("first",), 8, 8, 3, "lcm"),
        ((1344, 768), 10, (), 8, 8, 3, "lcm"),
        ((1344, 768), 5, ("first",), 8, 8, 3, "lcm"),
        ((1344, 768), 5, (), 8, 8, 3, "lcm"),
        ((1344, 768), 6, ("first",), 8, 8, 3, "lcm"),
        ((1344, 768), 15, ("first", "last"), 8, 8, 3, "lcm"),
    ),
}


def lcm_device_step(
    env: Mapping[str, str],
    weights: str | None,
    keyframe_anchors: Sequence[str],
    recipe: tuple[int, int, int],
    size: tuple[int, int],
    num_latent_frames: int,
) -> bool:
    """Whether a job's LCM steps run on the device, on an untraced pipeline: what `MINIMAX_H3_LCM_DEVICE_STEP` says,
    else whether `LCM_DEVICE_STEP_ON` lists the job (`_lists`)."""
    asked = env.get(LCM_DEVICE_STEP_ENV)
    if asked not in (None, "0", "1"):
        raise ValueError(f"{LCM_DEVICE_STEP_ENV} is '0' or '1', got {asked!r}")
    if asked is not None:
        return asked == "1"
    return _lists(LCM_DEVICE_STEP_ON, env, weights, keyframe_anchors, recipe, size, num_latent_frames)


#: `H3_VAE_TILE_OVERLAP=<px>` sets the video decode's tile overlap of every job of the process (64 is the VAE's own
#: and the off switch of `VAE_TILE_OVERLAP_32`). Unset, `vae_tile_overlap` picks per job.
VAE_TILE_OVERLAP_ENV = "H3_VAE_TILE_OVERLAP"

#: The first+last-frame jobs whose video decode overlaps its tiles by 32 px when the env is unset: per transformer
#: file (header digest), each `(seconds, width, height, forwards)`, a one-pass job of that many forwards, judged
#: against 64 from the same noise on two seeds (head position, fur detail, brightness, still-pixel flicker, background
#: stability). Every other job decodes at the VAE's: ErosMax 10 s 768x768 decodes the same at both, and its 15 s
#: 1344x768 clip failed the head row on one seed. Old Eros's 3-forward job (`PDD_STEP_NODES`) was judged on 7 seeds:
#: luma PSNR against 64 at least 46.1 dB, the widest change across a tile seam 1.74 grey levels, flicker and
#: background as at 64, the decode 0.17 s shorter.
VAE_TILE_OVERLAP_32: Mapping[str, tuple[tuple[int, int, int, int], ...]] = {
    EROS_MAX_V1_TURBO: ((10, 1344, 768, 4), (10, 768, 1344, 4), (5, 1344, 768, 4)),
    EROS_MAX_BETA7_FIX1: ((10, 1344, 768, 4), (10, 1344, 768, 3)),
}


def vae_tile_overlap(
    env: Mapping[str, str],
    weights: str | None,
    keyframe_anchors: Sequence[str],
    num_latent_frames: int,
    width: int,
    height: int,
    forwards: int | None,
) -> int | None:
    """The video decode's tile overlap of one job with no references, in px (None: the VAE's own): what
    `H3_VAE_TILE_OVERLAP` says, else 32 for the first+last-frame jobs `VAE_TILE_OVERLAP_32` lists for `weights`.
    `forwards` is a one-pass job's forward count, None for a job with a low-res stage or a refine pass."""
    forced = env.get(VAE_TILE_OVERLAP_ENV)
    if forced is not None:
        return int(forced)
    if policy_anchors(keyframe_anchors) != ("first", "last"):
        return None
    job = (num_latent_frames, width, height, forwards)
    cells = VAE_TILE_OVERLAP_32.get(weights, ())
    listed = any((video_latent_num_frames(get_num_frames(s)), w, h, f) == job for s, w, h, f in cells)
    return 32 if listed else None


def vae_tile_overlap_32_jobs(env: Mapping[str, str], weights: str | None) -> list[tuple[int, int, int]]:
    """The `(latent frames, height, width)` of each `VAE_TILE_OVERLAP_32` job of `weights`, for warm-up: none while
    `H3_VAE_TILE_OVERLAP` is set, which gives every decode its value."""
    if VAE_TILE_OVERLAP_ENV in env:
        return []
    cells = VAE_TILE_OVERLAP_32.get(weights, ())
    return sorted({(video_latent_num_frames(get_num_frames(s)), height, width) for s, width, height, _ in cells})


#: `H3_VAE_DECODER_MM_FIDELITY=<LoFi|HiFi2|HiFi3|HiFi4>`: math fidelity of the video decoder blocks' matmuls and
#: attention; `off`: each op's own config. Unset, empty or `attn`: HiFi4 on the attention (to_qkv, to_out and the
#: SDPA), ff1 and ff2 at their own: less fine-text flicker (HiFi4 on ff1 and ff2 as well adds decode time and takes no
#: more of it away).
VAE_DECODER_FIDELITY_ENV = "H3_VAE_DECODER_MM_FIDELITY"


#: `MINIMAX_H3_CHROMA_RAMP_TRIM=0` leaves every clip's colour as decoded (the off switch of `CHROMA_RAMP_TRIM`).
CHROMA_RAMP_TRIM_ENV = "MINIMAX_H3_CHROMA_RAMP_TRIM"

#: The start-picture jobs whose decoded clip `chroma_ramp.ChromaRampTrim` holds at its frame 0's or picture's colour
#: unless the env says 0: per transformer file (header digest), each `(seconds, width, height, low-res forwards,
#: low-res width, low-res height, refine forwards)`, a two-pass job through the learned upscaler. ErosMax's clip
#: there gains colour over frames 1-8 and keeps it. No other combination of length, size and recipe is measured.
CHROMA_RAMP_TRIM: Mapping[str, tuple[tuple[int, int, int, int, int, int, int], ...]] = {
    EROS_MAX_V1_TURBO: (
        (10, 1344, 768, 8, 896, 512, 3),
        (5, 1344, 768, 8, 896, 512, 3),
        (4, 1344, 768, 8, 896, 512, 3),
        (6, 1344, 768, 8, 896, 512, 3),
        (8, 1344, 768, 8, 896, 512, 3),
        (4, 768, 768, 8, 512, 512, 3),
        (8, 768, 768, 8, 512, 512, 3),
        (10, 768, 768, 8, 512, 512, 3),
        (15, 768, 768, 8, 512, 512, 3),
        (15, 1344, 768, 8, 896, 512, 3),
    ),
}
#: The chroma gains at frame 8, lowest and the bound above, that `CHROMA_RAMP_TRIM` jobs are trimmed at. A clip that
#: asks for less colour changes colour by itself over those frames (a cut, a light going on), and one from 0.990 up
#: has no rise to take out: trimmed, a pan's later frames moved further from frame 0. Both keep their ramp.
CHROMA_RAMP_TRIM_GAINS = (0.93, 0.990)

#: `MINIMAX_H3_CHROMA_PICTURE_REF=0` keeps a `CHROMA_RAMP_TRIM` job's clip at the colour of its own decoded frame 0
#: (the off switch of the picture gain).
CHROMA_PICTURE_REF_ENV = "MINIMAX_H3_CHROMA_PICTURE_REF"
#: The chroma gains of the start picture over decoded frame 0, lowest and the bound above, at which a
#: `CHROMA_RAMP_TRIM` job's whole clip takes that gain on top of its ramp gains. ErosMax decodes frame 0 with more
#: colour than the picture has, so a clip held at its own frame 0 keeps that step over a served first frame that
#: is the picture. From 0.990 up there is no step to take out, and the gain never adds colour; under 0.90 frame 0
#: is not the picture's content.
CHROMA_PICTURE_REF_GAINS = (0.90, 0.990)
#: The chroma gains of the start picture over decoded frame 0, lowest and highest, at which a `CHROMA_RAMP_TRIM`
#: job's clip stays as decoded: its frame 0 already has the picture's colour, so a rise after it is the scene's,
#: and a trim took the clip below the picture (#9705's f301 hedgehog clips, 0.966 of the picture from frame 8 on).
CHROMA_PICTURE_MATCH_GAINS = (0.990, 1.010)

#: `MINIMAX_H3_ANCHOR_FADE=1` evens out the step that still pixels take at each 17-frame mark of a decoded yuv420
#: clip (`anchor_fade.AnchorFade`); unset leaves every frame as decoded. Every 5th latent frame is a one-frame anchor,
#: and what stands still (lines, lettering) changes texture twice in two frames there. Blocks that move, and the
#: frames away from the marks, stay as decoded.
ANCHOR_FADE_ENV = "MINIMAX_H3_ANCHOR_FADE"


def chroma_ramp_trim(
    env: Mapping[str, str],
    weights: str | None,
    job_kind: str,
    num_latent_frames: int,
    width: int,
    height: int,
    passes: tuple[int, int, int, int] | None,
) -> bool:
    """Whether a job's decoded clip is held at the colour of its own frame 0 or of its start picture: never when
    `MINIMAX_H3_CHROMA_RAMP_TRIM` is 0, else for the start-picture jobs `CHROMA_RAMP_TRIM` lists for `weights`.
    `job_kind` is `sol_ref_job_kind`'s; `passes` is the two passes that ran, as (low-res forwards, low-res width,
    low-res height, refine forwards), None for any other job."""
    if env.get(CHROMA_RAMP_TRIM_ENV) == "0" or job_kind != "image" or passes is None:
        return False
    if env.get(LOWRES_UPSCALE_ENV) != "learned":
        return False
    job = (num_latent_frames, width, height, *passes)
    cells = CHROMA_RAMP_TRIM.get(weights, ())
    return any((video_latent_num_frames(get_num_frames(s)), *cell) == job for s, *cell in cells)


def chroma_picture_ref(env: Mapping[str, str]) -> bool:
    """Whether a job `chroma_ramp_trim` lists also takes the gain of its start picture over decoded frame 0."""
    return env.get(CHROMA_PICTURE_REF_ENV) != "0"


#: The fine-grid nodes a job's forwards step through on a file with PDD heads, where they are not the file's plan
#: (`pdd_step_indices`: the trained partition, else the balanced subset): per transformer file (header digest),
#: forwards -> nodes. Old Eros (`h3-10eros`, trained on 0 8 16 24 32) at 3 forwards keeps served's first and last
#: step, 0 8 and 24 32, and takes the two middle ones as one; the balanced 0 10 21 32 shares no step with the
#: trained ones. Against served's 4 forwards from the same noise on 10 seeds of a 10 s 1344x768 first+last-frame clip
#: it kept the pose, the still-pixel flicker, the background and the head fur at 7.70 s a clip for 9.54 s; the head
#: travels over 1 px further in frames 1-8 on 7 of the seeds.
PDD_STEP_NODES: Mapping[str, Mapping[int, tuple[int, ...]]] = {
    EROS_MAX_BETA7_FIX1: {3: (0, 8, 24, 32)},
}


def pdd_step_nodes(weights: str | None, forwards: int) -> tuple[int, ...] | None:
    """The nodes `PDD_STEP_NODES` lists for a job of `forwards` forwards on `weights`; None: the file's own plan."""
    return PDD_STEP_NODES.get(weights, {}).get(forwards)


#: `MINIMAX_H3_REFINE_STEPS=N` adds a refine pass of N forwards after every job's denoise (`scheduler.refine_sigmas`).
#: Opt-in: no default table sets it, and unset or 0 runs none.
REFINE_STEPS_ENV = "MINIMAX_H3_REFINE_STEPS"


def refine_steps(env: Mapping[str, str]) -> int:
    """The forwards of the refine pass `MINIMAX_H3_REFINE_STEPS` asks for, 0 for none."""
    raw = env.get(REFINE_STEPS_ENV, "0")
    if not raw.isdecimal():
        raise ValueError(f"{REFINE_STEPS_ENV} is a number of forwards, 0 for none, got {raw!r}")
    return int(raw)


#: `MINIMAX_H3_REFINE_SOUND=off` has a two-pass job keep its low-res first stage's sound. Unset or `on`, a job with a
#: reference soundtrack decodes the sound its refine pass stepped at full size beside the reference rows, and so does
#: a job of a recipe `REFINE_SOUND_ON` lists, the sound after the second pass of the authors' code.
REFINE_SOUND_ENV = "MINIMAX_H3_REFINE_SOUND"

#: The two-pass recipes whose refine pass gives the sound, per transformer file (`_tile_overlap_weights`): each
#: `(low-res forwards, whole request's forwards, refine forwards, sampler)` of a t2va job. Judged by the side
#: against the mid of the sound before and after on the same noise (whole, 1-2 kHz, 2-4 kHz), loudness, clipping,
#: noise and speech, with the picture the same bytes. A row has no size or length: every shape of its recipe
#: (5 s, 10 s, text, start frame) gets the refine pass's sound.
REFINE_SOUND_ON: Mapping[str, tuple[tuple[int, int, int, str], ...]] = {
    # ErosMax fast, 3 + 1 forwards with Euler: side against mid -13.22 / -11.28 / -9.96 dB before and -15.51 / -14.21 /
    # -11.11 after (whole, 1-2 kHz, 2-4 kHz), the sound after the second pass of the authors' code -16.95 / -14.92 /
    # -13.78; loudness, clipping, noise and words not worse, the picture the same bytes.
    EROS_MAX_V1_TURBO: (
        (3, 3, 1, "euler"),
        # ErosMax web default, 8 + 3 forwards with LCM (Momo seed 42 and Hedgehog seed 44, same noise):
        # side against mid whole -18.04 -> -20.28 dB (Hedgehog -19.37 -> -19.45), 1-2 kHz -16.93 -> -19.76,
        # 2-4 kHz -11.95 -> -12.24; no clipped sample after, peak and noise not higher, speech onset moved 20 ms,
        # the picture the same bytes, the clip 14.4 -> 14.2 s.
        (8, 8, 3, "lcm"),
        # The picker's 4 (4 + 3 forwards with LCM, Momo seed 42, same noise): side against mid whole
        # -15.87 -> -19.55 dB, 1-2 kHz -11.02 -> -17.07, 2-4 kHz -10.47 -> -12.47; peak -0.93 -> -1.46, speech onset
        # moved 20 ms, the picture the same bytes, the clip 11.8 -> 11.6 s.
        (4, 4, 3, "lcm"),
    ),
    # Mystic (the 0.25 fuse), 8 + 3 forwards with LCM, same noise: side against mid whole -17.40 -> -18.27 dB, 1-2 kHz
    # -16.13 -> -15.37, 2-4 kHz -12.26 -> -12.50; peak -0.90 -> -3.69 dBFS, noise above 4 kHz -18.5 -> -20.7 dB, words
    # the same, speech onset moved 20 ms, the picture the same bytes, the clip 15.4 -> 15.1 s.
    EROS_MAX_V1_TURBO_MYSTIC_025: ((8, 8, 3, "lcm"),),
}


def refine_sound(env: Mapping[str, str]) -> bool:
    """Whether the refine pass after a low-res first stage gives a job its sound where it can."""
    asked = env.get(REFINE_SOUND_ENV, "on")
    if asked not in ("on", "off"):
        raise ValueError(f"{REFINE_SOUND_ENV} is 'on' or 'off', got {asked!r}")
    return asked == "on"


def refine_sound_listed(env: Mapping[str, str], weights: str | None, recipe: tuple[int, int, int]) -> bool:
    """Whether `REFINE_SOUND_ON` lists `recipe` (the forwards of `lcm_device_step`) and the sampler for `weights`."""
    return (*recipe, env.get(SAMPLER_ENV, "euler")) in REFINE_SOUND_ON.get(weights, ())


#: `MINIMAX_H3_FAST_SOUND` picks the sound of a job with a low-res first stage, a refine pass and the Euler sampler.
#: Unset, today's: the first stage's, or the refine pass's as `REFINE_SOUND_ENV` says. `last`: the refine pass's.
#: `grid4`: the sound steps once down the model's own grid over the forwards of both passes (3 + 1: 1.00, 0.90, 0.75,
#: 0.50 at shift 3), so the refine pass takes it as the first stage left it, not clean and under no fresh noise. The
#: picture's schedule and noise are the same for all three. A job of any other kind keeps its sound, and so does one
#: with a reference soundtrack: it has the refine pass's already.
FAST_SOUND_ENV = "MINIMAX_H3_FAST_SOUND"


def fast_sound(env: Mapping[str, str]) -> str | None:
    """The sound `MINIMAX_H3_FAST_SOUND` asks for, `last` or `grid4`; None when unset."""
    asked = env.get(FAST_SOUND_ENV)
    if asked not in (None, "last", "grid4"):
        raise ValueError(f"{FAST_SOUND_ENV} is 'last' or 'grid4', or unset for today's sound, got {asked!r}")
    if asked and not refine_sound(env):
        raise ValueError(f"{FAST_SOUND_ENV}={asked} takes the refine pass's sound: unset {REFINE_SOUND_ENV}=off")
    return asked


#: `MINIMAX_H3_REFINE_DENOISE=d` is the denoise of the refine pass, the card's 0.3 when unset.
REFINE_DENOISE_ENV = "MINIMAX_H3_REFINE_DENOISE"


def refine_denoise(env: Mapping[str, str]) -> float:
    """The denoise of the refine pass. Above 0.5 its sigmas would leave the quadratic half `refine_sigmas` computes."""
    raw = env.get(REFINE_DENOISE_ENV, "0.3")
    try:
        denoise = float(raw)
    except ValueError:
        denoise = 0.0
    if not 0.0 < denoise <= 0.5:
        raise ValueError(f"{REFINE_DENOISE_ENV} is a denoise above 0 and at most 0.5, got {raw!r}")
    return denoise


#: `MINIMAX_H3_REFINE_AUDIO_SIGMA=s` is the noise level at which the one forward of a refine pass takes the sound, for a
#: job whose sound that pass gives. Unset, the level its `refine_denoise` and the two shifts give: 0.390 at video/audio
#: shift 12/3, 0.657 at 12/9. The first stage's sound levels and the picture's schedule and noise stay as they are.
REFINE_AUDIO_SIGMA_ENV = "MINIMAX_H3_REFINE_AUDIO_SIGMA"


def refine_audio_sigma(env: Mapping[str, str]) -> float | None:
    """The noise level `MINIMAX_H3_REFINE_AUDIO_SIGMA` asks for; None when unset."""
    raw = env.get(REFINE_AUDIO_SIGMA_ENV)
    if raw is None:
        return None
    try:
        sigma = float(raw)
    except ValueError:
        sigma = 0.0
    if not 0.0 < sigma < 1.0:
        raise ValueError(f"{REFINE_AUDIO_SIGMA_ENV} is a noise level above 0 and below 1, got {raw!r}")
    if refine_steps(env) > 1:
        raise ValueError(f"{REFINE_AUDIO_SIGMA_ENV} is the level of a refine pass of one forward: {REFINE_STEPS_ENV}=1")
    if fast_sound(env) == "grid4":
        raise ValueError(f"{REFINE_AUDIO_SIGMA_ENV} and {FAST_SOUND_ENV}=grid4 both set the refine pass's sound level")
    return sigma


#: `MINIMAX_H3_REFINE_COLOR=const` has the refine pass keep the clip's colour: the pass's own first latent frame
#: stays, and every later one moves, per channel, by one amount, the mean of what would put each back where it
#: stood against the first before the pass. `off` leaves the pass's rows alone. Unset, `REFINE_COLOR_CONST` picks.
#: A job with references does not read it: its refine pass leaves its rows alone.
#: `const` does nothing on a job with no refine pass, and on the 8 + 3 start-picture job it adds to the trim of
#: `MINIMAX_H3_CHROMA_RAMP_TRIM`.
REFINE_COLOR_ENV = "MINIMAX_H3_REFINE_COLOR"
#: The jobs whose refine pass keeps the colour by default, in `PROMPT_TEXT_ONLY`'s form: ErosMax's 3 + 1 job with a
#: start and a last frame. The 8 + 3 start-frame job is not listed: there it raises the flicker on sign text.
#: A two-pass entry's low-res first pass is `PROMPT_TEXT_ONLY_FIRST_PASS` (2/3 size, learned upscaler), the one
#: constant `_lists` reads for both tables: a change of it for the text-only jobs moves this default to a first pass
#: that is not measured here.
REFINE_COLOR_CONST: Mapping[
    str, tuple[tuple[tuple[int, int], int | None, tuple[str, ...], int, int, int, str], ...]
] = {
    EROS_MAX_V1_TURBO: (((1344, 768), 10, ("first", "last"), 3, 3, 1, "euler"),),
}


def refine_color(
    env: Mapping[str, str],
    weights: str | None,
    keyframe_anchors: Sequence[str],
    recipe: tuple[int, int, int],
    size: tuple[int, int],
    num_latent_frames: int,
) -> bool:
    """Whether a refine pass keeps the clip's colour: what `MINIMAX_H3_REFINE_COLOR` says, else whether
    `REFINE_COLOR_CONST` lists the job (`_lists`)."""
    asked = env.get(REFINE_COLOR_ENV)
    if asked is not None:
        if asked not in ("const", "off"):
            raise ValueError(f"{REFINE_COLOR_ENV} is 'const' or 'off', got {asked!r}")
        return asked == "const"
    return _lists(REFINE_COLOR_CONST, env, weights, keyframe_anchors, recipe, size, num_latent_frames)


# fl2va keyframe rows in the prompt arena, fixed by the checkpoint. Per keyframe: "<Picture i>: "
# label (6 tokens), <|vision_start|>, one <|image_pad|> per merged 32x32 patch, <|vision_end|>.
# The largest canvas resolve_canvas_size can produce is 576x1856 (a 1:4 keyframe snaps above the
# area cap) = 18*58 = 1044 patches -> 1052 rows/keyframe; two keyframes = 2104 -> 2112 tile-aligned.
MINIMAX_H3_MAX_KEYFRAME_TOKENS = 2112

# Longest prompt a t2va/fl2va deployment accepts; the prompt arena cap is derived from it. The
# default 3008 fills a 5120-row prompt arena (5120 - 2112), the arena the shipped bucket ladder was
# sized around; the model itself imposes no prompt limit. Must be a multiple of TILE_SIZE so the
# derived cap stays tile-aligned, and the caps sum must still fit the top rung (3680 with the
# default ladder).
MINIMAX_H3_MAX_TEXT_TOKENS = int(os.environ.get("MINIMAX_H3_MAX_TEXT_TOKENS", 3008))

# Served ref2va image resize mode; other modes are rejected on the request path.
MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE = "match"

# Vision-tower patches at the reference caps: every image and every video block at the canvas area
# cap (4 patches per 32x32 merged token, 4,032 per block, which `match` never exceeds) and every
# video at the longest duration (16 blocks): 229,824.
MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES = 4 * MINIMAX_H3_MAX_PIXELS // MINIMAX_H3_CANVAS_MULTIPLE**2
MINIMAX_H3_MAX_REFERENCE_PATCHES = MINIMAX_H3_MAX_REFERENCE_BLOCK_PATCHES * (
    MINIMAX_H3_MAX_REFERENCE_IMAGES
    + MINIMAX_H3_MAX_REFERENCE_VIDEOS
    * len(sample_reference_video_frames(np.zeros((MINIMAX_H3_MAX_NUM_FRAMES, 1, 1, 3), np.uint8))[1])
)

# MiniMax API limits on an fl2va keyframe (server-enforced).
MINIMAX_H3_KEYFRAME_MIN_SIDE = 256
MINIMAX_H3_KEYFRAME_MAX_SIDE = 5760


def minimax_h3_parse_aspect_ratio(value: str) -> tuple[int, int]:
    """`"16:9"` -> `(16, 9)`, restricted to the published set (rejects rather than rounds)."""
    text = str(value).strip().replace("x", ":").replace("/", ":")
    parts = text.split(":")
    if len(parts) != 2 or not all(part.strip().isdigit() for part in parts):
        raise ValueError(
            f"aspect_ratio must look like 'W:H' (got {value!r}); supported: "
            + ", ".join(f"{w}:{h}" for w, h in MINIMAX_H3_ASPECT_RATIOS)
        )
    pair = (int(parts[0]), int(parts[1]))
    if pair not in MINIMAX_H3_ASPECT_RATIOS:
        raise ValueError(
            f"aspect_ratio {pair[0]}:{pair[1]} is not served; supported: "
            + ", ".join(f"{w}:{h}" for w, h in MINIMAX_H3_ASPECT_RATIOS)
        )
    return pair


def minimax_h3_frames_are_aligned(num_frames: int) -> bool:
    """`num_frames` must be `17n + 5`: 124, 243, 362, ..."""
    return (
        num_frames >= MINIMAX_H3_LATENTS_PER_CHUNK
        and num_frames % MINIMAX_H3_FRAMES_PER_CHUNK == MINIMAX_H3_LATENTS_PER_CHUNK
    )


def validate_duration(duration_s: float) -> None:
    """`duration_s` must be one of the served whole-second durations."""
    if duration_s != int(duration_s) or int(duration_s) not in MINIMAX_H3_DURATIONS_S:
        raise ValueError(
            f"duration must be a whole number of seconds from {MINIMAX_H3_DURATIONS_S[0]} "
            f"to {MINIMAX_H3_DURATIONS_S[-1]}; got {duration_s:g}"
        )


def validate_num_frames(num_frames: int) -> None:
    """`num_frames` must align into the frame counts the served durations produce, 4 s (107) to 15 s (362).

    Bounds are on the aligned count so a request of exactly 15 s, which aligns up to 15.083 s, is served.
    """
    aligned = align_num_frames(num_frames)
    if not MINIMAX_H3_MIN_NUM_FRAMES <= aligned <= MINIMAX_H3_MAX_NUM_FRAMES:
        raise ValueError(
            f"num_frames {num_frames} aligns to {aligned} ({aligned / MINIMAX_H3_FPS:.2f} s); served lengths are "
            f"{MINIMAX_H3_MIN_NUM_FRAMES} to {MINIMAX_H3_MAX_NUM_FRAMES} frames "
            f"({MINIMAX_H3_DURATIONS_S[0]} to {MINIMAX_H3_DURATIONS_S[-1]} s)"
        )


def validate_request(
    *,
    image: Image.Image | None,
    last_image: Image.Image | None,
    references: Sequence[MiniMaxH3Reference] | None,
    aspect_ratio: tuple[int, int],
    height: int | None,
    width: int | None,
    num_frames: int | None,
) -> None:
    """Reject a request outside the served envelope. A `num_frames` of None is left to the references."""
    validate_input(
        image=image,
        last_image=last_image,
        references=references,
        aspect_ratio=aspect_ratio,
        height=height,
        width=width,
    )
    if num_frames is not None:
        validate_num_frames(num_frames)


def validate_input(
    *,
    image: Image.Image | None,
    last_image: Image.Image | None,
    aspect_ratio: tuple[int, int],
    height: int | None,
    width: int | None,
    references: Sequence[MiniMaxH3Reference] | None = None,
) -> None:
    """Reject inputs outside the served envelope; references make it ref2va, any keyframe fl2va."""
    if (height is None) != (width is None):
        raise ValueError("pass both height and width, or neither")
    if references is not None:
        if image is not None or last_image is not None:
            raise ValueError("references (ref2va) and image/last_image (fl2va) are different tasks")
        validate_ref2va(aspect_ratio=aspect_ratio, height=height, width=width)
    elif image is None and last_image is None:
        validate_t2va(aspect_ratio=aspect_ratio, height=height, width=width)
    else:
        validate_fl2va(image=image, last_image=last_image, height=height, width=width)


def validate_t2va(*, aspect_ratio: tuple[int, int], height: int | None, width: int | None) -> None:
    """`aspect_ratio` must be a published ratio unless an explicit canvas replaces it."""
    _validate_canvas("T2VA", aspect_ratio, height, width)


def validate_fl2va(
    *,
    image: Image.Image | None,
    last_image: Image.Image | None,
    height: int | None,
    width: int | None,
) -> None:
    """Every keyframe must be within the aspect ratio limits, and an explicit canvas must be servable."""
    for name, keyframe in (("image", image), ("last_image", last_image)):
        if keyframe is not None:
            _validate_keyframe_aspect_ratio(name, *keyframe.size)
    if height is not None:
        _validate_explicit_canvas(height, width)


def _validate_keyframe_aspect_ratio(name: str, width: int, height: int) -> None:
    if not MINIMAX_H3_MIN_ASPECT_RATIO <= width / height <= MINIMAX_H3_MAX_ASPECT_RATIO:
        raise ValueError(f"{name} is {width}x{height}; its aspect ratio must be from 1:4 to 4:1")


def validate_ref2va(*, aspect_ratio: tuple[int, int], height: int | None, width: int | None) -> None:
    """`aspect_ratio` must be a published ratio unless an explicit canvas replaces it."""
    _validate_canvas("Ref2VA", aspect_ratio, height, width)


def _validate_canvas(task: str, aspect_ratio: tuple[int, int], height: int | None, width: int | None) -> None:
    if height is not None:
        _validate_explicit_canvas(height, width)
    elif aspect_ratio not in MINIMAX_H3_ASPECT_RATIOS:
        raise ValueError(
            f"aspect_ratio {aspect_ratio} is not served for {task}; supported: "
            + ", ".join(f"{w}:{h}" for w, h in MINIMAX_H3_ASPECT_RATIOS)
        )


def _validate_explicit_canvas(height: int, width: int) -> None:
    # Derived canvases may round slightly above the area cap; an explicit one may not.
    if height % MINIMAX_H3_CANVAS_MULTIPLE or width % MINIMAX_H3_CANVAS_MULTIPLE:
        raise ValueError(f"canvas {height}x{width} must be a multiple of {MINIMAX_H3_CANVAS_MULTIPLE} on both axes")
    if height * width > MINIMAX_H3_MAX_PIXELS:
        raise ValueError(f"canvas {height}x{width} exceeds the {MINIMAX_H3_MAX_PIXELS}-pixel area cap")
    if not MINIMAX_H3_MIN_ASPECT_RATIO <= (width / height) <= MINIMAX_H3_MAX_ASPECT_RATIO:
        raise ValueError(f"canvas {height}x{width} is outside the 1:4 to 4:1 aspect ratio range")


@dataclass(frozen=True)
class MiniMaxH3ReferenceInfo:
    """Container metadata for one ref2va reference; `size` is `(width, height)`."""

    name: str
    kind: str
    size: tuple[int, int] | None = None
    fps: float | None = None
    audio_channels: int | None = None


class MiniMaxH3AdmissionError(ValueError):
    """Every reason `admit_request` rejected a request.

    `errors` holds `(name, message)` pairs: `name` is the keyframe key or `MiniMaxH3ReferenceInfo.name`
    the problem is about, or None when it is about the request as a whole.
    """

    def __init__(self, errors: list[tuple[str | None, str]]):
        super().__init__("; ".join(message for _, message in errors))
        self.errors = errors


def _collect(errors: list[tuple[str | None, str]], name: str | None, check, *args) -> None:
    try:
        check(*args)
    except ValueError as error:
        errors.append((name, str(error)))


def _check_reference_media(reference: MiniMaxH3ReferenceInfo) -> None:
    if reference.kind == "video" and not (reference.fps and reference.fps > 0):
        raise ValueError(f"{reference.name} reports no frame rate")
    if reference.kind == "audio" and reference.audio_channels is None:
        raise ValueError(f"{reference.name} has no audio stream")
    if reference.audio_channels is not None and reference.audio_channels not in (1, MINIMAX_H3_AUDIO_CHANNELS):
        raise ValueError(f"{reference.name} has {reference.audio_channels} audio channels; must be mono or stereo")


def admit_request(
    *,
    aspect_ratio: str | None,
    duration_s: float | None,
    height: int | None,
    width: int | None,
    keyframe_sizes: Mapping[str, tuple[int, int]] | None = None,
    references: Sequence[MiniMaxH3ReferenceInfo] | None = None,
) -> None:
    """Reject an unserved request from metadata alone, before queueing; `validate_request` checks decoded inputs.

    Raises `MiniMaxH3AdmissionError` listing every problem found, not only the first.
    """
    errors: list[tuple[str | None, str]] = []
    if aspect_ratio is not None:
        _collect(errors, None, minimax_h3_parse_aspect_ratio, aspect_ratio)
    if duration_s is not None:
        _collect(errors, None, validate_duration, duration_s)
    if (height is None) != (width is None):
        errors.append((None, "pass both height and width, or neither"))
    elif height is not None:
        _collect(errors, None, _validate_explicit_canvas, height, width)
    for name, size in (keyframe_sizes or {}).items():
        _collect(errors, name, _validate_keyframe_aspect_ratio, name, *size)
    if references is not None:
        if keyframe_sizes:
            errors.append((None, "references (ref2va) and keyframes (fl2va) are different tasks"))
        _collect(errors, None, check_reference_kinds, [reference.kind for reference in references])
    for reference in references or ():
        if reference.size is not None:
            _collect(errors, reference.name, check_reference_aspect_ratio, reference.name, *reference.size)
        _collect(errors, reference.name, _check_reference_media, reference)
    if errors:
        raise MiniMaxH3AdmissionError(errors)


def served_canvases() -> tuple[tuple[int, int], ...]:
    """The unique `(height, width)` canvases the served aspect ratios resolve to, in ratio order."""
    seen: dict[tuple[int, int], None] = {}
    for aspect_width, aspect_height in MINIMAX_H3_ASPECT_RATIOS:
        seen.setdefault(resolve_canvas_size(aspect_width, aspect_height), None)
    return tuple(seen)


def served_reference_image_sizes(target_height: int, target_width: int) -> tuple[tuple[int, int], ...]:
    """One representative match-mode `(height, width)` per distinct vision-run token count."""
    by_tokens: dict[int, tuple[int, int]] = {}
    multiple = MINIMAX_H3_CANVAS_MULTIPLE
    large = 4096
    for height in range(multiple, large + 1, multiple):
        for width in range(multiple, large + 1, multiple):
            if width > 4 * height or height > 4 * width:
                continue
            size = resolve_reference_image_size(
                width,
                height,
                mode=MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE,
                target_width=target_width,
                target_height=target_height,
            )
            by_tokens.setdefault((size[0] // multiple) * (size[1] // multiple), size)
    return tuple(by_tokens[tokens] for tokens in sorted(by_tokens))


def served_reference_canvases() -> tuple[tuple[int, int], ...]:
    """One served canvas per distinct area (same-area canvases produce identical run shapes)."""
    by_area: dict[int, tuple[int, int]] = {}
    for canvas in served_canvases():
        by_area.setdefault(canvas[0] * canvas[1], canvas)
    return tuple(by_area[area] for area in sorted(by_area))


def decodable_canvases() -> tuple[tuple[int, int], ...]:
    """Every `(height, width)` canvas `resolve_canvas_size` produces over the 1:4 to 4:1 range, sorted.

    A keyframe's canvas depends only on its aspect ratio, so holding the long side at the maximum and
    sweeping the short side covers every canvas, including those of the published ratios.
    """
    long_side = MINIMAX_H3_KEYFRAME_MAX_SIDE
    short_min = max(MINIMAX_H3_KEYFRAME_MIN_SIDE, -(-long_side // 4))
    canvases = set()
    for short in range(short_min, long_side + 1):
        canvases.add(resolve_canvas_size(long_side, short))
        canvases.add(resolve_canvas_size(short, long_side))
    return tuple(sorted(canvases))


# Vision-tower patches of the largest keyframe (4 per merged 32x32 patch). The tower's ring SDPA runs
# only for a single unpadded keyframe, so this bounds its K/V gather on the non-ref2va tasks.
MINIMAX_H3_MAX_DECODABLE_KEYFRAME_PATCHES = max(
    4 * (height // MINIMAX_H3_CANVAS_MULTIPLE) * (width // MINIMAX_H3_CANVAS_MULTIPLE)
    for height, width in decodable_canvases()
)


def served_keyframe_layouts(patch_alignment: int) -> tuple[tuple[int, tuple[int, int]], ...]:
    """One `(n_keyframes, canvas)` per vision-tower program set an fl2va request can reach.

    The tower pads the patch count to `patch_alignment`. It runs ring attention only for one keyframe
    that needs no pad; everything else is windowed, and windowed programs depend only on the padded
    size (the window count is kept out of the key).
    """
    canvases = decodable_canvases()
    multiple = MINIMAX_H3_CANVAS_MULTIPLE

    def patches(canvas: tuple[int, int]) -> int:
        return 4 * (canvas[0] // multiple) * (canvas[1] // multiple)

    by_key: dict[tuple[int, bool], tuple[int, tuple[int, int]]] = {}
    for n_keyframes in (1, 2):
        for canvas in sorted(canvases, key=lambda canvas: (patches(canvas), canvas)):
            total = n_keyframes * patches(canvas)
            padded = -(-total // patch_alignment) * patch_alignment
            by_key.setdefault((padded, n_keyframes == 1 and padded == total), (n_keyframes, canvas))
    return tuple(by_key[key] for key in sorted(by_key))


def served_envelope(task: str, *, patch_alignment: int | None = None) -> Iterator:
    """The vision-layout warm units a deployment must compile.

    t2va yields `(n_keyframes, canvas)` and needs the vision tower's `patch_alignment`
    (`sp_factor * TILE_SIZE`); ref2va yields `(canvas, image_size)`.
    """
    if task == "t2va":
        if patch_alignment is None:
            raise ValueError("served_envelope('t2va') needs patch_alignment")
        yield 0, None
        yield from served_keyframe_layouts(patch_alignment)
        return
    if task != "ref2va":
        raise NotImplementedError(f"served_envelope is not defined for task {task!r}")
    for canvas in served_reference_canvases():
        for size in served_reference_image_sizes(*canvas):
            yield canvas, size
