# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 `t2va` and `fl2va`: a prompt, optionally a first and/or last keyframe, in; a video and
its synchronized soundtrack out.

Structured as the reference `MiniMaxH3Blocks` sequence so the two can be read side by side ---
setup, text encode, keyframe VAE encode, layout, latents, timesteps, denoise, decode. The reference
is guidance-distilled: one forward per step, no unconditional branch, no guider.

The three tasks the reference's `_workflow_map` names are all reachable from one `__call__`:
`t2va` (prompt only), `fl2va` (`image=`) and `fl2va_last_frame` (`last_image=`), plus both keyframes
together. A keyframe enters at two independent places --- the conditioner, as a `<Picture i>:` label
and a vision block whose rows are *video*-tagged, and the video VAE, as one noise-augmented anchor
frame of conditioning rows pinned at `t = 0.999` for every denoising step.

What runs where
---------------
The packed sequence holds all three modalities at once and is denoised by one 50-layer stack on
the mesh (TP=4 on axis 0, SP on axis 1 -- 8 on a Galaxy, 32 on a quad; see `_PRESETS_BH` /
`_PRESETS_WH`).
Everything that decides *which* row gets which treatment is host-side and
already gated bit-exact against the reference --- the layout, the fp64 rotary grid, the per-row
timestep plan, both schedulers. That split is deliberate: those values are checkpoint contracts
where a reassociation is a silent desync between audio and video, and they cost nothing on host.

The scheduler steps run on host too, which is a bringup choice rather than a design one: the two
velocity read-backs are ~7 MB against a ~0.9 s step, and a host loop is debuggable. Moving them to
device is a perf question and out of scope here.

Residency
---------
The three big components do not fit at once: the DiT is ~16.6 GB/device at TP=4 (its adaLN
projections are resident --- this transformer computes modulation on device) and the video VAE
replicates ~9.8 GB of fp32 weights per device for its data-parallel fan-out. They are
registered with the pipeline's ``residency``: loading one stage evicts the others. The text
encoder is the cheap one --- FSDP over the non-TP axis puts it at ~1.6 GB/device --- but its 50 GB
disk read is not, which is why it is kept co-resident by default: every request pays the encode
itself (~2.8 s), never the reload. `coresident=False` evicts each stage and disables tracing.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
import tqdm
from loguru import logger
from PIL import Image, ImageOps

import ttnn
from models.common.utility_functions import is_blackhole, is_wormhole_b0

from ...encoders.qwen3vl.loader_minimax_h3 import (
    MINIMAX_H3_TEXT_ENCODER_LAYER,
    build_minimax_h3_text_encoder,
    build_minimax_h3_vision_tower,
    load_minimax_h3_vision_state_dict,
    minimax_h3_text_encoder_spec,
    minimax_h3_vision_sources,
)
from ...encoders.qwen3vl.model_qwen3vl import (
    create_rope_tensors,
    dynamic_length_warm_rows,
    mrope_position_ids,
    prompt_warm_walk,
    vision_token_runs,
)
from ...encoders.qwen3vl.vision_qwen3vl import pad_patches_for_sp
from ...encoders.vision import vision_cu_seqlens
from ...layers.audio_ops import weights_variant
from ...layers.module import Module
from ...models.audio_vae.minimax_h3.convert_minimax_h3_audio import convert_minimax_h3_audio_state_dict
from ...models.audio_vae.minimax_h3.decoder_minimax_h3_audio import MiniMaxH3AudioDecoder
from ...models.audio_vae.minimax_h3.encoder_minimax_h3_audio import MiniMaxH3AudioEncoder
from ...models.transformers.minimax_h3 import convert_comfy_minimax_h3 as comfy_h3
from ...models.transformers.minimax_h3.adaln_schedule_minimax_h3 import (
    ADALN_PRECOMPUTE_ENV,
    AdalnRowPlan,
    AdalnSchedule,
    AdalnSegment,
    adaln_capacity_rows,
    adaln_precompute_enabled,
)
from ...models.transformers.minimax_h3.adaln_tilerow import DEFAULT_MAX_MIXED_TILES, tilerow_remap
from ...models.transformers.minimax_h3.agmm_config import AgmmMode
from ...models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from ...models.transformers.minimax_h3.length_classes import uncovered_class_lengths
from ...models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel, prompt_refine_rows
from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass
from ...models.vae.minimax_h3.decoder_minimax_h3 import ATTENTION_HIFI4
from ...models.vae.minimax_h3.latent_upscaler_minimax_h3 import LatentUpscaler
from ...models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig
from ...parallel.config import DiTParallelConfig, EncoderParallelConfig, ParallelFactor, VAEParallelConfig
from ...parallel.manager import CCLManager
from ...utils import cache, dram_probe
from ...utils.conv3d import conv3d_blocking_hash
from ...utils.dbcache import DBCacheConfig
from ...utils.dbcache_runner import DBCache
from ...utils.tensor import bf16_tensor, from_torch, local_device_to_torch, math_fidelity_from_env, pad_single
from ...utils.torch_threads import cap_torch_threads
from ...utils.tracing import StateTensor, Tracer
from ..events import DenoiseStep, PipelineEventCallback, event_section, null_callback
from ..pipeline_api import PipelineAPIMixin
from ..residency import Shard
from .anchor_fade import AnchorFade
from .chroma_ramp import ChromaRampTrim
from .conditioning import MINIMAX_H3_PIXEL_MEAN as _MINIMAX_H3_PIXEL_MEAN
from .conditioning import MINIMAX_H3_PIXEL_STD as _MINIMAX_H3_PIXEL_STD
from .conditioning import encode_keyframes, keyframe_condition_noise
from .packing import (
    MINIMAX_H3_ADALN_ROLES,
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_AUDIO_LATENTS_PER_SECOND,
    MINIMAX_H3_FPS,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_MAX_DURATION,
    MINIMAX_H3_MODALITY_NUM,
    MINIMAX_H3_TEXT_TAG,
    MINIMAX_H3_VIDEO_TAG,
    MiniMaxH3PackedSequence,
    adaln_indices,
    audio_latent_num_frames,
    build_packed_sequence,
    build_rope_tables,
    build_slot_routing,
    padded_sequence_length,
    patchify_video_latents,
    prepare_keyframe_image,
    resolve_canvas_size,
    slot_levels,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from .packing_ref2va import (
    MINIMAX_H3_MAX_REFERENCE_IMAGES,
    MiniMaxH3PreparedReference,
    MiniMaxH3Reference,
    build_ref2va_packed_sequence,
    build_ref2va_presentation,
    sample_reference_video_frames,
)
from .policy import (
    ANCHOR_FADE_ENV,
    EROS_MAX_BETA7_FIX1,
    FAST_SOUND_ENV,
    FIRST_LATENT_HOLD_ENV,
    LOWRES_SCALE_ENV,
    LOWRES_UPSCALE_ENV,
    MINIMAX_H3_DURATIONS_S,
    MINIMAX_H3_MAX_DECODABLE_KEYFRAME_PATCHES,
    MINIMAX_H3_MAX_KEYFRAME_TOKENS,
    MINIMAX_H3_MAX_REFERENCE_PATCHES,
    MINIMAX_H3_MAX_TEXT_TOKENS,
    MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE,
    MINIMAX_H3_STEP_CACHE_DEFAULTS,
    MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS,
    PRUNED_SPEED_DEFAULTS_OFF,
    REFINE_STEPS_ENV,
    SAMPLER_ENV,
    SOL_DEFAULT_ON_REF,
    SOL_DEFAULT_ON_T2VA,
    SOL_DEFAULT_ON_WEIGHTS,
    SOL_DENSE_JOB_ENV,
    SOL_DENSE_STEPS_JOB_ENV,
    SOL_PRESET_TASK,
    VAE_DECODER_FIDELITY_ENV,
    VAE_TILE_OVERLAP_ENV,
    SolSchedule,
    align_num_frames,
    chroma_picture_ref,
    chroma_ramp_trim,
    decodable_canvases,
    fast_sound,
    get_num_frames,
    image_keyframe_anchors,
    lcm_device_step,
    pdd_step_nodes,
    prompt_keyframes,
    prompt_references,
    refine_color,
    refine_denoise,
    refine_sound,
    refine_sound_listed,
    refine_steps,
    sampler,
    served_canvases,
    served_envelope,
    served_reference_image_sizes,
    sol_ref_job_kind,
    sol_schedule,
    sol_sparse_steps,
    step_cache_default,
    vae_tile_overlap,
    vae_tile_overlap_32_jobs,
    validate_request,
)
from .references import (
    MINIMAX_H3_AUDIO_HOP,
    MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS,
    encode_references,
    pad_waveform_to_max_duration,
    prepare_references,
    reference_condition_shapes,
    split_condition_blocks,
)
from .scheduler import MiniMaxH3Scheduler, refine_sigmas, shift_sigmas
from .sound_column import SoundColumnGeometry
from .vsa_geometry import MiniMaxH3VSAGeometry, build_vsa_geometry, prefix_segments_from_layout, vsa_min_padded_len
from .weights_minimax_h3 import resolve_weights_dir

# ImageNet statistics; the video VAE emits normalized RGB and the pipeline reverts it. Imported from
# `conditioning` rather than restated: the keyframe path normalizes *into* the VAE with these and the
# decode path reverts *out* of it with them, so two copies would make a drift a silent asymmetric
# bug -- encode with one, decode with the other -- rather than an obvious one.
MINIMAX_H3_PIXEL_MEAN = _MINIMAX_H3_PIXEL_MEAN
MINIMAX_H3_PIXEL_STD = _MINIMAX_H3_PIXEL_STD

# The timestep a ref2va reference soundtrack's rows run at: a literal 1.0, every step. They are
# clean -- posterior mean, no fp16 round trip, no noise augmentation -- unlike the visual
# conditioning rows, which sit at max(t, 0.999). See `references.py`.
MINIMAX_H3_AUDIO_CONDITION_TIMESTEP = 1.0
# `prepare_modulation`'s stacked timestep rows are padded to this, so its programs (and the per-step row lookup's)
# are the same for every step count that fits: the warmup's short denoise compiles them, and a request that needs
# more rows is rejected instead of compiling new ones.
ADALN_PREPARED_ROWS = 256

# Read from the two scheduler_config.json files, which hold nothing else. Distillation adapters may
# need other shifts.
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0


_AUDIO_T_FACTOR_ENV = "MINIMAX_H3_AUDIO_T_FACTOR"
_DEFAULT_AUDIO_T_FACTOR = 8
_AUDIO_PACK_BANDS = {5: 2, 6: 4}


def _requested_audio_t_factor(audio_t_factor: int | None, default: int = _DEFAULT_AUDIO_T_FACTOR) -> tuple[int, bool]:
    """Explicit kwarg wins; else MINIMAX_H3_AUDIO_T_FACTOR; else `default`. Returns (factor, from_env)."""
    if audio_t_factor is not None:
        return audio_t_factor, False
    raw = os.environ.get(_AUDIO_T_FACTOR_ENV)
    if raw is None:
        return default, False
    try:
        return int(raw), True
    except ValueError:
        raise ValueError(f"{_AUDIO_T_FACTOR_ENV}={raw!r} must be an integer T-shard factor") from None


_DYNAMIC_LENGTH_ENV = "MINIMAX_H3_DYNAMIC_LENGTH"
_STEP_CACHE_ENV = "MINIMAX_H3_STEP_CACHE"
_PROMPT_REUSE_ENV = "MINIMAX_H3_PROMPT_REUSE"
#: Requests a pipeline remembers for a repeat. One seen twice keeps its prompt encode on the host: about 22 MB with
#: two keyframes.
_PROMPT_REUSE_KEPT = 4
#: =1, read per request: a request whose pictures repeat, all of them in the same order, skips the vision tower.
_VISION_REUSE_ENV = "MINIMAX_H3_VISION_REUSE"
#: Picture sets a pipeline remembers. One seen twice keeps its tower output on the host, about 340 MB for two 1344x768
#: pictures on a 4x8 mesh.
_VISION_REUSE_KEPT = 4
_KEYFRAME_REUSE_ENV = "MINIMAX_H3_KEYFRAME_REUSE"
_CONDITION_SHORT_ENV = "MINIMAX_H3_CONDITION_SHORT_ROWS"  # =0: every request uploads its cap's condition rows
#: Keyframe sets a pipeline keeps the VAE rows of, for a request that sends the same pictures again.
_KEYFRAME_REUSE_KEPT = 4
#: A refine pass draws its fresh noise at the request's seed plus this, clear of the first pass's draws.
_REFINE_SEED_OFFSET = 1000


def _refine_seed(seed: int) -> int:
    """The seed a refine pass draws from: the request's plus `_REFINE_SEED_OFFSET`, in `manual_seed`'s range."""
    return (seed + _REFINE_SEED_OFFSET) % 2**64


def _picture_digest(image: Image.Image, label: str = "") -> str:
    return hashlib.sha256(f"{label}{image.mode}:{image.size}".encode() + image.tobytes()).hexdigest()


def prompt_reuse_key(
    flavor: str,
    prompt: str,
    keyframes: Sequence[Image.Image],
    references: Sequence[MiniMaxH3PreparedReference] = (),
) -> tuple[str, ...]:
    """What a request's prompt encode depends on: its task, the prompt text, each fitted keyframe's size and pixels,
    and each prepared reference's kind, soundtrack label and the pixels the conditioner reads of it."""

    def reference_key(reference: MiniMaxH3PreparedReference) -> str:
        label = f"{reference.kind}:{reference.has_audio}"
        if reference.kind == "image":
            return _picture_digest(reference.image, f"{label}:")
        if reference.kind == "video":
            digest = hashlib.sha256(label.encode())
            for frame in sample_reference_video_frames(reference.frames)[0]:
                digest.update(f"{frame.shape}".encode())
                digest.update(np.ascontiguousarray(frame))
            return digest.hexdigest()
        return label

    return (
        flavor,
        prompt,
        *(_picture_digest(k) for k in keyframes),
        *(reference_key(reference) for reference in references),
    )


def _step_cache_threshold(default: str = "") -> float:
    """MINIMAX_H3_STEP_CACHE: a step reuses the last computed step's blocks 1.. while the relative L1 change of its
    first block's residual stays below this. Unset takes `default`, the request's own value ("" for none); 0 turns
    the cache off."""
    raw = os.environ.get(_STEP_CACHE_ENV, "").strip() or default or "0"
    try:
        threshold = float(raw)
    except ValueError:
        threshold = -1.0
    if not 0.0 <= threshold < float("inf"):
        raise ValueError(f"{_STEP_CACHE_ENV}={raw!r}: expected one threshold such as 0.08807, or 0 for off")
    return threshold


def _requested_dynamic_length(dynamic_length: bool | None, default: bool) -> tuple[bool, bool]:
    """Explicit kwarg wins; else MINIMAX_H3_DYNAMIC_LENGTH=0|1; else `default`. Returns (dynamic, from_env)."""
    if dynamic_length is not None:
        return bool(dynamic_length), False
    raw = os.environ.get(_DYNAMIC_LENGTH_ENV)
    if raw is None:
        return default, False
    if raw not in ("0", "1"):
        raise ValueError(f"{_DYNAMIC_LENGTH_ENV}={raw!r} must be '0' or '1'")
    return raw == "1", True


def _resolve_max_sequence_length(
    bucket_ladder: tuple[int, ...],
    max_sequence_length: int | None,
    *,
    bucket_denoise: bool,
    dynamic_length: bool,
    sp_alignment: int,
) -> int:
    """The admission cap: the top rung when bucketed, an explicit length when dynamic (default: that rung). Both
    paths size the K/V gather pair from it, so on the bucketed path it may not sit below the top rung, which the
    higher rungs would then overflow."""
    cap = bucket_ladder[-1] if max_sequence_length is None else int(max_sequence_length)
    if dynamic_length:
        validate_bucket_ladder((cap,), sp_alignment)
    elif bucket_denoise and cap < bucket_ladder[-1]:
        raise ValueError(
            f"max_sequence_length {cap} is below the top rung {bucket_ladder[-1]}: the bucketed path sizes the K/V "
            "gather pair for every rung; raise it or shorten the ladder"
        )
    return cap


class _DenoisePath(NamedTuple):
    trace_denoise: bool
    bucket_denoise: bool
    dynamic_length: bool
    dynamic_from_env: bool

    @property
    def name(self) -> str:
        if self.dynamic_length:
            return "dynamic length"
        if self.trace_denoise:
            return "bucketed, traced"
        return "bucketed" if self.bucket_denoise else "unbucketed"


def _resolve_denoise_path(
    preset: Mapping,
    *,
    trace_denoise: bool | None,
    bucket_denoise: bool | None,
    bucket_ladder: tuple[int, ...] | None,
    dynamic_length: bool | None,
    coresident: bool,
) -> _DenoisePath:
    """The denoise path the constructor kwargs select on `preset`.

    `dynamic_length` resolves kwarg > MINIMAX_H3_DYNAMIC_LENGTH > preset, and the preset's dynamic default
    yields to a caller that pinned the bucketed path by any of `trace_denoise`, `bucket_denoise` or
    `bucket_ladder`; the topology does not enter (a line's unfused collectives key without the row count too). A
    preset's `trace_denoise` belongs to its bucketed path (the quad's), so a dynamic request (kwarg or env) takes
    the eager path instead of it. A dynamic request beside an explicit `trace_denoise=True` or
    `bucket_denoise=True` is contradictory and raises; a ladder beside it only supplies the default
    `max_sequence_length`.
    """
    trace = (preset.get("trace_denoise", False) if trace_denoise is None else trace_denoise) and coresident
    pinned = trace_denoise is not None or bucket_denoise is not None or bucket_ladder is not None
    dynamic, from_env = _requested_dynamic_length(dynamic_length, preset.get("dynamic_length", False) and not pinned)
    if dynamic and trace:
        if trace_denoise:
            raise ValueError("dynamic_length is eager-only: a captured denoise trace cannot take a new length")
        trace = False
    if dynamic and bucket_denoise:
        raise ValueError("dynamic_length and bucket_denoise=True select both denoise paths; pass one of them")
    bucket = preset.get("bucket_denoise", False) if bucket_denoise is None else bucket_denoise
    return _DenoisePath(bool(trace), bool(trace or (bucket and not dynamic)), dynamic, from_env)


_DIT_FSDP_ENV = "MINIMAX_H3_DIT_FSDP"
# A denoise re-capture releases only the denoise traces (default); =0 also releases the audio decoder's,
# as before, which drops the vocoder's tpad masks so the next audio capture writes them inside the trace.
_RECAPTURE_KEEPS_AUDIO_ENV = "MINIMAX_H3_RECAPTURE_KEEPS_AUDIO"


def _resolve_dit_fsdp(preset: Mapping, *, dit_fsdp: bool | None, task: str, dynamic_length: bool) -> tuple[bool, str]:
    """MINIMAX_H3_DIT_FSDP=0|1 > kwarg > preset; else on for dynamic-length ref2va only, whose cap-sized gather
    pair does not fit beside unsharded weights on a 4x8. Returns (dit_fsdp, source) for the construction log."""
    raw = os.environ.get(_DIT_FSDP_ENV)
    if raw is not None:
        if raw not in ("0", "1"):
            raise ValueError(f"{_DIT_FSDP_ENV} must be '0' or '1'")
        return raw == "1", f"from {_DIT_FSDP_ENV}"
    if dit_fsdp is not None:
        return bool(dit_fsdp), "kwarg"
    if "dit_fsdp" in preset:
        return bool(preset["dit_fsdp"]), "preset"
    if dynamic_length and task == "ref2va":
        return True, "dynamic ref2va"
    return False, "default"


def _resolve_encoder_dynamic_length(
    requested: bool | None, preset: Mapping, *, dynamic_length: bool, task: str
) -> bool:
    """kwarg, else on with `dynamic_length` where the preset enables it (the meshes the encoder's path is tested
    on), not for ref2va."""
    if requested is not None:
        return bool(requested)
    return dynamic_length and task != "ref2va" and preset.get("encoder_dynamic_length", False)


def _resolve_audio_t_shard(
    requested_factor: int, mesh_shape: tuple[int, ...], tp_axis: int, sp_axis: int
) -> tuple[int, int | None]:
    """Largest factor in (32, 8, 4) that is <= requested and matches a mesh axis (TP before SP), else
    (1, None) unsharded. Never shards higher than requested, so the default request of 8 caps the
    chain at 8; 32 (the quad's inter-host axis) is opt-in via audio_t_factor=32 and unvalidated."""
    for factor in (32, 8, 4):
        if factor <= requested_factor:
            axis = next((ax for ax in (tp_axis, sp_axis) if mesh_shape[ax] == factor), None)
            if axis is not None:
                return factor, axis
    return 1, None


# Cache namespace under TT_DIT_CACHE_DIR. `utils.cache` keys each entry on this plus the subfolder,
# the parallel config, the mesh shape, the dtype and the FSDP flag.
MODEL_NAME = "minimax-h3"

# Padded packed lengths served by resident denoise traces (one capture per rung), multiples of 1024
# for SP alignment. The top rung is the admission cap: a longer request raises.
MINIMAX_H3_BUCKET_LADDER = (22528, 31744, 44032, 61440, 86016, 120832)

# ref2va ladder; the top rung must admit everything the ref2va arena caps do (326432 rows, aligned).
MINIMAX_H3_REF2VA_BUCKET_LADDER = (32768, 61440, 86016, 118784, 176128, 245760, 326656)

# 4x8 ladders: SP=8 aligns to 256, so rungs sit at most ~15% apart. Same top-rung rule as above. #N
MINIMAX_H3_BUCKET_LADDER_4X8 = (
18944, 20224, 21760, 23296, 25088, 26880, 28928, 31232, 33536, 36096, 38912, 41984, 45312, 48896, 52736, 56832, 61184, 66048, 71168, 76800, 82688, 89088, 96000, 103424, 111616, 120320
)  # fmt: skip
# 212992: a 13 s 1344x768 clip with one full-length video + audio reference packs to at most 212887 rows.
MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 = (
    24064, 28416, 33536, 39680, 46848, 55296, 65280, 76800, 90368, 106496, 125440, 147712, 173824,
    204544, 212992, 240640, 283136, 326656,
)  # fmt: skip

# ref2va text-encoder pad targets below the prompt arena cap; the cap itself is always the top rung.
MINIMAX_H3_REF2VA_PRESENTATION_RUNGS = (1024, 4096, 8192, 16384, 32768)
#: Further such targets, e.g. `2560` or `2560,3072`, read when a pipeline is built. Each is one more set of
#: text-encoder programs for the warmup to compile. The rows a prompt leaves in its padding are never read, but its own
#: rows round differently at another target, so a seed's clip changes slightly.
_PRESENTATION_SIZES_ENV = "MINIMAX_H3_REF2VA_PROMPT_SIZES"

# ref2va vision-tower pad targets, in patches; each rung is one set of tower programs. Every 1024 up
# to 14336, then ~7% steps. The bottom rung is the first above the smallest reference block (2112
# patches); the top must cover the reference caps or 4x the prompt arena, whichever is smaller.
MINIMAX_H3_VISION_PATCH_LADDER = (
    3072, 4096, 5120, 6144, 7168, 8192, 9216, 10240, 11264, 12288, 13312, 14336,
    16384, 18432, 20480, 22528, 24576, 26624, 28672, 31744, 34816, 37888, 40960, 44032,
    48128, 52224, 56320, 61440, 66560, 71680, 77824, 83968, 90112, 97280, 104448, 112640,
    121856, 131072, 141312, 152576, 163840, 176128, 189440, 203776, 219136, 230400,
)  # fmt: skip


def validate_bucket_ladder(ladder: tuple[int, ...], alignment: int) -> None:
    """Raise unless `ladder` is non-empty, strictly ascending and rung-aligned to `alignment`."""
    if not ladder:
        raise ValueError("bucket_ladder must not be empty")
    if list(ladder) != sorted(set(ladder)):
        raise ValueError(f"bucket_ladder must be strictly ascending, got {ladder}")
    misaligned = tuple(rung for rung in ladder if rung % alignment)
    if misaligned:
        raise ValueError(f"bucket_ladder rungs {misaligned} are not multiples of sp_factor * TILE = {alignment}")


def ref2va_presentation_ladder(cap: int, alignment: int) -> tuple[int, ...]:
    """The ref2va text-encoder pad targets under the prompt arena cap `cap`, which is the top one."""
    raw = os.environ.get(_PRESENTATION_SIZES_ENV, "").strip()
    try:
        added = [int(size) for size in raw.split(",")] if raw else []
    except ValueError:
        added = [0]
    low = MINIMAX_H3_REF2VA_PRESENTATION_RUNGS[0]  # the warmup's smallest picture does not fit much less
    if any(size < low or size % alignment for size in added):
        raise ValueError(f"{_PRESENTATION_SIZES_ENV}={raw!r} must list multiples of {alignment} from {low} up")
    return (*sorted(rung for rung in {*MINIMAX_H3_REF2VA_PRESENTATION_RUNGS, *added} if rung < cap), cap)


def select_bucket(seq_len: int, ladder: tuple[int, ...]) -> int:
    """The smallest rung >= `seq_len`. The top rung is the admission cap: beyond it raises."""
    for rung in ladder:
        if seq_len <= rung:
            return rung
    raise ValueError(
        f"packed sequence length {seq_len} exceeds the top bucket {ladder[-1]} "
        f"(ladder {ladder}); shorten the request or deploy with a taller ladder"
    )


class SeqLen(NamedTuple):
    padded: int
    logical: int


@dataclass(frozen=True)
class MiniMaxH3ArenaCaps:
    """Fixed per-deployment row capacities of the device arenas; a request exceeding one raises."""

    prompt: int = MINIMAX_H3_MAX_TEXT_TOKENS + MINIMAX_H3_MAX_KEYFRAME_TOKENS
    video_rows: int = 111712
    audio_rows: int = 1216
    condition_video_rows: int = 2112
    condition_audio_rows: int = 1216

    @classmethod
    def for_task(cls, task: str) -> "MiniMaxH3ArenaCaps":
        """Defaults sized to the task's envelope; ref2va needs much larger prompt and conditioning caps."""
        if task == "ref2va":
            # prompt: the largest presentation the reference caps admit (60971 tokens), aligned.
            return cls(prompt=61440, condition_video_rows=149632, condition_audio_rows=2432)
        return cls()

    def validate(self) -> None:
        for cap in fields(self):
            value = getattr(self, cap.name)
            if value <= 0 or value % ttnn.TILE_SIZE:
                raise ValueError(f"arena cap {cap.name}={value} must be a positive multiple of {ttnn.TILE_SIZE}")


@dataclass
class _BucketState:
    """Per-rung device state whose shape depends on the padded length; bound once, never rebound.
    The dynamic-length pipeline keeps a single one, rebound at the live padded length per request.

    Its values depend only on the request's shape (`shape_key`), so a request of the shape they were
    last written for rebuilds nothing: it uploads nothing either while the device copies are trusted, and
    uploads the kept host tensors again where a trace replay may have overwritten them."""

    rope_cos: StateTensor = field(default_factory=StateTensor)
    rope_sin: StateTensor = field(default_factory=StateTensor)
    adaln: StateTensor = field(default_factory=StateTensor)
    tsi: StateTensor = field(default_factory=StateTensor)
    assembly_idx: StateTensor = field(default_factory=StateTensor)
    adaln_tile_map: StateTensor = field(default_factory=StateTensor)
    adaln_expanded: StateTensor = field(default_factory=StateTensor)
    warm: bool = False
    # Warm with the swept table at the rows `agmm_balanced_rows` pins too (a request `_balanced_pins_at` turns down).
    warm_table: bool = False
    shape_key: tuple | None = None
    # The shape's tables as host tensors, by field name; kept only beside device copies that are not trusted.
    host_tables: dict[str, ttnn.Tensor] | None = None
    tile_rows: bool = False
    # The rung's VSA pre-pass; each request writes its geometry into it in place, so the rung's trace replays.
    vsa_prepass: VSAPrepass | None = None

    def holds(self, shape_key: tuple) -> bool:
        """Whether every tensor still holds what a request of this shape wrote."""
        tensors = [self.rope_cos, self.rope_sin, self.adaln, self.tsi, self.assembly_idx]
        if self.tile_rows:
            tensors += [self.adaln_tile_map, self.adaln_expanded]
        return self.shape_key == shape_key and all(tensor.keeps_value for tensor in tensors)

    def kept_tables(self, shape_key: tuple) -> dict[str, ttnn.Tensor] | None:
        """The host tensors a request of this shape uploads again instead of building them."""
        return self.host_tables if self.shape_key == shape_key else None

    def keep(self, shape_key: tuple, host_tables: dict[str, ttnn.Tensor]) -> None:
        """Record the shape the tensors were written for, with its host tensors unless every copy is trusted."""
        self.shape_key = shape_key
        self.host_tables = None if self.holds(shape_key) else host_tables


@dataclass(frozen=True)
class MiniMaxH3Residency:
    """What a mesh preset keeps loaded between requests.

    The tasks in `coresident_tasks` keep every stage loaded across requests; every other task evicts each stage
    before the next one loads. `vae_residency_mode` says what a coresident task does with the video VAE before each
    denoise: "keep" leaves it loaded, and "deallocate" frees its loaded modules (the decoder, and for fl2va the
    keyframe encoder), which reload from the host when they are next needed. "shard_decoder" frees the other modules
    the same way but shards the decoder over the SP axis, so the decode gathers it back over the fabric instead.
    """

    coresident_tasks: tuple[str, ...] = ("t2va", "ref2va")
    vae_residency_mode: str = "keep"

    def __post_init__(self) -> None:
        _check_vae_residency_mode(self.vae_residency_mode)


def _check_vae_residency_mode(mode: str) -> None:
    if mode not in ("keep", "deallocate", "shard_decoder"):
        msg = f"vae_residency_mode must be 'keep', 'deallocate' or 'shard_decoder', got {mode!r}"
        raise ValueError(msg)


# Per-mesh-shape defaults, following `pipelines/wan/pipeline_wan.py`'s `_PRESETS_BH`. An unlisted
# shape raises rather than defaulting, so it cannot silently ring-collective over a line fabric.
#
# TP stays on axis 0 at factor 4 and SP absorbs every extra device: TP does a per-layer collective and
# axis 0 is intra-host, while SP hides its KV all-gather inside ring attention and tolerates the
# inter-host hop. TP=4 also fits the shapes -- 56 // 4 = 14 heads, 5376 % (32 * 4) == 0 for the norms.
_PRESETS_BH: dict[tuple[int, ...], dict] = {
    # One Blackhole Galaxy: the working point MiniMaxH3.md documents.
    (4, 8): {
        "tp_axis": 0,
        "sp_axis": 1,
        "num_links": 2,
        "topology": ttnn.Topology.Ring,
        # Dynamic length by default; the ladder and `bucket_denoise` stay as the backup path (any bucketed
        # kwarg or MINIMAX_H3_DYNAMIC_LENGTH=0 selects it) and the top rung is the default admission cap.
        "dynamic_length": True,
        # With `dynamic_length` the prompt encoder takes its row count at run time too (t2va and fl2va).
        "encoder_dynamic_length": True,
        "bucket_denoise": True,
        "bucket_ladder": {"t2va": MINIMAX_H3_BUCKET_LADDER_4X8, "ref2va": MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8},
        "use_persistent_ccl_buffers": False,
        # A reference soundtrack's encoder runs its waveform trunk time-sharded over the 8 columns.
        "audio_t_shard": True,
        "trace_audio": True,
    },
    # Quad Blackhole Galaxy, 4 MPI hosts x 32 chips. Same axes, links and topology; SP goes 8 -> 32,
    # which moves the SP alignment to 32 * TILE_SIZE = 1024 and re-keys every packed length.
    #
    # `trace_denoise` is quad-only, mirroring Wan's `traced = mesh_shape == (4, 32)`: at SP=32 a step
    # is dispatch-bound, so the trace is what makes the extra devices pay. 4x8 has enough work per
    # chip to not need it and serves the length dynamically; the quad buckets, since a trace freezes it.
    (4, 32): {
        "tp_axis": 0,
        "sp_axis": 1,
        "num_links": 2,
        "topology": ttnn.Topology.Ring,
        # Every stage stays resident: evicting the transformer drops the per-request buffers it caches
        # (the padded-sequence zero rows), and rebuilding those inside a trace capture is a fatal write.
        "residency": MiniMaxH3Residency(),
        "trace_denoise": True,
        # Follows `dynamic_length`, which is opt-in here.
        "encoder_dynamic_length": True,
        "use_persistent_ccl_buffers": True,
        # Unsharded on both paths, as the bucketed quad has always run: the dynamic-ref2va FSDP default is a 4x8
        # rule and a 32-way weight all-gather is unmeasured. Dynamic ref2va on the quad is unmeasured too: its
        # cap-sized K/V gather pair is the 4x8's 2.34 GB per device (it is sized on the global packed length, not
        # per device), so it may not fit beside unsharded weights; MINIMAX_H3_DIT_FSDP=1 opts into the sharding.
        "dit_fsdp": False,
        "bucket_ladder": {"t2va": MINIMAX_H3_BUCKET_LADDER, "ref2va": MINIMAX_H3_REF2VA_BUCKET_LADDER},
        "audio_t_shard": True,
        "audio_t_factor": 32,
        "trace_audio": True,
    },
}

# Wormhole Galaxy. Same axes as Blackhole -- the shape arguments for TP=4 are architectural, not
# per-chip -- but these differ:
#
#   * `residency`: a Wormhole chip has 12 GB of DRAM against Blackhole's 32 GB. t2va keeps its stages loaded across
#     requests except the video VAE, whose decoder each device keeps 1/SP of through the denoise; ref2va's
#     61440-token prompt encode fits beside no other stage, so it evicts each stage before the next loads.
#   * `dit_fsdp: True`: the DiT weights are sharded across the SP axis too and gathered layer by layer.
#   * `num_links: 4`, matching the 4 KB router payload the Wormhole Galaxy meshes open with.
#
# There is no (4, 32) entry: the quad is a Blackhole configuration.
_PRESETS_WH: dict[tuple[int, ...], dict] = {
    (4, 8): {
        "tp_axis": 0,
        "sp_axis": 1,
        "num_links": 4,
        "topology": ttnn.Topology.Ring,
        "residency": MiniMaxH3Residency(coresident_tasks=("t2va",), vae_residency_mode="shard_decoder"),
        "dit_fsdp": True,
        # Dynamic length by default, as on the Blackhole 4x8; the bucket ladder stays as the backup path and the
        # admission cap.
        "dynamic_length": True,
        # Allocated per request: kept resident, it leaves no room for ref2va's token refiner at the 61440-token
        # prompt cap on a 12 GB chip.
        "resident_kv_gather_pair": False,
        "bucket_denoise": True,
        "use_persistent_ccl_buffers": False,
        "bucket_ladder": {"t2va": MINIMAX_H3_BUCKET_LADDER_4X8, "ref2va": MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8},
    },
}


def _presets_for_this_arch() -> tuple[str, dict[tuple[int, ...], dict]]:
    """`(architecture name, preset table)` for the silicon `ttnn` was opened on.

    Matched exactly: Blackhole and Wormhole B0 are the two architectures MiniMax-H3 has been measured
    on. Anything else (Quasar, a future part) is rejected here instead of falling through to one of
    the tables, whose settings are tuned to that silicon's DRAM size and fabric.
    """
    if is_blackhole():
        return "Blackhole", _PRESETS_BH
    if is_wormhole_b0():
        return "Wormhole", _PRESETS_WH
    msg = (
        f"MiniMax-H3 has mesh presets for Blackhole and Wormhole B0 only; this device reports "
        f"architecture {ttnn.get_arch_name()!r}."
    )
    raise NotImplementedError(msg)


def resolve_mesh_preset(mesh_shape: tuple[int, ...], *, required: bool = True) -> dict:
    """The measured defaults for this mesh shape on this architecture, or `{}` when unlisted and
    `required` is False.

    An unlisted shape is only an error when something is left to the preset to fill in; a caller that
    passes every parallel setting explicitly is running an untuned shape deliberately.
    """
    shape = tuple(mesh_shape)
    arch, presets = _presets_for_this_arch()
    preset = presets.get(shape)
    if preset is None:
        if not required:
            return {}
        known = ", ".join(str(s) for s in presets)
        msg = (
            f"no MiniMax-H3 preset for mesh shape {shape} on {arch}; known {arch} shapes are {known}. "
            "Pass tp_axis, sp_axis, num_links and topology explicitly to run an untuned shape."
        )
        raise ValueError(msg)
    # Overridden here because servers open their fabric from this preset; fabric and CCLs must agree.
    override = os.environ.get("MINIMAX_H3_TOPOLOGY")
    if override:
        topologies = {"ring": ttnn.Topology.Ring, "linear": ttnn.Topology.Linear}
        if override.lower() not in topologies:
            raise ValueError(f"MINIMAX_H3_TOPOLOGY must be one of {sorted(topologies)}, got {override!r}")
        preset = {**preset, "topology": topologies[override.lower()]}
    return preset


def draw_request_latents(
    generator: torch.Generator,
    *,
    condition_latent_shapes: tuple[tuple[int, int, int], ...],
    latent_channels: int,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    num_audio_latents: int,
    audio_latent_channels: int,
    patch_size: tuple[int, int, int],
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """`(condition_noise, video_rows, audio_rows)` off one generator, in the reference's draw order.

    The *order* is part of what the seed reproduces, and it is not the obvious one: the keyframe
    conditioning noise is drawn **first**, ahead of the video and then the audio latents. That is
    diffusers' order (`MiniMaxH3KeyframeVaeEncoderStep` runs before `MiniMaxH3PrepareLatentsStep`), not
    sglang's re-seed-per-condition, and getting it wrong changes every latent in the request rather
    than just the conditioning rows.

    A module-level function rather than inline in `__call__` so the order is testable without a mesh.
    With `condition_latent_shapes=()` it draws nothing extra and does not advance the generator, so
    `t2va` at a given seed is unaffected.
    """
    condition_noise = None
    if condition_latent_shapes:
        condition_noise = keyframe_condition_noise(
            condition_latent_shapes, latent_channels, patch_size, generator=generator
        )
    video_latents = torch.randn(
        (1, latent_channels, num_latent_frames, latent_height, latent_width),
        generator=generator,
        dtype=torch.float32,
    )
    video_rows = patchify_video_latents(video_latents, patch_size)
    audio_rows = torch.randn(
        (num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS, audio_latent_channels),
        generator=generator,
        dtype=torch.float32,
    )
    return condition_noise, video_rows, audio_rows


def hold_first_keyframe(condition_rows: torch.Tensor, keyframe_anchors: Sequence[str]) -> torch.Tensor:
    """The encoded keyframes (or their noise), one block each, laid out per anchor: a `first_hold` anchor repeats the
    start image's block after it, so one encode and one noise draw serve both start-image anchors."""
    if "first_hold" not in keyframe_anchors:
        return condition_rows
    if tuple(keyframe_anchors[:2]) != ("first", "first_hold"):
        raise ValueError(f"`first_hold` follows `first`, got {tuple(keyframe_anchors)}")
    block = condition_rows.shape[0] // (len(keyframe_anchors) - 1)
    return torch.cat([condition_rows[:block], condition_rows])


#: `MINIMAX_H3_REQUEST_SDPA_FIDELITY=lofi` (or hifi2, hifi3, hifi4), read per request: the ring joint SDPA multiplies of
#: its forwards run at that fidelity, so one warm worker serves a text job at LoFi and a start picture at HiFi2 with no
#: reload. Each fidelity builds its programs and traces on first use. Unset: the value the blocks were built with
#: (`MINIMAX_H3_SDPA_MM_FIDELITY`). Flash and PDD set their own per forward and do not read it. Refused with dynamic
#: length, whose SDPA configs are built once; the exp ring path (Blackhole) takes no fidelity, as with the built key.
REQUEST_SDPA_FIDELITY_ENV = "MINIMAX_H3_REQUEST_SDPA_FIDELITY"
LOWRES_STEPS_ENV = "MINIMAX_H3_LOWRES_STEPS"
#: `MINIMAX_H3_LOWRES_FREE_PICTURES=1`, read per request: a reference request of free pictures alone runs the first stage
#: `MINIMAX_H3_LOWRES_STEPS` asks for too. Unset or any other value: it runs one pass at full size.
LOWRES_FREE_PICTURES_ENV = "MINIMAX_H3_LOWRES_FREE_PICTURES"
#: `MINIMAX_H3_LOWRES_UPSCALER`: the learned latent upscaler's weights file (the 2D conv file). Read once, at load.
LOWRES_UPSCALER_ENV = "MINIMAX_H3_LOWRES_UPSCALER"
# Weights are named by a sha256, never by a file name: of a transformer file's safetensors header (its tensor
# table and merge recipe), or of the whole adapter file merged into the plain weights.
# (weights, latent frames, latent height, latent width, forwards) -> (low-res first forwards, scale): what a request
# runs when `MINIMAX_H3_LOWRES_STEPS` is unset. A cell is listed only once its clips passed the side-by-side look
# and VBench against full resolution, at the setting they passed with. All are 1344x768 with their first forwards
# at 896x512. `MINIMAX_H3_LOWRES_STEPS=0` turns the stage off for every request. The v1.0 Turbo 10 s cell at 4
# forwards was listed with (3, "2/3") until its 20 seeds showed new artifacts against dense full-resolution steps:
# `MINIMAX_H3_LOWRES_STEPS=3` with `MINIMAX_H3_LOWRES_SCALE=2/3` and `H3_SOL_COUNT_LOWRES=1` runs it as it ran then.
# It was then listed with (2, "2/3"), both full-resolution forwards dense, level with dense on VBench, until 3
# same-noise pairs showed 12-14 % more flicker on still regions and twice dense's one-frame brightness jumps at
# decode joins: `MINIMAX_H3_LOWRES_STEPS=2` with `MINIMAX_H3_LOWRES_SCALE=2/3` runs it as it ran then.
# HyperFlow has no cell: its card describes no low-res pass. Its 10 s cell at 8 forwards was listed with
# (2, "2/3"): `MINIMAX_H3_LOWRES_STEPS=2` with `MINIMAX_H3_LOWRES_SCALE=2/3` runs it as it ran then.
LOWRES_DEFAULTS = {
    (EROS_MAX_BETA7_FIX1, 47, 48, 84, 4): (2, "2/3"),  # 6 s
}
#: `H3_SOL_COUNT_LOWRES=1`: the full-resolution stage counts the forwards of the low-res stage before it as steps of
#: the Sol-Attn schedule, so its forwards past the schedule's dense steps run sparse. Unset or any other value: it
#: counts only its own. No request counts them by default: the v1.0 Turbo 10 s cell at 4 forwards did, until its 20
#: seeds showed new artifacts against dense full-resolution steps.
#: The count says only where the stage starts in the schedule: `policy.sol_schedule` still says which steps run
#: sparse. Under `H3_SOL_ATTN=1` a counted forward runs sparse as it does by default; under any other `H3_SOL_ATTN`
#: every forward runs dense; and `H3_SOL_DENSE_STEPS` over the low-res forwards (4 or more after 3 of them) keeps
#: the full-resolution forward dense.
SOL_COUNT_LOWRES_ENV = "H3_SOL_COUNT_LOWRES"


@functools.lru_cache(maxsize=None)
def safetensors_header_digest(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.sha256(handle.read(int.from_bytes(handle.read(8), "little"))).hexdigest()


def lowres_noise_rows(
    video_rows: torch.Tensor,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size,
    lowres_height: int,
    lowres_width: int,
) -> torch.Tensor:
    """The request's video noise at the low resolution (even sizes): its lowest spatial frequencies, which is white
    unit-variance noise again."""
    latents = unpatchify_video_tokens(video_rows, num_latent_frames, latent_height, latent_width, channels, patch_size)
    spectrum = torch.fft.fftshift(torch.fft.fft2(latents, norm="ortho"), dim=(-2, -1))
    top, left = (latent_height - lowres_height) // 2, (latent_width - lowres_width) // 2
    spectrum = spectrum[..., top : top + lowres_height, left : left + lowres_width].clone()
    # The crop keeps one of the two rows and one of the two columns at the highest frequency, so the real part
    # below has half their power: double it first (once for the corner the row and the column share).
    spectrum[..., 0, :] *= 2**0.5
    spectrum[..., 1:, 0] *= 2**0.5
    lowres = torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=(-2, -1)), norm="ortho").real
    return patchify_video_latents(lowres, patch_size)


def frame_color(rows: torch.Tensor, num_latent_frames: int, channels: int) -> torch.Tensor:
    """The mean of each latent frame's channels, `(frames, channels)`, of frame-major rows."""
    return rows.reshape(num_latent_frames, -1, channels, rows.shape[-1] // channels).mean((1, 3))


def lowres_handoff_rows(
    lowres_rows: torch.Tensor,
    noise_rows: torch.Tensor,
    sigma: float,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    channels: int,
    patch_size,
    lowres_height: int,
    lowres_width: int,
    mode: str = "trilinear",
    upscaler: Callable[[torch.Tensor, tuple[int, int]], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Full-resolution rows at `sigma` from the clean low-resolution estimate: a `mode` upscale in space, re-noised
    with the request's own noise (the noise the low-res stage started from, at full resolution)."""
    latents = unpatchify_video_tokens(lowres_rows, num_latent_frames, lowres_height, lowres_width, channels, patch_size)
    # The only place the latent is upscaled.
    if mode == "learned":
        upscaled = upscaler(latents, (latent_height, latent_width))
    elif mode == "bicubic":
        frames = latents[0].transpose(0, 1)  # each frame on its own, so no frame bleeds into the next
        frames = torch.nn.functional.interpolate(frames, size=(latent_height, latent_width), mode="bicubic")
        upscaled = frames.transpose(0, 1)[None]
    else:
        upscaled = torch.nn.functional.interpolate(
            latents, size=(num_latent_frames, latent_height, latent_width), mode="trilinear"
        )
    return (1.0 - sigma) * patchify_video_latents(upscaled, patch_size) + sigma * noise_rows


@dataclass
class MiniMaxH3Output:
    """One generation. `audio` is `(1, 2, samples)`; `video` is `(1, 3, F, H, W)` float for `"rgb_float"`
    or a planar `(F, H * 3 // 2, W)` uint8 numpy array for `"yuv420"`."""

    video: torch.Tensor
    audio: torch.Tensor
    sampling_rate: int
    num_frames: int
    fps: int = MINIMAX_H3_FPS
    video_format: str = "rgb_float"

    @property
    def video_seconds(self) -> float:
        return self.num_frames / self.fps

    @property
    def audio_seconds(self) -> float:
        return self.audio.shape[-1] / self.sampling_rate


def _skip_decode_warm() -> bool:
    return os.environ.get("MINIMAX_H3_WARMUP_SKIP_DECODE_WARM", "0") == "1"


#: Set to the request keys a voice job on the split recipe is served with (`KEY=VALUE`, space-separated), it makes a
#: ref2va pipeline's warm-up end with one such clip (`warm_split_voice`): that job's first clip then compiles nothing.
WARMUP_SPLIT_VOICE_ENV = "MINIMAX_H3_WARMUP_SPLIT_VOICE"


def _is_host_rank() -> bool:
    return not ttnn.using_distributed_env() or int(ttnn.distributed_context_get_rank()) == 0


_TQDM_BAR_FORMAT = "\033[A\r\033[K{l_bar}{bar}{r_bar}\n"
# Decoder layers per warm-up encode: every layer has the same programs; the deepstack adds follow layers 0 to 2 and
# layer 3 is the first without one.
_PROMPT_WARM_LAYERS = 4


def _rope_tables(
    position_ids: torch.Tensor, *, rope_freq_dim: int, rope_theta: float, head_dim: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`prepare_rope_tables(*build_rope_tables(position_ids), head_dim)` bit for bit, with the trig run once per
    distinct coordinate of an axis instead of once per row.

    A clip whose prompt or voice length is new builds these tables between two forwards, and its tens of
    thousands of rows hold a few hundred distinct times and a few dozen heights and widths.
    """
    # Distinct by float32 bit pattern, the type build_rope_tables computes in.
    bits = position_ids.to(torch.float32).view(torch.int32)
    cos, sin = torch.ones(len(bits), head_dim), torch.zeros(len(bits), head_dim)
    for axis in range(3):
        values, value_of_row = torch.unique(bits[:, axis], return_inverse=True)
        only = torch.zeros(len(values), 3)
        only[:, axis] = values.view(torch.float32)
        tables = build_rope_tables(only, rope_freq_dim=rope_freq_dim, rope_theta=rope_theta)
        # The prepared table gives each axis its own block of columns, so a row's block depends on its
        # coordinate on this axis alone. The columns past the three blocks stay at cos 1 and sin 0.
        block = slice(2 * rope_freq_dim * axis, 2 * rope_freq_dim * (axis + 1))
        for table, distinct in zip((cos, sin), prepare_rope_tables(*tables, head_dim)):
            torch.index_select(distinct[:, block], 0, value_of_row, out=table[:, block])
    return cos, sin


def _tqdm_spacer() -> None:
    sys.stderr.write("\n")
    sys.stderr.flush()


_TRANSFORMER_FILE_ENV = "H3_TRANSFORMER_FILE"
_TRANSFORMER_LAYOUT_ENV = "H3_TRANSFORMER_LAYOUT"
#: The 10Eros-Max v1.0 Turbo builds (8 forwards; Mystic is `v1tm`, or `v1tm025` for its 0.25 fuse), by the file stems
#: their server loads them under: `policy.SOL_DEFAULT_ON` covers Mystic with the weights in
#: `policy.SOL_DEFAULT_ON_WEIGHTS`, and Turbo itself (`v1t`) runs dense unless `H3_SOL_ATTN=1` asks.
EROS_MAX_TURBO_STEMS = ("v1t", "v1tm", "v1tm025")


def _transformer_file_from_env() -> tuple[Path | None, str]:
    """`(file, layout)` from H3_TRANSFORMER_FILE / H3_TRANSFORMER_LAYOUT; `(None, "diffusers")` when unset.

    The layout is read from the file's header and must match H3_TRANSFORMER_LAYOUT when that is set:
    `comfy` (full ComfyUI layout) or `comfy_pruned` (`adaln_t_table` instead of the time embedder).
    """
    raw = os.environ.get(_TRANSFORMER_FILE_ENV, "").strip()
    requested = os.environ.get(_TRANSFORMER_LAYOUT_ENV, "").strip() or None
    if not raw:
        if requested not in (None, "diffusers"):
            raise ValueError(f"{_TRANSFORMER_LAYOUT_ENV}={requested} needs {_TRANSFORMER_FILE_ENV}")
        return None, "diffusers"
    path = Path(raw).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{_TRANSFORMER_FILE_ENV}={raw}: no such file")
    from safetensors import safe_open

    with safe_open(str(path), framework="pt") as f:
        keys = set(f.keys())
    if not comfy_h3.is_comfy_layout(keys):
        raise ValueError(f"{path} is not a ComfyUI-layout MiniMax H3 transformer (no video_patch_proj.weight)")
    layout = "comfy_pruned" if comfy_h3.is_pruned_layout(keys) else "comfy"
    if requested is not None and requested != layout:
        raise ValueError(f"{_TRANSFORMER_LAYOUT_ENV}={requested} but {path.name} is {layout}")
    return path, layout


# A call's host torch work is many small ops, each an OpenMP region that waits for its slowest thread.
# On torch's default of one thread per CPU a single busy CPU stalls every one of them; 8 threads
# (the VAE decode's count) leave the scheduler room to keep them off busy CPUs.
_CALL_TORCH_THREADS = 8


class MiniMaxH3Pipeline(PipelineAPIMixin):
    """`t2va` and `fl2va` on a Blackhole mesh. Build with `create_pipeline`."""

    # PDD output heads (none unless the transformer file carries them); class defaults so a pipeline built
    # without __init__ (the unit tests) schedules as before.
    _pdd: dict | None = None
    _pdd_active: tuple | None = None
    _latent_upscaler: LatentUpscaler | None = None  # built at load, only when `LOWRES_UPSCALER_ENV` names its file
    # The `VAE_TILE_OVERLAP_32` jobs (latent frames, height, width) whose 32 px decode this pipeline has built.
    _overlap_32_built: frozenset[tuple[int, int, int]] = frozenset()
    transformer_file: Path | None = None
    # Whether a reference soundtrack is encoded zero-padded to the fixed 604 hops (`encode_references`).
    _reference_audio_pad_to_max_duration = True
    #: True: the ref2va audio encoder is a permanent row of the residency table (the vision tower's way): no module
    #: evicts it, so a new reference soundtrack pays no reload; its weights stay on device. None, with no word from
    #: the host: True beside a kept VAE (co-resident tasks, `vae_residency_mode` "keep") unless the denoise is traced
    #: and the encoder T-sharded on the quad. False turns it off. Read when the residency table is filled.
    keep_audio_encoder: bool | None = None
    _audio_encoder_kept: bool = False  # what `_register_residency` made of it
    _preset_audio_t_shard: bool = False  # the mesh preset's `audio_t_shard`
    _audio_t_shard_key: str | None = None  # `MINIMAX_H3_AUDIO_T_SHARD` as the build found it
    #: Mesh shapes on which this model leaves the preset's `audio_t_shard` off (`audio_t_shard`).
    _audio_t_shard_off_meshes: frozenset[tuple[int, ...]] = frozenset()
    _audio_encoder_t_sharded: bool | None = None  # the split `_build_audio_encoder` gave `_audio_encoder`
    #: Rows of a second, shorter condition-video upload buffer; None: the cap's alone. A request whose condition
    #: rows fit sends and projects these rows instead of the cap's. The source-table rows from the stream's end to
    #: the cap are never read (`_assembly_indices`), so the result is the same. Start + last + six sheet pictures
    #: (1008 rows each on 1344x768) fit; a longer reference takes the cap's rows.
    condition_video_short_rows: int | None = 8192

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | os.PathLike,
        tp_axis: int | None = None,
        sp_axis: int | None = None,
        num_links: int | None = None,
        topology: ttnn.Topology | None = None,
        coresident: bool | None = None,
        task: str = "t2va",
        video_shift: float | None = None,
        audio_shift: float | None = None,
        audio_split_mode: str | None = None,
        audio_t_factor: int | None = None,
        trace_audio: bool | None = None,
        dit_fsdp: bool | None = None,
        trace_denoise: bool | None = None,
        bucket_denoise: bool | None = None,
        use_persistent_ccl_buffers: bool | None = None,
        vae_residency_mode: str | None = None,
        bucket_ladder: tuple[int, ...] | None = None,
        arena_caps: MiniMaxH3ArenaCaps | None = None,
        vae_output_type: str = "yuv420",
        adaln_slot_roles: tuple[str, ...] | None = None,
        warmup: bool = True,
        dynamic_length: bool | None = None,
        max_sequence_length: int | None = None,
        encoder_dynamic_length: bool | None = None,
        agmm_mode: AgmmMode | str | None = None,
        precompute_adaln_modulation: bool = True,
        ff1_output_dtype: ttnn.DataType | None = None,
        vsa_config: MiniMaxH3VSAConfig | None = None,
    ) -> None:
        """`dynamic_length` serves every packed length up to `max_sequence_length` with one program set per
        length class (eager only). It is the 4x8 presets' default on both architectures; `_resolve_denoise_path` has
        the precedence (kwarg > MINIMAX_H3_DYNAMIC_LENGTH > preset) and how the bucketed kwargs keep that path.
        `agmm_mode` (`accurate` / `balanced`; kwarg > MINIMAX_H3_AGMM_MODE > the checkpoint's default, see
        `resolve_agmm_mode`) picks the all-gather matmul pins. `precompute_adaln_modulation` projects every step's
        adaLN tables once at the start of a denoise instead of once a step; `trace_denoise` configs always project
        once a step. `ff1_output_dtype` (e.g. `ttnn.bfloat8_b`, lossy) is the DiT feed-forward's ff1 -> ff2
        intermediate dtype (None: bfloat16).

        `encoder_dynamic_length` does the same for the prompt encoder; None turns it on with `dynamic_length` where
        the mesh preset enables it (the Blackhole 4x8 and 4x32), for t2va/fl2va only.

        `coresident` and `vae_residency_mode` override the mesh preset's `residency` (`MiniMaxH3Residency`) for this
        pipeline's task. A task that is not coresident ignores `vae_residency_mode`: loading the transformer already
        evicts the video VAE."""
        self.mesh_device = mesh_device
        # VSA (video sparse attention): None leaves the dense path untouched; a config runs the
        # whole packed sequence in VSA tile order. t2va / fl2va layouts only.
        self.vsa_config = vsa_config
        self.weights_dir = Path(weights_dir)
        self.video_shift = VIDEO_SHIFT if video_shift is None else float(video_shift)
        self.audio_shift = AUDIO_SHIFT if audio_shift is None else float(audio_shift)
        supplied = (tp_axis, sp_axis, num_links, topology)
        preset = resolve_mesh_preset(tuple(mesh_device.shape), required=any(v is None for v in supplied))
        tp_axis = preset["tp_axis"] if tp_axis is None else tp_axis
        sp_axis = preset["sp_axis"] if sp_axis is None else sp_axis
        num_links = preset["num_links"] if num_links is None else num_links
        if topology is None:
            # A ring collective on a 1D line fabric aborts, so the open fabric wins over the preset.
            fabric_is_line = ttnn.get_fabric_config(mesh_device) == ttnn.FabricConfig.FABRIC_1D
            topology = ttnn.Topology.Linear if fabric_is_line else preset["topology"]
        residency_preset = preset.get("residency", MiniMaxH3Residency())
        coresident = task in residency_preset.coresident_tasks if coresident is None else coresident
        self._preset_audio_t_shard = preset.get("audio_t_shard", False)
        self._audio_t_shard_key = os.environ.get("MINIMAX_H3_AUDIO_T_SHARD")
        self.coresident = coresident
        path = _resolve_denoise_path(
            preset,
            trace_denoise=trace_denoise,
            bucket_denoise=bucket_denoise,
            bucket_ladder=bucket_ladder,
            dynamic_length=dynamic_length,
            coresident=coresident,
        )
        self.trace_denoise = path.trace_denoise
        self.bucket_denoise = path.bucket_denoise
        self.dynamic_length = path.dynamic_length
        if self.dynamic_length and self.trace_denoise and self.vsa_config is not None:
            raise ValueError(
                "VSA with trace_denoise needs the bucketed path; dynamic_length re-captures per length "
                "and would replay a stale routing plan (see tracked follow-up)"
            )
        # None leaves the mode to MINIMAX_H3_AGMM_MODE, then to the checkpoint's default (resolved per block).
        self.agmm_mode = None if agmm_mode is None else AgmmMode(agmm_mode)
        self.precompute_adaln_modulation = precompute_adaln_modulation
        self.ff1_output_dtype = ff1_output_dtype
        self.dit_fsdp, fsdp_source = _resolve_dit_fsdp(
            preset, dit_fsdp=dit_fsdp, task=task, dynamic_length=self.dynamic_length
        )
        source = f" (from {_DYNAMIC_LENGTH_ENV})" if path.dynamic_from_env else ""
        fsdp = "on" if self.dit_fsdp else "off"
        self._host_log(f"denoise path: {path.name}{source}; dit_fsdp: {fsdp} ({fsdp_source})")
        vae_mode = residency_preset.vae_residency_mode if vae_residency_mode is None else vae_residency_mode
        _check_vae_residency_mode(vae_mode)
        self.vae_residency_mode = vae_mode if coresident else "keep"
        self.use_persistent_ccl_buffers = (
            preset.get("use_persistent_ccl_buffers", True)
            if use_persistent_ccl_buffers is None
            else use_persistent_ccl_buffers
        )
        # Dynamic length: keep the capacity-sized K/V gather pair across requests (False: allocate it per request).
        self.resident_kv_gather_pair = preset.get("resident_kv_gather_pair", True)
        assert self.use_persistent_ccl_buffers or not self.trace_denoise, (
            "use_persistent_ccl_buffers=False relies on a host sync before each all-gather-matmul, which a traced "
            "denoise does not replay"
        )
        self._log_generation = True
        self._buckets: dict[int, _BucketState] = {}
        self._request_state = _BucketState()
        # Sol-Attn request the transformer's ring attention is set up for (None: dense); see `_set_sol_attention`.
        self._sol_key: tuple | None = None
        self._sol_schedule: SolSchedule | None = None
        self._force_bucket: int | None = None
        self._force_pad_to: int | None = None
        self._force_prompt_pad: int | None = None
        self._force_vision_pad: int | None = None
        self._warm_encoder_layers: int | None = None
        self._prompt_reuse: dict[tuple[str, ...], tuple[torch.Tensor, torch.Tensor] | None] = {}
        # Per picture set: its patch grids and the tower's outputs, SP-sharded host tensors; None once seen.
        self._vision_reuse: dict[tuple, tuple[torch.Tensor, list[ttnn.Tensor]] | None] = {}
        self._reference_rows: dict = {}  # `encode_references`' kept rows, of this pipeline's encoders
        self._keyframe_reuse: dict[tuple[str, ...], torch.Tensor] = {}
        self._tt_video = StateTensor()
        self._tt_audio = StateTensor()
        self._tt_cond_video = StateTensor()
        self._tt_cond_video_short = StateTensor()
        self._tt_cond_audio = StateTensor()
        self._tt_video_out_idx = StateTensor()
        self._tt_audio_out_idx = StateTensor()
        self._tt_timestep = StateTensor()
        self._tt_endpoint_timestep = StateTensor()
        self._tt_modulation_row_indices = StateTensor()
        self._tt_logical_n = StateTensor()
        # The shape the three index tensors above were last written for; the rungs share them.
        self._index_shape_key: tuple | None = None
        # Resident AdaLN schedule tables (`adaln_schedule_minimax_h3`): the row plan of the transformer that holds
        # them, and the per-forward step selector, one state per slot count.
        self._adaln_precompute = adaln_precompute_enabled()
        self._adaln_plan: AdalnRowPlan | None = None
        self._adaln_plan_owner: MiniMaxH3Transformer3DModel | None = None
        self._tt_adaln_selector: dict[int, StateTensor] = {}
        # True during `warmup`, whose output is discarded.
        self._warming = False
        # One repository holds both partitions -- `transformer/` for t2va/fl2va and
        # `transformer_ref/` for ref2va -- with byte-identical `config.json`, so only the
        # weights differ. Fixed at construction because each is 62 GB and switching would
        # mean a full reload.
        if task not in ("t2va", "ref2va"):
            raise ValueError(f"task must be 't2va' (also serves fl2va) or 'ref2va', got {task!r}")
        self.task = task
        self.transformer_subfolder = self._task_subfolder(task)
        # A ComfyUI-layout transformer file (Comfy-Org builds, fine-tunes such as 10Eros-Max) in place
        # of the partition's weights; the partition's config.json still describes the architecture.
        self.transformer_file, self.transformer_layout = _transformer_file_from_env()
        self._adaln_t_table = None
        if self.transformer_layout == "comfy_pruned":
            from safetensors import safe_open

            with safe_open(str(self.transformer_file), framework="pt") as f:
                self._adaln_t_table = f.get_tensor(comfy_h3.CURVE_TABLE_KEY).float()
        # PDD students (FastH3-Omni grafts such as 10Eros-Max beta7 fix1) carry 32 output heads; see
        # convert_comfy_minimax_h3's PDD section. None for every single-head file.
        self._pdd = self._read_pdd_heads() if self.transformer_file is not None else None
        self._pdd_active = None
        self.tp_axis, self.sp_axis = tp_axis, sp_axis
        shape = tuple(mesh_device.shape)
        if tp_axis == sp_axis:
            msg = f"tp_axis and sp_axis must differ, both are {tp_axis}"
            raise ValueError(msg)
        self.tp_factor, self.sp_factor = shape[tp_axis], shape[sp_axis]
        # The only residency control; see `_make_resident` for the measurements behind the default.
        self.coresident = coresident
        if audio_split_mode is None:
            audio_split_mode = "kernel"
        if audio_split_mode not in ("off", "weight", "full", "kernel"):
            raise ValueError(f"audio_split_mode must be 'off', 'weight', 'full' or 'kernel', got {audio_split_mode!r}")
        self.audio_split_mode = audio_split_mode
        if self.dynamic_length:
            # The dynamic-length path is eager end to end: no stage of it is traced, so the preset's audio
            # trace is not captured, and asking for one explicitly is an error.
            if trace_audio:
                raise ValueError("dynamic_length is eager-only: trace_audio cannot be combined with it")
            self.trace_audio = False
            if preset.get("trace_audio", False):
                self._host_log("audio decode: eager (the dynamic-length path takes no traces)")
        else:
            self.trace_audio = preset.get("trace_audio", False) if trace_audio is None else bool(trace_audio)
        # The audio traces are captured by `warmup`, which only a bucketed pipeline runs.
        assert not self.trace_audio or self.bucket_denoise, "trace_audio requires bucket_denoise"
        audio_t_factor, self._audio_t_factor_from_env = _requested_audio_t_factor(
            audio_t_factor, default=preset.get("audio_t_factor", _DEFAULT_AUDIO_T_FACTOR)
        )
        self.audio_t_factor, self._audio_t_axis = _resolve_audio_t_shard(
            audio_t_factor, shape, self.tp_axis, self.sp_axis
        )

        if bucket_ladder is None:
            if "bucket_ladder" not in preset:
                raise ValueError(f"mesh shape {shape} has no preset bucket ladder; pass bucket_ladder explicitly")
            bucket_ladder = preset["bucket_ladder"][task]
        self.bucket_ladder = self._ladder_with_floor_rungs(tuple(bucket_ladder))
        validate_bucket_ladder(self.bucket_ladder, self.sp_factor * ttnn.TILE_SIZE)
        self.arena_caps = arena_caps or preset.get(f"{task}_arena_caps") or MiniMaxH3ArenaCaps.for_task(task)
        self.arena_caps.validate()
        self.presentation_ladder = ref2va_presentation_ladder(self.arena_caps.prompt, self.sp_factor * ttnn.TILE_SIZE)
        self.vision_patch_ladder = None
        if task == "ref2va":
            self.vision_patch_ladder = MINIMAX_H3_VISION_PATCH_LADDER
            validate_bucket_ladder(self.vision_patch_ladder, self.sp_factor * ttnn.TILE_SIZE)
            max_patches = min(4 * self.arena_caps.prompt, MINIMAX_H3_MAX_REFERENCE_PATCHES)
            if self.vision_patch_ladder[-1] < max_patches:
                raise ValueError(
                    f"the top vision patch rung {self.vision_patch_ladder[-1]} is below the {max_patches} "
                    f"patches a ref2va request can reach"
                )
        self.max_sequence_length = _resolve_max_sequence_length(
            self.bucket_ladder,
            max_sequence_length,
            bucket_denoise=self.bucket_denoise,
            dynamic_length=self.dynamic_length,
            sp_alignment=self.sp_factor * ttnn.TILE_SIZE,
        )
        if self.bucket_denoise or self.dynamic_length:
            caps = self.arena_caps
            admissible = caps.prompt + caps.condition_video_rows + caps.audio_rows + caps.video_rows
            if task == "ref2va":
                admissible += caps.condition_audio_rows
            if admissible > self.max_sequence_length:
                raise ValueError(
                    f"the arena caps admit a packed length up to {admissible}, beyond the longest served "
                    f"packed length {self.max_sequence_length}; raise it (or the ladder) or lower the caps"
                )
        if adaln_slot_roles is None:
            adaln_slot_roles = MINIMAX_H3_ADALN_ROLES if task == "ref2va" else ("video", "audio", "condition_video")
        unknown = tuple(role for role in adaln_slot_roles if role not in MINIMAX_H3_ADALN_ROLES)
        if unknown:
            raise ValueError(f"unknown AdaLN slot roles {unknown}; valid roles are {MINIMAX_H3_ADALN_ROLES}")
        self.adaln_slot_roles = tuple(adaln_slot_roles)

        self.ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        self.audio_ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=ttnn.Topology.Linear)
        self.dit_parallel_config = DiTParallelConfig(
            tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=self.tp_factor),
            sequence_parallel=ParallelFactor(mesh_axis=sp_axis, factor=self.sp_factor),
            cfg_parallel=None,
        )

        self.encoder_parallel_config = EncoderParallelConfig(
            tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=self.tp_factor),
            sequence_parallel=(
                ParallelFactor(mesh_axis=sp_axis, factor=self.sp_factor) if self.sp_factor > 1 else None
            ),
        )

        self.vae_parallel_config = VAEParallelConfig(tensor_parallel=ParallelFactor(mesh_axis=tp_axis, factor=1))

        # Read from the partition that will actually be loaded, rather than assuming the
        # two configs stay byte-identical.
        self.transformer_config = self._read_config(self.transformer_subfolder)
        self.vae_config = MiniMaxH3VaeConfig.from_pretrained(self.weights_dir / "vae")
        self.audio_config = self._read_config("audio_vae")
        # The rotary tables are the caller's job, so these two are config for this class rather than
        # constructor arguments to the model.
        self.rope_freq_dim = self.transformer_config["rope_freq_dim"]
        self.rope_theta = self.transformer_config["rope_theta"]

        self._tokenizer = None
        self._host_text_encoder = None
        self._host_vae = None
        self._host_vae_encoder_loaded = False
        self._host_vae_decoder_loaded = False
        self._image_processor = None
        if vae_output_type not in ("float", "uint8", "yuv420"):
            raise ValueError(f"vae_output_type must be 'float', 'uint8' or 'yuv420', got {vae_output_type!r}")
        self.vae_output_type = vae_output_type
        self.vae_waves_per_device = 2
        self._video_processor = None
        self._vision_tower = None
        self._vision_config = None
        self._audio_decoder = None
        self._audio_encoder = None
        self.last_seq_len: SeqLen | None = None
        self.last_program_cache_misses: dict[str, int] = {}

        # Per-SP-shard gather instead of whole-then-partition: identical values, no full `[pad_to, hidden/TP]` sequence
        # on every device and no length-keyed `mesh_partition` program. On Wormhole and on the dynamic-length path.
        self._shard_assembly_indices = (is_wormhole_b0() or self.dynamic_length) and self.sp_factor > 1

        where = dict(dynamic_length=self.dynamic_length, task=task)
        self.encoder_dynamic_length = _resolve_encoder_dynamic_length(encoder_dynamic_length, preset, **where)
        # The default also selects the prompt-encoder warm-up without the layout x length product, which is proven
        # to miss nothing there with the encoder flag on or off.
        self._reduced_prompt_warm = _resolve_encoder_dynamic_length(None, preset, **where)

        self._host_log("building the Qwen3-VL text encoder")
        # The `dynamic_length` encoder needs the line reduce-scatter (`Qwen3VlContext`): this manager serves it alone.
        self.encoder_ccl_manager = CCLManager(
            mesh_device=mesh_device,
            num_links=num_links,
            topology=topology,
            reduce_scatter_topology=ttnn.Topology.Linear if self.encoder_dynamic_length else None,
        )
        self._text_encoder, self._text_config = build_minimax_h3_text_encoder(
            self.weights_dir / "text_encoder",
            mesh_device=self.mesh_device,
            parallel_config=self.encoder_parallel_config,
            ccl_manager=self.encoder_ccl_manager,
            is_fsdp=True,
            load_weights=False,
            kv_gather_capacity=padded_sequence_length(self.arena_caps.prompt, self.sp_factor),
            use_persistent_ccl_buffers=self.use_persistent_ccl_buffers,
            dynamic_length=self.encoder_dynamic_length,
        )
        self._transformer = self._build_transformer()
        yuv = self.vae_output_type == "yuv420"
        unit_pixels = self.vae_output_type in ("uint8", "yuv420")
        self._host_log("building the video VAE")
        # Shared by the video VAE and the vision tower.
        self.vae_ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        self._vae = MiniMaxH3Vae(
            self.vae_config,
            task=self.task,
            mesh_device=self.mesh_device,
            weight_loader=self._load_vae_module,
            ccl_manager=self.vae_ccl_manager,
            # The encoder's dtype (the decoder takes none). H3_VAE_ENCODER_BF16=1: bfloat16, which gave a real start
            # picture's latent less gain than float32 (default; HiFi4 convs on Blackhole only): darker highlights.
            dtype=ttnn.bfloat16 if os.environ.get("H3_VAE_ENCODER_BF16") == "1" else ttnn.float32,
            device_stitch=yuv,
            pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD) if unit_pixels else None,
            pixel_norm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
            readback_uint8=self.vae_output_type == "uint8",
            waves_per_device=self.vae_waves_per_device,
            # H3_VAE_ASSEMBLE_BESIDE_DECODE=0: assemble the clip after the decode, not beside it (default: beside).
            assemble_beside_decode=os.environ.get("H3_VAE_ASSEMBLE_BESIDE_DECODE") != "0",
            # H3_VAE_TILE_OVERLAP: the decode's tile overlap in px (default: the VAE's 64, and per job what
            # `vae_tile_overlap` lists); set, the strip stitch also packs every spare mesh column.
            decode_tile_overlap=int(os.environ[VAE_TILE_OVERLAP_ENV]) if VAE_TILE_OVERLAP_ENV in os.environ else None,
            # H3_VAE_DECODER_MM_FIDELITY: math fidelity of the decoder blocks' matmuls and attention, set per job.
            decoder_matmul_fidelity=self._decoder_fidelity(),
        )
        self._vae.load_state(self._read_safetensors("vae"))
        if upscaler_file := os.environ.get(LOWRES_UPSCALER_ENV):
            # Built here, never at a request: a trace's replay may overwrite a buffer allocated after its capture.
            self._latent_upscaler = LatentUpscaler(upscaler_file, mesh_device=self.mesh_device)
        self._build_vision_tower()
        self._build_audio_decoder()
        if self.task == "ref2va":
            self._build_audio_encoder()
        self._register_residency()

        if self.coresident:
            transformer = self._prepare_transformer()
            # At the build, ahead of every trace capture: a worker that captures its audio decode traces before its
            # first forward gets its tables too (none can be allocated under a live trace).
            if self._adaln_precompute:
                self._allocate_adaln_tables(transformer)
        self._prepare_text_encoder()
        self._prepare_audio_decoder()
        if self.coresident:
            # Upload the converted decoder weights at model load, so the first gen never does.
            self._vae.load_decoder()
        dram_probe.register(self)

        if warmup:
            self._warmup_on_init()

    # ------------------------------------------------------------------ construction

    @classmethod
    def _base_partitions(cls, task: str) -> tuple[str, ...]:
        transformer = "transformer_ref" if task == "ref2va" else "transformer"
        return (transformer, "text_encoder", "vae", "audio_vae")

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | os.PathLike | None = None,
        tp_axis: int | None = None,
        sp_axis: int | None = None,
        num_links: int | None = None,
        topology: ttnn.Topology | None = None,
        task: str = "t2va",
        video_shift: float | None = None,
        audio_shift: float | None = None,
        audio_split_mode: str | None = None,
        audio_t_factor: int | None = None,
        trace_audio: bool | None = None,
        dit_fsdp: bool | None = None,
        trace_denoise: bool | None = None,
        bucket_denoise: bool | None = None,
        use_persistent_ccl_buffers: bool | None = None,
        vae_residency_mode: str | None = None,
        bucket_ladder: tuple[int, ...] | None = None,
        arena_caps: MiniMaxH3ArenaCaps | None = None,
        vae_output_type: str = "yuv420",
        adaln_slot_roles: tuple[str, ...] | None = None,
        warmup: bool = True,
        coresident: bool | None = None,
        dynamic_length: bool | None = None,
        max_sequence_length: int | None = None,
        encoder_dynamic_length: bool | None = None,
        agmm_mode: AgmmMode | str | None = None,
        precompute_adaln_modulation: bool = True,
        ff1_output_dtype: ttnn.DataType | None = None,
        **subclass_kwargs,
    ) -> "MiniMaxH3Pipeline":
        """`task="t2va"` serves both t2va and fl2va; `task="ref2va"` loads `transformer_ref/`.

        The parallel configuration defaults to this mesh shape's entry in `_PRESETS_BH` / `_PRESETS_WH`; pass any of
        `tp_axis`/`sp_axis`/`num_links`/`topology` to override it.

        `trace_denoise`, `bucket_denoise`, `use_persistent_ccl_buffers`, `vae_residency_mode` and `bucket_ladder`
        default to the mesh preset;
        `arena_caps` and `adaln_slot_roles` default to the task's envelope. `dynamic_length` (the 4x8
        presets' default; kwarg > MINIMAX_H3_DYNAMIC_LENGTH=0|1 > preset) replaces the bucket ladder by the live
        padded length up to `max_sequence_length`; passing any bucketed kwarg instead keeps that path. `dit_fsdp`
        (MINIMAX_H3_DIT_FSDP=0|1 > kwarg > preset) is on by default for dynamic-length ref2va, see `_resolve_dit_fsdp`.
        `agmm_mode` (`accurate` / `balanced`; kwarg > MINIMAX_H3_AGMM_MODE > the checkpoint's default, see
        `resolve_agmm_mode`) picks the all-gather matmul pins. `precompute_adaln_modulation` (default on) projects
        the adaLN tables once a denoise instead of once a step; `trace_denoise` configs always project once a step.
        `ff1_output_dtype`: see `__init__`.
        """
        weights_dir = resolve_weights_dir(*cls._base_partitions(task), weights_dir=weights_dir)
        return cls(
            mesh_device=mesh_device,
            weights_dir=weights_dir,
            tp_axis=tp_axis,
            sp_axis=sp_axis,
            num_links=num_links,
            topology=topology,
            task=task,
            video_shift=video_shift,
            audio_shift=audio_shift,
            audio_split_mode=audio_split_mode,
            trace_audio=trace_audio,
            audio_t_factor=audio_t_factor,
            dit_fsdp=dit_fsdp,
            trace_denoise=trace_denoise,
            bucket_denoise=bucket_denoise,
            use_persistent_ccl_buffers=use_persistent_ccl_buffers,
            vae_residency_mode=vae_residency_mode,
            bucket_ladder=bucket_ladder,
            arena_caps=arena_caps,
            vae_output_type=vae_output_type,
            adaln_slot_roles=adaln_slot_roles,
            warmup=warmup,
            coresident=coresident,
            dynamic_length=dynamic_length,
            max_sequence_length=max_sequence_length,
            encoder_dynamic_length=encoder_dynamic_length,
            agmm_mode=agmm_mode,
            precompute_adaln_modulation=precompute_adaln_modulation,
            ff1_output_dtype=ff1_output_dtype,
            **subclass_kwargs,
        )

    def _read_config(self, subfolder: str) -> dict:
        path = self.weights_dir / subfolder / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"no {subfolder}/config.json under {self.weights_dir}")
        return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}

    def _partition_dir(self, subfolder: str) -> Path:
        """Where a partition's files are; HyperFlow Flash keeps its transformer in a folder of its own."""
        return self.weights_dir / subfolder

    def _safetensors_files(self, subfolder: str) -> list[Path]:
        """The safetensors files of a partition: the index's shards, else the single file."""
        directory = self._partition_dir(subfolder)
        index = directory / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            return [directory / shard for shard in sorted(set(json.loads(index.read_text())["weight_map"].values()))]
        single = directory / "diffusion_pytorch_model.safetensors"
        if not single.is_file():
            raise FileNotFoundError(f"no safetensors (sharded or single) under {directory}")
        return [single]

    def _read_safetensors(self, subfolder: str) -> dict[str, torch.Tensor]:
        """A partition's weights, sharded or single-file. `transformer` and `vae` are sharded here."""
        from safetensors.torch import load_file

        state: dict[str, torch.Tensor] = {}
        for path in self._safetensors_files(subfolder):
            state.update(load_file(str(path)))
        return state

    def _read_checkpoint_tensors(self, keys: list[str]) -> dict[str, torch.Tensor]:
        """A few named tensors from the transformer partition, without reading the other 62 GB."""
        from safetensors import safe_open

        directory = self._partition_dir(self.transformer_subfolder)
        index = directory / "diffusion_pytorch_model.safetensors.index.json"
        if index.is_file():
            weight_map = json.loads(index.read_text())["weight_map"]
            shards = {key: directory / weight_map[key] for key in keys}
        else:
            shards = {key: directory / "diffusion_pytorch_model.safetensors" for key in keys}
        tensors = {}
        for key, shard in shards.items():
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                tensors[key] = handle.get_tensor(key)
        return tensors

    def _task_subfolder(self, task: str) -> str:
        """The partition whose transformer serves `task`."""
        return "transformer_ref" if task == "ref2va" else "transformer"

    def _transformer_cache_name(self) -> str:
        if self.transformer_file is None:
            return self.transformer_subfolder
        stat = self.transformer_file.stat()
        return f"{self.transformer_layout}_{self.transformer_file.stem}_{stat.st_size}"

    def _read_pdd_heads(self) -> dict | None:
        from safetensors import safe_open

        with safe_open(str(self.transformer_file), framework="pt") as f:
            contract = comfy_h3.pdd_contract(f.metadata())
            if contract is None:
                return None
            grid = int(contract["pdd_steps"])
            heads = {
                modality: comfy_h3.pdd_full_heads(
                    f.get_tensor(src + "weight"), f.get_tensor(src + "bias"), grid, contract["heads_offset_from_head0"]
                )
                for modality, (src, _dst) in comfy_h3.PDD_HEADS.items()
            }
        shifts = {
            "video": float(contract.get("video_scheduler_shift", self.video_shift)),
            "audio": float(contract.get("audio_scheduler_shift", self.audio_shift)),
        }
        self._host_log(
            f"PDD heads: {grid}-interval grid, trained steps {contract['pdd_step_indices']}, shifts {shifts}, "
            f"offset-stored={contract['heads_offset_from_head0']}"
        )
        return {"contract": contract, "heads": heads, "shifts": shifts, "device": {}}

    def _pdd_device_heads(
        self, transformer, indices: dict[str, list[int]], weights: dict[str, torch.Tensor]
    ) -> list[dict]:
        """Per-step fused `(weight, bias)` device tensors for both output heads, built once per partition."""
        key = (id(transformer), *(tuple(indices[modality]) for modality in comfy_h3.PDD_HEADS))
        steps = self._pdd["device"].get(key)
        if steps is not None and all(t.is_allocated() for s in steps for pair in s.values() for t in pair):
            return steps
        steps = []
        for i in range(len(indices["video"]) - 1):
            entry = {}
            for modality, (_src, dst) in comfy_h3.PDD_HEADS.items():
                linear = getattr(transformer, dst)
                start, end = indices[modality][i : i + 2]
                w, b = comfy_h3.pdd_fuse(*self._pdd["heads"][modality], weights[modality], start, end)
                linear.weight.load_torch_tensor(w.transpose(0, 1).contiguous())
                linear.bias.load_torch_tensor(b.reshape(1, -1))
                entry[dst] = (linear.weight.data, linear.bias.data)
            steps.append(entry)
        self._pdd["device"][key] = steps
        return steps

    def _read_transformer_state(self) -> dict[str, torch.Tensor]:
        if self.transformer_file is None:
            return self._read_safetensors(self.transformer_subfolder)
        from safetensors.torch import load_file

        logger.info(f"reading {self.transformer_layout} transformer weights from {self.transformer_file}")
        state = comfy_h3.convert_comfy_state_dict(load_file(str(self.transformer_file)))
        if self._pdd is not None:
            # Load head 0 so the shapes match; every denoise step swaps in its fused block head.
            for modality, (_src, dst) in comfy_h3.PDD_HEADS.items():
                w, b = self._pdd["heads"][modality]
                state[f"{dst}.weight"] = w[0].clone()
                state[f"{dst}.bias"] = b[0].clone()
        if self.transformer_layout == "comfy_pruned":
            state.pop(comfy_h3.CURVE_TABLE_KEY)
            for key in list(state):
                if key.endswith("adaln_proj.linear.weight") or key == "norm_out.linear.weight":
                    state[key] = comfy_h3.pad_curve(state[key].float())
                elif key.endswith("adaln_proj.linear.bias") or key == "norm_out.linear.bias":
                    state[key] = state[key].float()
        return state

    # ------------------------------------------------------------------ residency

    def _host_log(self, message: str) -> None:
        """Construction / prepare logs: host rank only, including during warmup."""
        if _is_host_rank():
            logger.info(message)

    def _log(self, message: str) -> None:
        """Generation logs: host rank, measured call only. Warmup is silent but for its as-served requests."""
        if self._log_generation:
            self._host_log(message)

    def _resolve_explicit_canvas(self, height: int, width: int) -> tuple[int, int]:
        """Snap an explicit canvas to its aspect ratio's resolved canvas, the set warmup decodes."""
        resolved = resolve_canvas_size(width, height)
        if resolved != (height, width):
            self._log(f"canvas {height}x{width} resolved to {resolved[0]}x{resolved[1]}")
        return resolved

    @contextmanager
    def quiet(self):
        """Silence generation logs (per-step, packed length, VAE profile) for this call."""
        previous = self._log_generation
        self._log_generation = False
        try:
            yield
        finally:
            self._log_generation = previous

    @contextmanager
    def _track_cache_misses(self, on_event: PipelineEventCallback, name: str):
        """`event_section`, also adding the program-cache entries `name` builds to
        `last_program_cache_misses`. After warmup every entry should be zero."""
        before = self.mesh_device.num_program_cache_entries()
        with event_section(on_event, name):
            yield
        misses = self.last_program_cache_misses
        misses[name] = misses.get(name, 0) + self.mesh_device.num_program_cache_entries() - before

    # ------------------------------------------------------------------ text

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.weights_dir), subfolder="tokenizer")
        return self._tokenizer

    @property
    def image_processor(self):
        """The checkpoint's own image processor. It decides the patch grid, so nothing else may."""
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            self._image_processor = AutoImageProcessor.from_pretrained(str(self.weights_dir), subfolder="text_encoder")
        return self._image_processor

    def _build_presentation(self, prompt: str, keyframes: Sequence[Image.Image], image_grids=None):
        """MiniMax-H3's token presentation, exactly as `encoders.py::encode_prompt` assembles it.

        Returns `(input_ids [1, L], token_tags [L], mm_token_type_ids [1, L], pixel_values, grid_thw)`.
        With `image_grids`, the keyframes' known patch grids, they are not processed and `pixel_values` is None.

        Per keyframe: a `"<Picture i>: "` label, then `<|vision_start|>`, then one `<|image_pad|>` per
        *merged* vision patch, then `<|vision_end|>`. Then the prompt, verbatim. No chat template and
        `add_special_tokens=False` throughout, so no BOS/EOS.

        Two different taggings come out of this and conflating them is a silent error:

        - `token_tags` is **H3's** per-row modality for the DiT's AdaLN, and the *whole vision block*
          including `<|vision_start|>`/`<|vision_end|>` is video-tagged.
        - `mm_token_type_ids` is **Qwen3-VL's**, feeding its own 3-D rotary grid, and marks only the
          `<|image_pad|>` run as image; the start/end sentinels count as text there.
        """
        tokenizer = self.tokenizer
        image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        vision_start = tokenizer.convert_tokens_to_ids("<|vision_start|>")
        vision_end = tokenizer.convert_tokens_to_ids("<|vision_end|>")

        token_ids: list[int] = []
        token_tags: list[int] = []
        pixel_values = grid_thw = None
        if keyframes:
            processor = self.image_processor
            grid_thw = image_grids
            if grid_thw is None:
                vision = processor(images=list(keyframes), return_tensors="pt")
                pixel_values, grid_thw = vision["pixel_values"], vision["image_grid_thw"]
            merge = processor.merge_size**2
            for index in range(len(keyframes)):
                num_image_tokens = int(grid_thw[index].prod()) // merge
                label = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
                block = [vision_start] + [image_pad] * num_image_tokens + [vision_end]
                token_ids += label + block
                token_tags += [MINIMAX_H3_TEXT_TAG] * len(label) + [MINIMAX_H3_VIDEO_TAG] * len(block)

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if not prompt_ids:
            raise ValueError("prompt tokenized to zero tokens")
        if len(prompt_ids) > MINIMAX_H3_MAX_TEXT_TOKENS:
            raise ValueError(f"prompt is {len(prompt_ids)} tokens, over the {MINIMAX_H3_MAX_TEXT_TOKENS}-token budget")
        token_ids += prompt_ids
        token_tags += [MINIMAX_H3_TEXT_TAG] * len(prompt_ids)

        input_ids = torch.tensor([token_ids], dtype=torch.long)
        return (
            input_ids,
            torch.tensor(token_tags, dtype=torch.long),
            (input_ids == image_pad).long(),
            pixel_values,
            grid_thw,
        )

    @property
    def video_processor(self):
        """The checkpoint's own video processor, which decides a reference video's patch grid."""
        if self._video_processor is None:
            from transformers import AutoVideoProcessor

            self._video_processor = AutoVideoProcessor.from_pretrained(str(self.weights_dir), subfolder="text_encoder")
        return self._video_processor

    def _build_ref2va_presentation(self, prompt: str, references: Sequence, image_grids=None):
        """H3's token presentation of a `ref2va` request, and the vision patches behind it.

        Returns `(input_ids [1, L], token_tags [L], mm_token_type_ids [1, L], pixel_values, grid_thw)`,
        with the vision inputs concatenated in **presentation order** -- which is the whole reason this
        is not two separate tower calls. `merge_vision` consumes the tower's merged rows *in run
        order*, so image and video patches batched separately (images first, then videos) would land in
        the wrong rows for any request whose video reference precedes an image. Concatenating both here,
        in reference order, makes the tower's output already correct and removes the reordering step
        that could disagree with the layout.

        With `image_grids`, the known patch grids of a request whose only vision is pictures, those are
        not processed and `pixel_values` is None.

        Two taggings come out of this and conflating them is silent:

        - `token_tags` is **H3's** per-row modality for the DiT's AdaLN, and the *whole vision block*
          including its `<|vision_start|>` / `<|vision_end|>` sentinels is video-tagged.
        - `mm_token_type_ids` is **Qwen3-VL's**, feeding its own 3-D rotary grid, and marks only the pad
          runs -- `1` for `<|image_pad|>` and `2` for `<|video_pad|>`, with the sentinels counting as
          text.

        A video reference's `block_timestamps` are filled in here, because they come from the same 2 fps
        sampling that produces the frames the processor sees.
        """
        import numpy as _np

        tokenizer = self.tokenizer
        image_pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        video_pad = tokenizer.convert_tokens_to_ids("<|video_pad|>")

        def split(patches, grids):
            """Per-grid-entry patch rows, in the order the processor produced them."""
            counts = [int(grid.prod()) for grid in grids]
            assert sum(counts) == patches.shape[0], f"{sum(counts)} patches expected, processor gave {patches.shape[0]}"
            out, cursor = [], 0
            for count in counts:
                out.append(patches[cursor : cursor + count])
                cursor += count
            return out

        merge = self.image_processor.merge_size**2

        images = [reference.image for reference in references if reference.kind == "image"]
        image_patches, image_token_counts = [], []
        if images:
            if image_grids is None:
                vision = self.image_processor(images=images, return_tensors="pt")
                image_grids = list(vision["image_grid_thw"])
                image_patches = split(vision["pixel_values"], image_grids)
            image_token_counts = [int(grid.prod()) // merge for grid in image_grids]

        videos = [reference for reference in references if reference.kind == "video"]
        video_patches, video_grids, video_block_token_counts = [], [], []
        if videos:
            sampled = [sample_reference_video_frames(reference.frames) for reference in videos]
            for reference, (_, block_timestamps) in zip(videos, sampled):
                reference.block_timestamps = block_timestamps
            vision = self.video_processor(
                videos=[_np.stack(frames) for frames, _ in sampled], do_sample_frames=False, return_tensors="pt"
            )
            video_grids = list(vision["video_grid_thw"])
            video_patches = split(vision["pixel_values_videos"], video_grids)
            # One vision block per merged frame pair, each labelled with a timestamp. A
            # processor that merged differently than the sampling predicted leaves the labels
            # and the blocks off by one.
            for reference, grid in zip(videos, video_grids):
                if int(grid[0]) != len(reference.block_timestamps):
                    raise ValueError(
                        f"the processor merged a reference video into {int(grid[0])} vision blocks but H3 "
                        f"labels {len(reference.block_timestamps)} of them"
                    )
            video_block_token_counts = [int(grid[1]) * int(grid[2]) // merge for grid in video_grids]

        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if not prompt_ids:
            raise ValueError("prompt tokenized to zero tokens")
        if len(prompt_ids) > MINIMAX_H3_MAX_TEXT_TOKENS:
            raise ValueError(f"prompt is {len(prompt_ids)} tokens, over the {MINIMAX_H3_MAX_TEXT_TOKENS}-token budget")

        token_ids, token_tags = build_ref2va_presentation(
            tokenizer, prompt, references, image_token_counts, video_block_token_counts
        )
        if not token_ids:
            raise ValueError("the ref2va presentation tokenized to zero tokens")

        # Vision inputs in presentation order: the same walk the presentation used. `kinds`
        # comes along because a grid entry cannot say which modality it is -- a one-block video
        # has `t == 1` like an image -- and the rotary grid needs them separated by modality.
        ordered_patches, ordered_grids, kinds = [], [], []
        image_index = video_index = 0
        for reference in references:
            if reference.kind == "image":
                ordered_patches += image_patches[image_index : image_index + 1]
                ordered_grids.append(image_grids[image_index])
                kinds.append("image")
                image_index += 1
            elif reference.kind == "video":
                ordered_patches.append(video_patches[video_index])
                ordered_grids.append(video_grids[video_index])
                kinds.append("video")
                video_index += 1

        input_ids = torch.tensor([token_ids], dtype=torch.long)
        type_ids = torch.zeros_like(input_ids)
        type_ids[input_ids == image_pad] = 1
        type_ids[input_ids == video_pad] = 2
        return (
            input_ids,
            torch.tensor(token_tags, dtype=torch.long),
            type_ids,
            torch.cat(ordered_patches) if ordered_patches else None,
            torch.stack(ordered_grids) if ordered_grids else None,
            kinds,
        )

    def _prepare_text_encoder(self):
        """Make the on-device Qwen3-VL conditioner resident."""
        self._load_resident(self._text_encoder)
        return self._text_encoder

    def _build_vision_tower(self) -> None:
        """Build the Qwen3-VL vision tower, weights not loaded; `_prepare_vision_tower` loads them."""
        if self.sp_factor > 1:
            self._host_log(f"building the Qwen3-VL vision tower (tp{self.tp_factor}_sp{self.sp_factor})")
            self._vision_parallel_config = EncoderParallelConfig(
                tensor_parallel=ParallelFactor(mesh_axis=self.tp_axis, factor=self.tp_factor),
                sequence_parallel=ParallelFactor(mesh_axis=self.sp_axis, factor=self.sp_factor),
            )
            self._vision_tower, self._vision_config = build_minimax_h3_vision_tower(
                self.weights_dir / "text_encoder",
                mesh_device=self.mesh_device,
                parallel_config=self._vision_parallel_config,
                ccl_manager=self.vae_ccl_manager,
                load_weights=False,
                kv_gather_capacity=(
                    self.vision_patch_ladder[-1]
                    if self.vision_patch_ladder is not None
                    else padded_sequence_length(MINIMAX_H3_MAX_DECODABLE_KEYFRAME_PATCHES, self.sp_factor)
                ),
                use_persistent_ccl_buffers=self.use_persistent_ccl_buffers,
            )
        else:
            self._host_log("building the Qwen3-VL vision tower (replicated)")
            # Replicated: only names the weight cache.
            self._vision_parallel_config = self.vae_parallel_config
            self._vision_tower, self._vision_config = build_minimax_h3_vision_tower(
                self.weights_dir / "text_encoder", mesh_device=self.mesh_device, load_weights=False
            )

    def _prepare_vision_tower(self):
        if self._vision_tower is None:  # a serving task switch dropped it
            self._build_vision_tower()
        self._load_resident(self._vision_tower)
        return self._vision_tower

    def encode_prompt(
        self,
        prompt: str,
        *,
        keyframes: Sequence[Image.Image] = (),
        references: Sequence[MiniMaxH3PreparedReference] = (),
    ) -> tuple[ttnn.Tensor, torch.Tensor]:
        """Prompt to `(prompt_embeds [1, seq_len, 5120], text_token_tags [L])`, encoded on device.

        The presentation has no chat template and no special tokens. For `t2va` it is the verbatim
        prompt and every row is text-tagged. For `fl2va` each keyframe contributes
        `"<Picture i>: " + <|vision_start|> + N x <|image_pad|> + <|vision_end|>` ahead of the prompt,
        and the **whole vision block is video-tagged** -- that tag is what the DiT's AdaLN keys off, so
        text-tagging it would mis-modulate every one of those rows with no PCC signal anywhere.

        For `ref2va` the presentation is instead one label per reference, numbered per modality, with a
        vision block for an image and one *timestamped* vision block per merged frame pair for a video;
        an audio reference is a label alone, because a waveform never reaches the conditioner.
        `keyframes` and `references` are mutually exclusive.

        Every call runs the encoder; with the default co-residency the weights are already on
        device, so this costs the ~2.8 s forward, not the 50 GB reload.
        """
        # The conditioner's CCL managers (text encoder, vision tower) cache a ping-pong pair per presentation length
        # for the life of the process; the returned taps are fresh tensors, so the pairs can go once the encode is done.
        with (
            self.encoder_ccl_manager.transient_ping_pong_buffers(),
            self.vae_ccl_manager.transient_ping_pong_buffers(),
        ):
            return self._encode_prompt_device(prompt, keyframes=keyframes, references=references)

    def _encode_prompt_device(
        self,
        prompt: str,
        *,
        keyframes: Sequence[Image.Image] = (),
        references: Sequence[MiniMaxH3PreparedReference] = (),
    ) -> tuple[ttnn.Tensor, torch.Tensor]:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if keyframes and references:
            raise ValueError("keyframes (fl2va) and references (ref2va) are different tasks; pass one or neither")

        vision_key = self._vision_reuse_key(keyframes, references)
        vision_seen = vision_key in self._vision_reuse
        vision_kept = self._vision_reuse.pop(vision_key, None)
        image_grids = vision_kept[0] if vision_kept else None
        if references:
            input_ids, tags, type_ids, pixel_values, grid_thw, vision_kinds = self._build_ref2va_presentation(
                prompt, references, image_grids
            )
        else:
            input_ids, tags, type_ids, pixel_values, grid_thw = self._build_presentation(prompt, keyframes, image_grids)
            # An fl2va keyframe is an image, and t2va has no vision entries at all.
            vision_kinds = ["image"] * (0 if grid_thw is None else len(grid_thw))
        # The vision path is taken by any request with an image or video reference.
        has_vision = grid_thw is not None
        seq_len = input_ids.shape[1]
        detail = ""
        if references:
            kinds = "+".join(reference.kind for reference in references)
            detail = f" ({int((type_ids > 0).sum())} of them vision, references {kinds})"
        elif keyframes:
            detail = f" ({int(type_ids.sum())} of them vision, {len(keyframes)} keyframe(s))"
        vision_pad = None
        num_patches = int(grid_thw.prod(dim=-1).sum()) if has_vision else 0
        if vision_kept:
            detail += ", vision output reused"
        elif has_vision and self.vision_patch_ladder is not None:
            vision_pad = self._force_vision_pad
            if vision_pad is None:
                vision_pad = select_bucket(num_patches, self.vision_patch_ladder)
            elif vision_pad not in self.vision_patch_ladder:
                raise ValueError(
                    f"forced vision pad {vision_pad} is not in the vision patch ladder {self.vision_patch_ladder}"
                )
            elif num_patches > vision_pad:
                raise ValueError(f"forced vision pad {vision_pad} is smaller than the {num_patches} vision patches")
            detail += f", {num_patches} vision patches padded to {vision_pad}"
        self._log(f"encoding {seq_len} presentation tokens on device" + detail)

        true_seq_len = seq_len
        sp_alignment = self.sp_factor * ttnn.TILE_SIZE
        if self.task == "ref2va" and self.sp_factor > 1:
            target = self._force_prompt_pad
            if target is None:
                target = select_bucket(seq_len, self.presentation_ladder)
            elif target not in self.presentation_ladder:
                raise ValueError(
                    f"forced prompt pad {target} is not in the presentation ladder {self.presentation_ladder}"
                )
            elif seq_len > target:
                raise ValueError(f"forced prompt pad {target} is smaller than the presentation {seq_len}")
            if seq_len < target:
                input_ids = torch.nn.functional.pad(input_ids, (0, target - seq_len))
                type_ids = torch.nn.functional.pad(type_ids, (0, target - seq_len))
                seq_len = target
        elif self.sp_factor > 1 and seq_len % sp_alignment:
            seq_len = ((seq_len + sp_alignment - 1) // sp_alignment) * sp_alignment
            input_ids = torch.nn.functional.pad(input_ids, (0, seq_len - true_seq_len))
            type_ids = torch.nn.functional.pad(type_ids, (0, seq_len - true_seq_len))

        encoder = self._prepare_text_encoder()

        # The vision tower, and the two ways its output enters the decoder. Run before the rope tables
        # so a tower failure surfaces before any decoder work.
        vision_kwargs = {}
        if has_vision:
            tower = self._prepare_vision_tower()
            if vision_kept:
                merged, *deepstack = (tower.gather_tokens(ttnn.to_device(x, self.mesh_device)) for x in vision_kept[1])
            else:
                vis_cos, vis_sin = tower.prepare_rope(grid_thw)
                p_patches, p_pos, (p_cos, p_sin), p_cu, _ = pad_patches_for_sp(
                    pixel_values.float(),
                    tower.prepare_pos_embeds(grid_thw),
                    (vis_cos, vis_sin),
                    vision_cu_seqlens(grid_thw),
                    sp_factor=self.sp_factor,
                    pad_to=vision_pad,
                )

                sp_kw = {"mesh_axis": self.sp_axis, "shard_dim": 0} if self.sp_factor > 1 else {}
                merged, deepstack = tower.forward(
                    bf16_tensor(p_patches, device=self.mesh_device, **sp_kw),
                    pos_embeds=bf16_tensor(p_pos, device=self.mesh_device, **sp_kw),
                    rope=(
                        bf16_tensor(p_cos, device=self.mesh_device, **sp_kw),
                        bf16_tensor(p_sin, device=self.mesh_device, **sp_kw),
                    ),
                    cu_seqlens=p_cu,
                )
            # Both pad ids, in sequence order. `merge_vision` consumes the tower's rows in run
            # order and the patches were concatenated in presentation order, so the two match.
            pad_ids = [self.tokenizer.convert_tokens_to_ids(token) for token in ("<|image_pad|>", "<|video_pad|>")]
            runs = vision_token_runs(input_ids, pad_ids)
            # One run per image and one per merged frame pair of a video, i.e. one per grid
            # entry once `t` is expanded. A mismatch scatters one reference's tokens into
            # another's rows.
            expected_runs = int(sum(int(grid[0]) for grid in grid_thw))
            assert (
                len(runs) == expected_runs
            ), f"expected {expected_runs} vision run(s) in the presentation, found {len(runs)}"
            covered = sum(length for _, length in runs)
            real_tokens = num_patches // tower.spatial_merge_size**2
            assert covered == real_tokens, f"vision runs cover {covered} rows but the tower has {real_tokens} tokens"
            # merged tokens REPLACE the `<|image_pad|>` row embeddings; deepstack features are ADDED to
            # those same rows after the first three decoder layers. Not interchangeable.
            vision_kwargs = {"vision_embeds": merged, "vision_runs": runs, "deepstack_embeds": deepstack}

        # With a vision run the three mRoPE axes diverge, so `mrope_interleaved` stops being a no-op
        # and the chunked section split is wrong. t2va keeps the default (shared `arange`) path, where
        # the two layouts are bit-identical -- measured.
        rope_scaling = self._text_config["rope_scaling"]
        position_ids = None
        if has_vision:
            if not rope_scaling.get("mrope_interleaved"):
                raise ValueError("this checkpoint does not declare mrope_interleaved; the vision rope path assumes it")

            # Qwen3-VL walks the sequence per modality run and pulls from the matching grid
            # iterator, so the two go in separately, each in the order its own runs appear.
            def grids_of(kind: str):
                selected = [grid for grid, entry in zip(grid_thw, vision_kinds) if entry == kind]
                return torch.stack(selected) if selected else None

            position_ids = mrope_position_ids(
                type_ids,
                image_grid_thw=grids_of("image"),
                video_grid_thw=grids_of("video"),
                spatial_merge_size=self._vision_config["spatial_merge_size"],
            )
        cos, sin = create_rope_tensors(
            1,
            seq_len,
            None,
            self._text_config["head_dim"],
            rope_scaling.get("rope_theta", self._text_config["rope_theta"]),
            rope_scaling["mrope_section"],
            position_ids=position_ids,
            interleaved=has_vision,
        )
        tt_ids, pos_embeds = encoder.upload_inputs(input_ids, cos, sin)
        # Causal, and a single un-padded presentation, so no mask is needed.
        taps = encoder.forward(
            tt_ids, attention_mask=None, pos_embeds=pos_embeds, num_layers=self._warm_encoder_layers, **vision_kwargs
        )
        if vision_key is not None:
            if vision_seen and vision_kept is None:
                # Kept on the host, since the denoise trace replays over whatever was allocated after its capture. Read
                # once the encoder is under way, so the read and the encoder overlap; every device holds the same rows.
                sp_kw = {"mesh_axis": self.sp_axis, "shard_dim": -2} if self.sp_factor > 1 else {}
                vision_kept = grid_thw, [
                    bf16_tensor(local_device_to_torch(x), device=self.mesh_device, on_host=True, **sp_kw)
                    for x in (merged, *deepstack)
                ]
            # Most recent last: the oldest goes first.
            self._vision_reuse[vision_key] = vision_kept
            while len(self._vision_reuse) > _VISION_REUSE_KEPT:
                del self._vision_reuse[next(iter(self._vision_reuse))]
        return taps[0], tags

    def _vision_reuse_key(
        self, keyframes: Sequence[Image.Image], references: Sequence[MiniMaxH3PreparedReference]
    ) -> tuple | None:
        """What the vision tower's output depends on besides the weights: every picture's size and pixels, in order (a
        picture's rows change with its place in the batch), and a forced pad. None when the key is off, without a
        picture, or with a reference video."""
        if os.environ.get(_VISION_REUSE_ENV, "0").strip() != "1":
            return None
        if any(reference.kind == "video" for reference in references):
            return None
        pictures = [*keyframes, *(reference.image for reference in references if reference.kind == "image")]
        return (self._force_vision_pad, *map(_picture_digest, pictures)) if pictures else None

    def _encode_request_prompt(
        self,
        flavor: str,
        prompt: str,
        keyframes: Sequence[Image.Image],
        references: Sequence[MiniMaxH3PreparedReference] = (),
    ) -> tuple[ttnn.Tensor, torch.Tensor]:
        """`encode_prompt` for a request. One that repeats the prompt and the keyframes or references of one of the
        last `_PROMPT_REUSE_KEPT` requests, as every clip of a stream does, keeps a host copy of its encode, and from
        its third run on uploads that copy instead of running the encoder. `MINIMAX_H3_PROMPT_REUSE=0` encodes every
        request."""
        if os.environ.get(_PROMPT_REUSE_ENV, "1").strip() == "0":
            return self.encode_prompt(prompt, keyframes=keyframes, references=references)
        key = prompt_reuse_key(flavor, prompt, keyframes, references)
        seen = key in self._prompt_reuse
        kept = self._prompt_reuse.pop(key, None)
        if kept is None:
            prompt_embeds, tags = self.encode_prompt(prompt, keyframes=keyframes, references=references)
            # Reading the encode back waits for the encoder (0.05 s of a 10 s clip), so a request pays it only once
            # it has repeated. The encoder's gather leaves the same rows on every device: one copy stands for all.
            kept = (local_device_to_torch(prompt_embeds), tags) if seen else None
        else:
            self._log(f"prompt encode reused: {kept[1].shape[0]} presentation tokens uploaded")
            prompt_embeds, tags = bf16_tensor(kept[0], device=self.mesh_device), kept[1]
        # Most recent last: the oldest goes first.
        self._prompt_reuse[key] = kept
        while len(self._prompt_reuse) > _PROMPT_REUSE_KEPT:
            del self._prompt_reuse[next(iter(self._prompt_reuse))]
        return prompt_embeds, tags

    def _prepare_host_text_encoder(self):
        """The released Qwen3-VL conditioner on the host (CPU), loaded once, for `encode_prompt_host`."""
        if self._host_text_encoder is None:
            from transformers import Qwen3VLForConditionalGeneration

            self._host_log("building the Qwen3-VL conditioner on the HOST (reference encode)")
            hf = Qwen3VLForConditionalGeneration.from_pretrained(
                str(self.weights_dir / "text_encoder"), dtype=torch.bfloat16
            )
            self._host_text_encoder = hf.model.eval()
        return self._host_text_encoder

    def _split_host_vision_inputs(self, pixel_values, grid_thw, vision_kinds, dtype):
        """Split the presentation's concatenated vision patches into the conditioner's per-modality
        image/video inputs, reusing the device's pixels so only the encoder differs."""
        if grid_thw is None:
            return {}
        counts = [int(grid.prod()) for grid in grid_thw]
        assert (
            sum(counts) == pixel_values.shape[0]
        ), f"{sum(counts)} patches expected from the grids, presentation carries {pixel_values.shape[0]}"
        chunks, cursor = [], 0
        for count in counts:
            chunks.append(pixel_values[cursor : cursor + count])
            cursor += count

        def gather(kind: str):
            selected = [(chunks[i], grid_thw[i]) for i, entry in enumerate(vision_kinds) if entry == kind]
            if not selected:
                return None, None
            return torch.cat([p for p, _ in selected]), torch.stack([g for _, g in selected])

        vision_kwargs = {}
        image_pixels, image_grids = gather("image")
        if image_pixels is not None:
            vision_kwargs["pixel_values"] = image_pixels.to(dtype)
            vision_kwargs["image_grid_thw"] = image_grids
        video_pixels, video_grids = gather("video")
        if video_pixels is not None:
            vision_kwargs["pixel_values_videos"] = video_pixels.to(dtype)
            vision_kwargs["video_grid_thw"] = video_grids
        return vision_kwargs

    def encode_prompt_host(
        self,
        prompt: str,
        *,
        keyframes: Sequence[Image.Image] = (),
        references: Sequence[MiniMaxH3PreparedReference] = (),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Host/reference twin of `encode_prompt`, for isolating device-encode issues.

        Builds the identical presentation, then runs the released conditioner on the CPU (slow).
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if keyframes and references:
            raise ValueError("keyframes (fl2va) and references (ref2va) are different tasks; pass one or neither")

        if references:
            input_ids, tags, type_ids, pixel_values, grid_thw, vision_kinds = self._build_ref2va_presentation(
                prompt, references
            )
        else:
            input_ids, tags, type_ids, pixel_values, grid_thw = self._build_presentation(prompt, keyframes)
            vision_kinds = ["image"] * (0 if grid_thw is None else len(grid_thw))

        seq_len = input_ids.shape[1]
        self._log(f"encoding {seq_len} presentation tokens on HOST (reference conditioner)")

        encoder = self._prepare_host_text_encoder()
        vision_kwargs = self._split_host_vision_inputs(pixel_values, grid_thw, vision_kinds, encoder.dtype)

        with torch.no_grad():
            outputs = encoder(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                mm_token_type_ids=type_ids,
                use_cache=False,
                output_hidden_states=True,
                **vision_kwargs,
            )
        embeds = outputs.hidden_states[MINIMAX_H3_TEXT_ENCODER_LAYER].float()
        return embeds, tags

    # ------------------------------------------------------------------ denoiser

    def _dit_weight_mode(self) -> str:
        return "resident_adaln_fsdp" if self.dit_fsdp else "resident_adaln"

    def _table_floor_rungs(self) -> tuple[int, ...]:
        """The ladder rungs whose fused matmuls read the block table with its floor (`agmm_block_size`): none."""
        return ()

    def _table_floor_rows(self) -> frozenset[int]:
        """`_table_floor_rungs` as the transformer reads them: token rows per device."""
        return frozenset(rung // self.sp_factor for rung in self._table_floor_rungs())

    def _balanced_pin_rows(self) -> frozenset[int]:
        """The token rows per device whose fused matmuls run the BALANCED pins in another mode (`agmm_pins`): none."""
        return frozenset()

    def _balanced_pins_at(self, rung: int, canvas: tuple[int, int]) -> bool:
        """Whether a request at `rung` on the latent `canvas` (height, width) runs `_balanced_pin_rows`' pins."""
        return True

    def _table_key_request(self, rung: int, request: dict) -> dict | None:
        """`request` on a canvas `_balanced_pins_at` turns down at `rung`, for warmup to compile that rung's other
        programs; None for a rung every canvas runs alike."""
        return None

    def _own_ladder_rungs(self) -> tuple[int, ...]:
        """The rungs this model adds to the ladder it is given: its table-floor rungs."""
        return self._table_floor_rungs()

    def _ladder_with_floor_rungs(self, ladder: tuple[int, ...]) -> tuple[int, ...]:
        """`ladder` with this model's own rungs under its top rung added: a rung nothing is served at reads no
        table."""
        if not ladder:
            return ladder
        missing = {rung for rung in self._own_ladder_rungs() if rung < ladder[-1]} - set(ladder)
        return tuple(sorted({*ladder, *missing})) if missing else ladder

    def _build_transformer(self) -> MiniMaxH3Transformer3DModel:
        # Read again: a live pipeline whose class was swapped (HyperFlow Flash prunes the layout) builds its own.
        self.transformer_config = self._read_config(self.transformer_subfolder)
        config = {k: v for k, v in self.transformer_config.items() if k not in ("rope_freq_dim", "rope_theta")}
        config["patch_size"] = tuple(config["patch_size"])
        if self._adaln_t_table is not None:
            config["time_embed_dim"] = comfy_h3.CURVE_PAD
            config["adaln_curve"] = True
        weight_mode = self._dit_weight_mode()
        self._host_log(
            f"building the {config['num_layers']}-layer transformer from {self.transformer_subfolder}/, "
            f"TP={self.tp_factor}/SP={self.sp_factor} ({weight_mode})"
        )
        return MiniMaxH3Transformer3DModel(
            **config,
            mesh_device=self.mesh_device,
            ccl_manager=self.ccl_manager,
            parallel_config=self.dit_parallel_config,
            is_fsdp=self.dit_fsdp,
            # Bucketed rungs each pin their own K/V gather pair; size one at the longest length for all.
            kv_gather_capacity=self.kv_gather_capacity,
            dynamic_length=self.dynamic_length,
            agmm_mode=self.agmm_mode,
            agmm_table_floor_rows=self._table_floor_rows(),
            agmm_balanced_rows=self._balanced_pin_rows(),
            pruned_speed_defaults=self.transformer_file is None
            or self.transformer_file.stem not in PRUNED_SPEED_DEFAULTS_OFF,
            ff1_output_dtype=self.ff1_output_dtype,
            vsa_config=self.vsa_config,
        )

    @property
    def kv_gather_capacity(self) -> int | None:
        """Rows of the ring attention's K/V gather pair, shared by every served length; None when unbounded."""
        return self.max_sequence_length if (self.bucket_denoise or self.dynamic_length) else None

    def _bind_kv_gather_pair(self, transformer: MiniMaxH3Transformer3DModel) -> None:
        """Allocate the capacity-sized K/V gather pair once, outside the per-request transient scope.
        Idempotent."""
        attn = transformer.transformer_blocks[0].attn
        if self.kv_gather_capacity is None or not attn.use_ring:
            return
        shape = (1, attn.n_local_heads, ttnn.TILE_SIZE, attn.head_dim)
        for _ in ("k", "v"):  # two calls leave the ping-pong index where attention expects it
            self.ccl_manager.get_ag_ping_pong_buffer(
                shape, 2, self.sp_axis, dtype=ttnn.bfloat16, capacity=self.kv_gather_capacity
            )

    def _prepare_transformer(self) -> MiniMaxH3Transformer3DModel:
        if not self._transformer.is_loaded():
            # Per-shape tensors are reused only for as long as the weights they were bound beside stay loaded.
            for state in (*self._buckets.values(), self._request_state):
                state.shape_key = state.host_tables = None
            self._index_shape_key = None
        self._load_resident(self._transformer)
        return self._transformer

    @property
    def _transformer(self) -> MiniMaxH3Transformer3DModel:
        try:
            return self.__dict__["_transformer"]
        except KeyError:
            raise AttributeError("_transformer") from None

    @_transformer.setter
    def _transformer(self, transformer: MiniMaxH3Transformer3DModel) -> None:
        # A transformer assigned after the build (a serving weights switch builds one, places its weights and assigns
        # it) takes the old one's place in `residency` at once, not at its first load: until then the other entries
        # would evict the old one in its place.
        self.__dict__["_transformer"] = transformer
        if "residency" in self.__dict__:
            self._register_residency()

    @property
    def patch_size(self) -> tuple[int, int, int]:
        return tuple(self.transformer_config["patch_size"])

    def _device_metadata(
        self, layout: MiniMaxH3PackedSequence, padded_len: int, vsa_geometry: MiniMaxH3VSAGeometry | None = None
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Rotary tables for the padded global sequence as host tensors, sharded on SP the way the model
        fractures it.

        Pad rows are excluded from attention by ring attention's `logical_n`, so their rotary values
        are arbitrary --- but they must exist, hence the zero tail rather than a shorter table.
        Under VSA the rows are in tile order, pad slots repeating a real row of their tile.
        """
        position_ids = layout.position_ids
        if vsa_geometry is not None:
            position_ids = vsa_geometry.permute_metadata(position_ids)
        pad = padded_len - position_ids.shape[0]
        if pad:
            position_ids = torch.cat([position_ids, torch.zeros(pad, 3, dtype=position_ids.dtype)])
        cos, sin = _rope_tables(
            position_ids,
            rope_freq_dim=self.rope_freq_dim,
            rope_theta=self.rope_theta,
            head_dim=self.transformer_config["attention_head_dim"],
        )
        rotary_dim = cos.shape[-1]

        def seq_sharded(t):
            # tt_dit's own from_torch, not ttnn's: `mesh_axes` is the wrapper's mesh-distribution
            # spec, and the row axis is fractured on SP exactly as the model fractures the sequence.
            return from_torch(
                t.reshape(1, 1, padded_len, rotary_dim),
                device=self.mesh_device,
                dtype=ttnn.float32,
                mesh_axes=[..., self.sp_axis, None],
                on_host=True,  # tilized on the host: no device tilize keyed on the length
            )

        return seq_sharded(cos), seq_sharded(sin)

    def _row_indices(self, values: torch.Tensor, padded_len: int) -> ttnn.Tensor:
        """A per-row index tensor on the host, ROW_MAJOR uint32 (what `ttnn.embedding` takes, so no device typecast;
        the builders emit only values >= 0, so the bits equal int32's) and sharded on SP along the row axis."""
        pad = padded_len - values.shape[0]
        if pad:
            values = torch.cat([values, torch.zeros(pad, dtype=values.dtype)])
        return from_torch(
            values.to(torch.int32).reshape(1, 1, 1, padded_len),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, self.sp_axis],
            on_host=True,
        )

    def _logical_length(self, value: int) -> ttnn.Tensor:
        """The logical packed length as a replicated [1, 1, 1, 1] uint32 tensor."""
        return from_torch(
            torch.tensor([value], dtype=torch.int64).reshape(1, 1, 1, 1),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, None],
        )

    def _replicated_indices(self, values: torch.Tensor, on_host: bool = False) -> ttnn.Tensor:
        """An index tensor, ROW_MAJOR uint32 and replicated -- `_row_indices` without the shard."""
        return from_torch(
            values.to(torch.int32).reshape(1, 1, 1, -1),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, None],
            on_host=on_host,
        )

    def _request_ladder(
        self, keyframe_anchors: Sequence[str], seq_len: int, canvas: tuple[int, int] | None = None
    ) -> tuple[int, ...]:
        """The rungs a request with these keyframes, this length and this latent `canvas` (height, width) picks
        from: the whole ladder."""
        return self.bucket_ladder

    def _select_bucket(
        self, seq_len: int, keyframe_anchors: Sequence[str] = (), canvas: tuple[int, int] | None = None
    ) -> int:
        """The rung this request pads to: `warmup`'s forced rung, else the smallest of its ladder that fits."""
        if self._force_bucket is not None:
            rung = self._force_bucket
            if rung not in self.bucket_ladder:
                raise ValueError(f"forced bucket {rung} is not in the ladder {self.bucket_ladder}")
            if seq_len > rung:
                raise ValueError(f"forced bucket {rung} is smaller than the packed length {seq_len}")
            return rung
        return select_bucket(seq_len, self._request_ladder(keyframe_anchors, seq_len, canvas))

    def _padded_length(self, seq_len: int) -> int:
        """The unbucketed padded length: `warmup`'s forced length, else `seq_len` at the SP alignment. The
        dynamic-length pipeline admits nothing beyond `max_sequence_length`."""
        if self._force_pad_to is not None:
            pad_to = self._force_pad_to
            if seq_len > pad_to:
                raise ValueError(f"forced padded length {pad_to} is smaller than the packed length {seq_len}")
            return pad_to
        pad_to = padded_sequence_length(seq_len, self.sp_factor)
        if self.dynamic_length and pad_to > self.max_sequence_length:
            raise ValueError(
                f"packed sequence length {seq_len} pads to {pad_to}, beyond the longest served packed length "
                f"{self.max_sequence_length}; shorten the request or deploy with a larger max_sequence_length"
            )
        return pad_to

    def _condition_video_buffer(self, num_cond: int, cap: int) -> tuple[StateTensor, int]:
        """The upload buffer of a request's condition-video rows and its row count."""
        short = self.condition_video_short_rows
        if os.environ.get(_CONDITION_SHORT_ENV, "1").strip() == "0":
            short = None
        if short is not None and num_cond <= short < cap:
            return self._tt_cond_video_short, short
        return self._tt_cond_video, cap

    @staticmethod
    def _pad_host_rows(rows: torch.Tensor, capacity: int) -> torch.Tensor:
        """`[n, C] -> [capacity, C]`, zero tail. The caps were checked before any upload."""
        if rows.shape[0] == capacity:
            return rows
        return torch.cat([rows, torch.zeros(capacity - rows.shape[0], rows.shape[-1], dtype=rows.dtype)])

    def _assembly_source_offsets(self, caps: MiniMaxH3ArenaCaps) -> dict[str, int]:
        """Row offset of each stream segment in the transformer's source table; must mirror `forward`."""
        offsets = {"text": 0, "condition_video": caps.prompt}
        cursor = caps.prompt + caps.condition_video_rows
        if self.task == "ref2va":
            offsets["condition_audio"] = cursor
            cursor += caps.condition_audio_rows
        offsets["audio"] = cursor
        offsets["video"] = cursor + caps.audio_rows
        return offsets

    def _assembly_indices(
        self,
        condition_spec: Sequence[tuple[str, int]],
        caps: MiniMaxH3ArenaCaps,
        l_len: int,
        a_len: int,
        v_len: int,
        rung: int,
        vsa_geometry: MiniMaxH3VSAGeometry | None = None,
    ) -> ttnn.Tensor:
        """Source-table row of each packed row, on the host: `[text | condition blocks | audio | video | pad]`.

        Pad rows point at source row 0 so the gathered content is finite. Under VSA the rows are in tile order.
        """
        src = self._assembly_source_offsets(caps)
        indices = torch.zeros(rung, dtype=torch.int32)
        indices[:l_len] = torch.arange(l_len)
        pos = l_len
        cursors = {"video": 0, "audio": 0}
        for modality, rows in condition_spec:
            base = src[f"condition_{modality}"] + cursors[modality]
            cursors[modality] += rows
            indices[pos : pos + rows] = torch.arange(base, base + rows)
            pos += rows
        indices[pos : pos + a_len] = torch.arange(src["audio"], src["audio"] + a_len)
        pos += a_len
        indices[pos : pos + v_len] = torch.arange(src["video"], src["video"] + v_len)
        if vsa_geometry is not None:
            indices = vsa_geometry.permute_metadata(indices[: vsa_geometry.seq_len])
        if self._shard_assembly_indices:
            return self._row_indices(indices, rung)
        return self._replicated_indices(indices, on_host=True)

    def _output_indices(
        self, start: int, count: int, capacity: int, vsa_geometry: MiniMaxH3VSAGeometry | None = None
    ) -> ttnn.Tensor:
        """Padded-global-sequence row of each target row of one modality, at the arena capacity."""
        indices = torch.full((capacity,), start, dtype=torch.int32)
        indices[:count] = torch.arange(start, start + count)
        if vsa_geometry is not None:
            indices = vsa_geometry.untile_index[indices.long()].to(torch.int32)
        return self._replicated_indices(indices)

    def _vsa_geometry(
        self,
        layout: MiniMaxH3PackedSequence,
        grid: tuple[int, int, int],
        keyframe_anchors: Sequence[str] = (),
        canvas: tuple[int, int] | None = None,
    ) -> MiniMaxH3VSAGeometry:
        """Select the request's rung and lay its VSA tiles out in it. Host only.

        Everything before the generated video is dense prefix: `[text | condition keyframes | audio]` for t2va /
        fl2va, `[text | reference blocks | target audio]` for ref2va. Each run of one modality is its own 1D segment,
        so a chunk never mixes a reference's audio with its frames. The rung is the smallest that holds the tiles in
        whole 64-row blocks.
        """
        segments = prefix_segments_from_layout(layout, grid)
        min_len = vsa_min_padded_len(segments, grid, self.sp_factor)
        if self.bucket_denoise:
            rung = self._select_bucket(min_len, keyframe_anchors, canvas=canvas)
        else:
            rung = self._padded_length(min_len)
        geometry = build_vsa_geometry(segments, grid, sp_factor=self.sp_factor, padded_len=rung)
        self._log(f"VSA geometry: {geometry.n_real_tiles} tiles in {geometry.n_blocks} blocks at rung {rung}")
        return geometry

    def _sound_column_geometry(
        self, layout: MiniMaxH3PackedSequence, after_lowres: bool = False
    ) -> SoundColumnGeometry | None:
        """The row order of a pipeline whose sound rows run through weights of their own; None: the packed order."""
        return None

    # ------------------------------------------------------------------ decode

    def _register_residency(self) -> None:
        """Coresident tasks keep the text encoder and the transformer loaded; unless `vae_residency_mode` is "keep",
        the transformer evicts the video VAE, which reloads (or gathers its shards) on its next use. Untraced and with
        its stitcher / blender caches freed by an eviction hook, an offloaded VAE module releases no trace. Other
        tasks evict each stage before the next one loads; the VAE encoders and the audio VAE halves yield to the video
        VAE decoder, and the audio halves to the DiT. The vision tower is permanent.

        Fills an empty table from the pipeline's current modules, so a second call leaves no module of an earlier one
        behind, as a key or in another entry's `evicts`."""
        self.__dict__.pop("residency", None)
        transformer, text_encoder, decoder = self._transformer, self._text_encoder, self._vae.decoder
        vae_modules = list(self._vae.modules)
        # `keep_audio_encoder`: no module lists the audio encoder, so a new soundtrack finds it loaded. A T-sharded
        # one too: the tail masks it uploads per soundtrack are freed with each encode, so a kept encoder holds
        # nothing that was allocated after a trace's capture. Not by default on the quad's traced denoise, where a
        # kept encoder is unmeasured.
        keep = self.keep_audio_encoder
        if keep is None:
            kept_vae = self.coresident and self.vae_residency_mode == "keep"
            keep = kept_vae and not (self.trace_denoise and self.audio_t_shard and ttnn.using_distributed_env())
        self._audio_encoder_kept = keep
        kept_audio = self._audio_encoder if self._audio_encoder_kept else None
        audio = [m for m in (self._audio_encoder, self._audio_decoder) if m is not None and m is not kept_audio]
        register = self.residency.register
        if self.coresident:
            evict_vae = self.vae_residency_mode != "keep"
            # The reference encoders (ref2va's video VAE encoder and the audio encoder, unless kept) run before the
            # denoise and not again until the next job's encode, so the transformer evicts them: with the VAE kept, the
            # video reference's encode buffers then fit beside it job after job. They hold no trace, so their eviction
            # releases none.
            ref_encoders = [
                m for m in (self._vae.video_encoder, self._audio_encoder) if m is not None and m is not kept_audio
            ]
            evicts = [*vae_modules, *(m for m in ref_encoders if m not in vae_modules)] if evict_vae else ref_encoders
            register(transformer, self._transformer_spec(), evicts=evicts)
            register(text_encoder, self._text_encoder_spec())
            for module in vae_modules:
                if not evict_vae:
                    on_evict = () if module in ref_encoders else None
                    register(module, self._vae_spec(module), on_evict=on_evict)
                elif self.vae_residency_mode == "shard_decoder" and module is decoder:
                    # ltx-rt: sharding the decoder before each denoise releases no trace, so the held denoise
                    # traces survive it (main releases them here).
                    register(
                        module,
                        self._vae_spec(module),
                        mode=Shard(self.sp_axis, self.vae_ccl_manager),
                        on_evict=(),
                    )
                else:
                    register(module, self._vae_spec(module), on_evict=())
        else:
            register(text_encoder, self._text_encoder_spec(), evicts=[transformer, *vae_modules])
            register(transformer, self._transformer_spec(), evicts=[text_encoder, *vae_modules, *audio])
            encoders = [m for m in vae_modules if m is not decoder]
            for module in encoders:
                register(module, self._vae_spec(module), evicts=[text_encoder, transformer])
            # The video VAE decoder needs most of DRAM, so the VAE encoders and the audio halves yield to it.
            register(decoder, self._vae_spec(decoder), evicts=[text_encoder, transformer, *encoders, *audio])
        if self._vision_tower is not None:  # None: dropped by a serving task switch, built again at its next use
            register(
                self._vision_tower,
                {
                    "model_name": MODEL_NAME,
                    "subfolder": "vision_tower",
                    "parallel_config": self._vision_parallel_config,
                    "mesh_shape": tuple(self.mesh_device.shape),
                    "mesh_device": self.mesh_device,
                    # Keyed by the checkpoint shards' content, as ltx-rt's vision cache was.
                    "sources": minimax_h3_vision_sources(self.weights_dir / "text_encoder"),
                    "get_torch_state_dict": lambda: load_minimax_h3_vision_state_dict(
                        self.weights_dir / "text_encoder"
                    ),
                },
            )
        if self._audio_encoder is not None:
            register(self._audio_encoder, self._audio_encoder_spec(), on_evict=() if self.coresident else None)
        register(self._audio_decoder, self._audio_decoder_spec())

    def _load_resident(self, module: Module) -> None:
        """Make `module` resident through `residency`.

        A module put in after the build (a serving task switch gives the VAE its ref2v video encoder, or drops the
        vision tower, which is then built again) has no entry: the table is filled again from the pipeline's current
        modules, where a new module gets a new entry and a rebuilt one takes the place of the one it replaces."""
        self._ensure_residency_entry(module)
        self.residency.load(module)

    def _ensure_residency_entry(self, module: Module) -> None:
        if module not in self.residency._entries:
            self._register_residency()

    def _transformer_spec(self) -> dict:
        # VSA adds the zero-init `to_gate_compress` weights, so it caches apart.
        vsa = "_vsa" if self.vsa_config else ""
        return {
            "model_name": MODEL_NAME,
            "subfolder": f"{self._transformer_cache_name()}_{self._dit_weight_mode()}{vsa}",
            "parallel_config": self.dit_parallel_config,
            "mesh_shape": tuple(self.mesh_device.shape),
            "mesh_device": self.mesh_device,
            "get_torch_state_dict": self._read_transformer_state,
            "ccl_manager": self.ccl_manager,
        }

    def _text_encoder_spec(self) -> dict:
        return minimax_h3_text_encoder_spec(
            self.weights_dir / "text_encoder",
            parallel_config=self.encoder_parallel_config,
            mesh_device=self.mesh_device,
            is_fsdp=True,
        )

    def _vae_spec(self, module: Module) -> dict:
        """One VAE sub-model's cache keywords, keyed by its shape and conv3d blocking.

        Each `(T, H, W)` sub-model holds its own shape-specialised conv3d weight layout, so the shape
        is part of the key; `conv3d_blocking_hash` covers the `C_in_block` and depth-to-space stride
        that `prepare_conv3d_weights` bakes into the cached bytes, exactly as `vae_wan2_1` does. The
        VAE is data-parallel with replicated weights, so its parallel config is the DP one.
        """
        subfolder = self._vae.get_module_subfolder(module)
        blocking = conv3d_blocking_hash(module)
        return {
            "model_name": MODEL_NAME,
            "subfolder": f"{subfolder}_{blocking}" if blocking else subfolder,
            "parallel_config": self.vae_parallel_config,
            "mesh_shape": tuple(self.mesh_device.shape),
            "mesh_device": self.mesh_device,
            # The whole VAE checkpoint is fp32 and the port keeps it there.
            "dtype": "fp32",
            "get_torch_state_dict": lambda: dict(self._vae.state_for(module)),
            "ccl_manager": self.vae_ccl_manager,
            # Keyed by the checkpoint's content, so a changed VAE checkpoint or module layout rebuilds the leaf
            # instead of serving stale converted weights.
            "sources": self._safetensors_files("vae"),
        }

    def _load_vae_module(self, module: Module) -> None:
        """`MiniMaxH3Vae.weight_loader`: make one VAE sub-model resident through `residency`."""
        from_host = not module.is_loaded() and not module.is_transiently_sharded()
        self._load_resident(module)
        if from_host and self.vae_residency_mode == "shard_decoder" and module is self._vae.decoder:
            # Shard and gather once at each host load, so the shard and gather programs compile with the load (the
            # warmup) rather than at the first request's decode.
            module.shard(self.sp_axis)
            module.gather(self.vae_ccl_manager)

    @property
    def vae(self) -> MiniMaxH3Vae:
        """The video VAE orchestrator, constructed at init; sub-models load on first use."""
        return self._vae

    @property
    def audio_t_shard(self) -> bool:
        """Whether the reference soundtrack encoder is time-sharded over the mesh columns: the preset's
        `audio_t_shard`, off on the class's `_audio_t_shard_off_meshes`, unless `MINIMAX_H3_AUDIO_T_SHARD` was set
        at the build (1 on, anything else off). The class is read at each use: a built pipeline whose class was
        swapped (Flash's `adopt`) gets that class's answer."""
        if self._audio_t_shard_key is not None:
            return self._audio_t_shard_key == "1"
        return self._preset_audio_t_shard and tuple(self.mesh_device.shape) not in self._audio_t_shard_off_meshes

    def _build_audio_encoder(self) -> None:
        """The audio VAE's encoder half, for `ref2va` reference soundtracks.

        Only `ref2va` needs it -- `t2va` and `fl2va` never encode audio. Its state filter is the encoder's four
        prefixes, which is what keeps the load *strict*: `convert_minimax_h3_audio_state_dict` returns both halves,
        and a non-strict load would hide a renamed key.
        """
        config = self.audio_config
        self._audio_encoder_t_sharded = self.audio_t_shard
        t_factor = tuple(self.mesh_device.shape)[1] if self._audio_encoder_t_sharded else 1
        audio_parallel = ParallelFactor(factor=t_factor, mesh_axis=1) if t_factor > 1 else None
        self._host_log(f"building the audio encoder (ref2va reference soundtracks, t_factor={t_factor})")
        self._audio_encoder = MiniMaxH3AudioEncoder(
            encoder_dim=config["encoder_dim"],
            encoder_rates=tuple(config["encoder_rates"]),
            latent_dim=config["latent_dim"],
            latent_channels=config["latent_channels"],
            num_attention_heads=config["num_attention_heads"],
            mesh_device=self.mesh_device,
            stereo_split_axis=0,
            parallel_config=audio_parallel,
            ccl_manager=self.audio_ccl_manager if audio_parallel is not None else None,
            split_mode="weight",
            # One device shape for every soundtrack length: the encoder's programs are compiled once.
            pad_samples=MINIMAX_H3_MAX_REFERENCE_AUDIO_LATENTS * MINIMAX_H3_AUDIO_HOP,
        )

    def _audio_encoder_spec(self) -> dict:
        encoder = self._audio_encoder

        def read_state() -> dict[str, torch.Tensor]:
            converted = convert_minimax_h3_audio_state_dict(self._read_safetensors("audio_vae"))
            return {
                k: v
                for k, v in converted.items()
                if k.startswith(("encoder.", "pre_block.", "mean_proj.", "logs_proj."))
            }

        return {
            "model_name": MODEL_NAME,
            # The audio precision levers change the module's parameter set, so they are part of
            # the cache key -- read off the module so the key cannot drift from what was built.
            "subfolder": "audio_encoder" + weights_variant(encoder.split_mode, encoder.max_c_in_block),
            "parallel_config": self.vae_parallel_config,
            "mesh_shape": tuple(self.mesh_device.shape),
            "mesh_device": self.mesh_device,
            "dtype": "fp32",
            "get_torch_state_dict": read_state,
        }

    def _prepare_audio_encoder(self) -> MiniMaxH3AudioEncoder:
        stale = self._audio_encoder
        if stale is not None and self._audio_encoder_t_sharded not in (None, self.audio_t_shard):
            # Built for the other split (the pipeline's class was swapped since): evicted as the table says and
            # built again, which fills the table again without it. What its encodes cached in `audio_ccl_manager`
            # stays, as after any eviction: an encoder built with that split again finds it by shape.
            self._ensure_residency_entry(stale)
            self.residency.evict(stale)
            self._audio_encoder = None
        if self._audio_encoder is None:  # built for another task: a serving task switch to ref2va builds none
            self._build_audio_encoder()
        encoder = self._audio_encoder
        self._ensure_residency_entry(encoder)  # `_audio_encoder_kept` is the table's word
        if self._audio_encoder_kept and not encoder.is_loaded() and self.trace_denoise:
            # Kept through the denoise from here on, where a replay of a trace captured before this load could
            # overwrite it: the denoise traces are released first (the audio decoder's hold what they freed).
            self._release_denoise_traces()
        self._load_resident(encoder)
        return encoder

    def _encode_keyframes(self, vae: MiniMaxH3Vae, keyframes: Sequence[Image.Image]) -> torch.Tensor:
        """Prepared keyframes to packed conditioning rows, via the device VAE encoder.

        `encode_keyframes` takes the encoder as an injected callable, so the device VAE plugs straight
        in. `encode_clips` is the keyframe entry point (T=1, taps=1): all the keyframes' tiles in one
        pass over the mesh, whatever the keyframes' sizes.
        """
        return encode_keyframes(
            keyframes,
            None,
            self.vae_config.latents_mean,
            self.vae_config.latents_std,
            self.patch_size,
            raw_pixels=True,
            encode_clips=vae.encode_clips,
        )

    def _prepare_host_vae(self, *, want_encoder: bool = False, want_decoder: bool = False):
        """The released MiniMax-H3 video VAE on the host (CPU), built once and loaded per half on
        demand, for `_encode_keyframes_host` / `_decode_video_host`."""
        if self._host_vae is None:
            from diffusers.models.autoencoders.autoencoder_kl_minimax_h3 import AutoencoderKLMiniMaxH3

            self._host_log("building the video VAE on the HOST (reference encode/decode)")
            self._host_vae = AutoencoderKLMiniMaxH3(**self._read_config("vae")).eval()
        state = None
        if want_encoder and not self._host_vae_encoder_loaded:
            state = self._read_safetensors("vae")
            self._load_host_vae_half(state, ("encoder.", "quant_conv."))
            self._host_vae_encoder_loaded = True
        if want_decoder and not self._host_vae_decoder_loaded:
            state = state if state is not None else self._read_safetensors("vae")
            self._load_host_vae_half(state, ("decoder.", "post_quant_conv."))
            self._host_vae_decoder_loaded = True
        return self._host_vae

    def _load_host_vae_half(self, state: dict[str, torch.Tensor], prefixes: tuple[str, ...]) -> None:
        """Copy one half of the checkpoint into the host VAE; `unexpected` keys fail, `missing` ones are
        expected."""
        half = {k: v for k, v in state.items() if k.startswith(prefixes)}
        _, unexpected = self._host_vae.load_state_dict(half, strict=False)
        assert not unexpected, f"unexpected {prefixes[0]} keys loading the host VAE: {sorted(unexpected)[:5]}"

    def _encode_request_keyframes(self, keyframes: Sequence[Image.Image]) -> torch.Tensor:
        """`_encode_keyframes` for a request. The rows depend on the pictures alone, so a request whose keyframes
        are, picture for picture, one of the last `_KEYFRAME_REUSE_KEPT` sets takes that set's rows and runs no
        encode. `MINIMAX_H3_KEYFRAME_REUSE=0` encodes every request."""
        if os.environ.get(_KEYFRAME_REUSE_ENV, "1").strip() == "0":
            return self._encode_keyframes(self._vae, keyframes)
        key = prompt_reuse_key("", "", keyframes)[2:]
        rows = self._keyframe_reuse.pop(key, None)
        if rows is None:
            rows = self._encode_keyframes(self._vae, keyframes)
        else:
            self._log(f"keyframe encode reused: {len(keyframes)} pictures, {rows.shape[0]} rows")
        self._keyframe_reuse[key] = rows
        while len(self._keyframe_reuse) > _KEYFRAME_REUSE_KEPT:
            del self._keyframe_reuse[next(iter(self._keyframe_reuse))]
        return rows

    def _encode_keyframes_host(self, vae: MiniMaxH3Vae, keyframes: Sequence[Image.Image]) -> torch.Tensor:
        """Host/reference twin of `_encode_keyframes`, for isolating device keyframe-encode issues.

        Same conditioning math, encoded on the CPU; `vae` is unused (signature parity).
        """
        reference = self._prepare_host_vae(want_encoder=True)
        self._log(f"encoding {len(keyframes)} keyframe(s) on HOST (reference VAE encoder)")
        with torch.no_grad():
            return encode_keyframes(
                keyframes,
                reference._encode_clip,
                self.vae_config.latents_mean,
                self.vae_config.latents_std,
                self.patch_size,
            )

    def _build_audio_decoder(self) -> None:
        config = self.audio_config
        _shard_desc = (
            f"factor {self.audio_t_factor} over mesh axis {self._audio_t_axis}"
            if self.audio_t_factor > 1
            else "unsharded (factor 1)"
        )
        _src = f" (from {_AUDIO_T_FACTOR_ENV})" if self._audio_t_factor_from_env else ""
        self._host_log(f"building the audio decoder ({_shard_desc}{_src})")
        audio_parallel_config = (
            ParallelFactor(factor=self.audio_t_factor, mesh_axis=self._audio_t_axis)
            if self.audio_t_factor > 1
            else None
        )
        audio_ccl = self.audio_ccl_manager if audio_parallel_config is not None else None
        batch_shard_axis = None
        if audio_parallel_config is not None and not ttnn.using_distributed_env():
            other = 1 - self._audio_t_axis
            if tuple(self.mesh_device.shape)[other] >= 2:
                batch_shard_axis = other
            else:
                logger.warning(f"audio batch shard skipped: mesh axis {other} has one device")

        self._audio_decoder = MiniMaxH3AudioDecoder(
            latent_channels=config["latent_channels"],
            latent_dim=config["latent_dim"],
            decoder_dim=config["decoder_dim"],
            decoder_rates=tuple(config["decoder_rates"]),
            decoder_kernel_sizes=tuple(config["decoder_kernel_sizes"]),
            resblock_kernel_sizes=tuple(config["resblock_kernel_sizes"]),
            resblock_dilation_sizes=tuple(tuple(d) for d in config["resblock_dilation_sizes"]),
            mesh_device=self.mesh_device,
            parallel_config=audio_parallel_config,
            ccl_manager=audio_ccl,
            split_mode=self.audio_split_mode,
            pack_bands=_AUDIO_PACK_BANDS,
            act_mode="fused",
            batch_shard_axis=batch_shard_axis,
        )

    def _audio_decoder_spec(self) -> dict:
        decoder = self._audio_decoder

        def read_state() -> dict[str, torch.Tensor]:
            """Only the decoder's half of the converted checkpoint.

            `convert_minimax_h3_audio_state_dict` returns both halves (`encoder.*`,
            `pre_block.*`, `mean_proj.*`, `logs_proj.*` belong to the encoder), which is why the
            existing tests load it with `strict=False`. Filtering to the two prefixes this module
            owns keeps the load *strict* -- so a renamed key still fails -- and lets this go
            through the same `cache.load_model` path as everything else.
            """
            converted = convert_minimax_h3_audio_state_dict(self._read_safetensors("audio_vae"))
            return {k: v for k, v in converted.items() if k.startswith(("dec_in_proj.", "decoder."))}

        return {
            "model_name": MODEL_NAME,
            # The audio precision levers change the module's parameter set, so they are part of
            # the cache key -- read off the module so the key cannot drift from what was built.
            "subfolder": "audio_decoder"
            + weights_variant(
                decoder.split_mode,
                decoder.max_c_in_block,
                decoder.pack_bands,
                act_mode=decoder.act_mode,
                polyphase=decoder.polyphase_ups,
            ),
            "parallel_config": self.vae_parallel_config,
            "mesh_shape": tuple(self.mesh_device.shape),
            "mesh_device": self.mesh_device,
            "dtype": "fp32",
            "get_torch_state_dict": read_state,
        }

    def _prepare_audio_decoder(self) -> MiniMaxH3AudioDecoder:
        self._load_resident(self._audio_decoder)
        return self._audio_decoder

    @property
    def audio_sampling_rate(self) -> int:
        rate = 1
        for r in self.audio_config["decoder_rates"]:
            rate *= r
        # 800 samples per latent at 40 latents/s == 32 kHz. The latents-per-second figure is shared
        # with `audio_latent_num_frames`, so the audio *length* and the audio *sample rate* cannot
        # drift apart into a silent desync.
        return rate * MINIMAX_H3_AUDIO_LATENTS_PER_SECOND

    def _denormalize(self, latents: torch.Tensor, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
        """Undo a per-channel normalization. The channel axis is 1 and the rest broadcast.

        `ndim` is derived rather than passed: a mismatched value broadcasts silently rather than
        raising.
        """
        shape = (1, -1) + (1,) * (latents.ndim - 2)
        return latents * torch.tensor(std).view(shape) + torch.tensor(mean).view(shape)

    # ------------------------------------------------------------------ the call

    @cap_torch_threads(_CALL_TORCH_THREADS)
    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        *,
        image: Image.Image | None = None,
        last_image: Image.Image | None = None,
        references: Sequence[MiniMaxH3Reference] | None = None,
        num_frames: int | None = 124,
        aspect_ratio: tuple[int, int] = (16, 9),
        height: int | None = None,
        width: int | None = None,
        reference_resize_mode: str = "match",
        num_inference_steps: int = 50,
        seed: int = 0,
        on_event: PipelineEventCallback | None = None,
        on_video_frames: Callable[[np.ndarray], None] | None = None,
        on_audio: Callable[[torch.Tensor, int], None] | None = None,
    ) -> MiniMaxH3Output:
        """`image` and/or `last_image` select `fl2va`; `references` selects `ref2va`; neither `t2va`.

        `reference_resize_mode` applies to ref2va image references; only `match` is served.

        `on_video_frames` (yuv420 output only) gets the decoded planar frames in order, as read-only
        views of the returned `video`, each run as soon as its VAE chunk is decoded, so an encoder can
        consume them while the rest of the video and the audio decode. It runs on a background thread.

        `on_audio` gets the decoded soundtrack and its sampling rate, the same tensor as the output's
        `audio`, as soon as it is decoded. Where every module stays resident the audio decodes before
        the video VAE, so an encoder can work on it during the video decode; elsewhere the audio decoder
        only has room after the video, and `on_audio` runs at the end. It runs on the calling thread,
        between device decodes: it must return quickly, and its errors fail the request.

        Note that `fl2va` at a given seed does **not** reproduce `t2va` at that seed, even with a
        keyframe that contributes nothing: the conditioning noise is the first draw off the request
        generator and shifts the video and audio streams behind it. That is the reference's draw
        order.
        """
        on_event = on_event if on_event is not None else null_callback
        if on_video_frames is not None and self.vae_output_type != "yuv420":
            raise ValueError("on_video_frames needs vae_output_type='yuv420'")
        self.last_program_cache_misses = {}
        validate_request(
            image=image,
            last_image=last_image,
            references=references,
            aspect_ratio=aspect_ratio,
            height=height,
            width=width,
            # Warmup's forced runs shrink num_frames below the served range to fit the smaller rungs.
            num_frames=num_frames if self._force_bucket is None and self._force_pad_to is None else None,
        )
        self._refine_schedulers()  # a refine pass this pipeline has no form for is refused before any device work
        refine_sound(os.environ)  # and so is a bad `MINIMAX_H3_REFINE_SOUND`
        self._check_fast_sound(num_inference_steps)  # and a `MINIMAX_H3_FAST_SOUND` this pipeline has no form for
        sol_sparse_steps(os.environ)  # and so is a bad `H3_SOL_SPARSE_STEPS` or `H3_SOL_SPARSE_STEPS_JOB`
        kinds = ("bicubic", "trilinear", "learned")[: 3 if self._latent_upscaler else 2]
        if os.environ.get(LOWRES_UPSCALE_ENV, "bicubic") not in kinds:
            raise ValueError(
                f"{LOWRES_UPSCALE_ENV} is 'bicubic' or 'trilinear', or 'learned' in a process that loaded "
                f"{LOWRES_UPSCALER_ENV}, got {os.environ[LOWRES_UPSCALE_ENV]!r}"
            )

        if references is not None:
            return self._call_ref2va(
                prompt,
                references=references,
                num_frames=num_frames,
                aspect_ratio=aspect_ratio,
                height=height,
                width=width,
                reference_resize_mode=reference_resize_mode,
                num_inference_steps=num_inference_steps,
                seed=seed,
                on_event=on_event,
                on_video_frames=on_video_frames,
                on_audio=on_audio,
            )
        if num_frames is None:
            raise ValueError("num_frames may only be left to the references, and only for ref2va")

        # 1. Setup: keyframes, canvas, frame alignment and the derived latent geometry.
        # EXIF-transpose and RGB before anything else. `prepare_keyframe_image` does neither, and both
        # matter: a phone photo carries its rotation in EXIF and would encode sideways, and a palette or
        # RGBA PNG would reach `normalize_keyframe_pixels`'s channel permute with the wrong channel
        # count. The reference's setup block does both here too.
        sources = [ImageOps.exif_transpose(k).convert("RGB") for k in (image, last_image) if k is not None]

        if height is not None:
            height, width = self._resolve_explicit_canvas(height, width)
        else:
            # A keyframe's own dimensions decide the canvas; `aspect_ratio` only applies to t2va.
            height, width = resolve_canvas_size(*(sources[0].size if sources else aspect_ratio))
        ratio = self.vae_config.spatial_compression_ratio
        num_frames = align_num_frames(num_frames)
        latent_height, latent_width = height // ratio, width // ratio
        num_audio_latents = audio_latent_num_frames(num_frames)
        num_latent_frames = video_latent_num_frames(num_frames)
        # One conditioning block per anchor; `MINIMAX_H3_FIRST_LATENT_HOLD=1` adds the start image again at
        # latent 1 (`first_hold`), where the blocks fit the arena (`policy.FIRST_LATENT_HOLD_ENV`).
        _, patch_h, patch_w = self.patch_size
        held = os.environ.get(FIRST_LATENT_HOLD_ENV) == "1"
        keyframe_anchors = image_keyframe_anchors(
            image is not None,
            last_image is not None,
            os.environ,
            (latent_height // patch_h) * (latent_width // patch_w),
            self.arena_caps.condition_video_rows if held else None,
        )
        # Maps the clip assembly's host buffer while this request denoises, so the decode skips the
        # page faults of fresh memory (0.2-1.9 s for the first clips after a load or length switch).
        if self.vae_output_type == "yuv420":
            self._vae.reserve_decode_output(num_latent_frames, latent_height, latent_width)

        # `stretch` keys on position in the list, not on the anchor name: the FIRST keyframe given is
        # the geometry anchor and is stretched to the canvas, and any later one is cover-cropped to
        # follow it. So a lone `last_image` is stretched. That is the reference's behaviour and it looks
        # like a bug until you see the `last`-only case pass.
        keyframes = [prepare_keyframe_image(k, height, width, stretch=(i == 0)) for i, k in enumerate(sources)]
        flavor = "t2va" if not keyframes else ("fl2va" if image is not None else "fl2va_last_frame")
        self._log(
            f"{flavor} {width}x{height}, {num_frames} frames ({num_frames / MINIMAX_H3_FPS:.2f} s), "
            f"{num_latent_frames} latent frames, {num_audio_latents} audio latents, "
            f"{num_inference_steps} steps, anchors={keyframe_anchors or '()'}"
        )

        # Both schedules. Built here rather than after the layout because the keyframe step below needs
        # `scale_noise`, which takes its `t` at face value and works before `set_timesteps` -- but they
        # are set up fully so there is only one place that decides the schedule.
        scheduler, audio_scheduler = self._build_schedulers(num_inference_steps)

        # A low-res first stage runs on a frame job only when the request names it (`LOWRES_DEFAULTS` are text cells).
        forwards = scheduler.num_inference_steps
        lowres = (not keyframes or LOWRES_STEPS_ENV in os.environ) and self._lowres_stage(
            forwards, num_latent_frames, latent_height, latent_width
        )

        # 2. Text (plus the vision block, for fl2va). A request that sends its prompt as text alone
        # (`policy.PROMPT_KEYFRAMES_ENV`, `policy.PROMPT_TEXT_ONLY`) encodes, and reuses, the text request's prompt.
        job = (
            os.environ,
            self._lowres_weights(),
            keyframe_anchors,
            (int(os.environ.get(LOWRES_STEPS_ENV, 0)), forwards, refine_steps(os.environ)),
            (width, height),
            num_latent_frames,
        )
        text_only = bool(keyframes) and not prompt_keyframes(*job)
        keep_color = refine_color(*job)
        if text_only:
            self._log("text-only prompt: the keyframes condition the clip through their VAE rows alone")
        # All noise for the request, off one generator, in the reference's draw order: conditioning
        # first, then video, then audio. The reference spreads these across two blocks -- the keyframe
        # VAE encoder draws the conditioning noise and `prepare_latents` draws the rest -- but the
        # observable contract is the order of the draws off one generator, and keeping them in one
        # function is what makes that order testable without a mesh.
        # It hangs on the seed and the request's shape alone: a host thread draws it, and after it the rows a
        # low-res first stage starts from, while the device encodes the prompt.
        request_noise, lowres_noise = self._draw_request_noise_beside(
            seed,
            ((1, latent_height, latent_width),) * len(keyframes),
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            lowres,
        )
        with self._track_cache_misses(on_event, "encoder"):
            prompt_embeds, text_token_tags = self._encode_request_prompt(
                "t2va" if text_only else flavor, prompt, [] if text_only else keyframes
            )
        condition_noise, video_rows, audio_rows = request_noise.result()
        if condition_noise is not None:
            # A held start image reuses its first block's noise: no extra draw, so the seed's video and audio
            # latents are the ones it draws without the hold.
            condition_noise = hold_first_keyframe(condition_noise, keyframe_anchors)

        # 3. Keyframe VAE encode, then noise-augment to t = 0.999. The reference's `vae_encoder` block,
        # in the reference's position: before `prepare_layout`, and before the DiT exists, so the
        # encoder gets its residency window uncontended.
        condition_rows = lowres_condition_rows = None
        if keyframes:
            # Every keyframe tile is exactly `tile_size` square: `split_tiles` returns `[tile_size] * n`
            # lengths unless one tile already covers the axis, and at 1344x768 neither does. So one
            # `(1, 256, 256)` encoder serves all 28 tiles, which is one wave on a 32-device mesh.
            with self._track_cache_misses(on_event, "vae_encode"):
                # A low-res first stage's forwards see the canvas frames shrunk to their own size and encoded
                # there, under the low frequencies of the same conditioning noise: no further draw.
                small = []
                if isinstance(lowres, tuple):
                    size = lowres[1:]
                    small = [prepare_keyframe_image(k, size[0] * ratio, size[1] * ratio, True) for k in keyframes]
                # One encode for the canvas keyframes and their low-res copies: the canvas rows come first.
                rows = self._encode_request_keyframes(keyframes + small)
                canvas = len(keyframes) * (latent_height // patch_h) * (latent_width // patch_w)
                condition_rows = hold_first_keyframe(rows[:canvas], keyframe_anchors)
                condition_rows = scheduler.scale_noise(condition_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, condition_noise)
                if small:
                    low_rows = hold_first_keyframe(rows[canvas:], keyframe_anchors)
                    lowres_condition_rows = self._lowres_keyframe_rows(
                        scheduler, low_rows, condition_noise, len(keyframe_anchors), (latent_height, latent_width), size
                    )

        # 4. Layout. One conditioning block of `rows_per_frame` rows per anchor, between text and audio.
        layout = build_packed_sequence(
            text_token_tags,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            self.patch_size,
            keyframe_anchors,
        )

        # 5. Prepend the anchors, as the reference's `prepare_latents` does.
        if condition_rows is not None:
            assert condition_rows.shape[0] == layout.num_condition_video_rows, (
                f"keyframe encode produced {condition_rows.shape[0]} conditioning rows but the layout "
                f"expects {layout.num_condition_video_rows}"
            )
            video_rows = torch.cat([condition_rows, video_rows])

        # 6-7. Denoise and decode, shared with `ref2va`.
        return self._denoise_and_decode(
            layout=layout,
            prompt_embeds=prompt_embeds,
            video_rows=video_rows,
            audio_rows=audio_rows,
            scheduler=scheduler,
            audio_scheduler=audio_scheduler,
            num_inference_steps=num_inference_steps,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            on_event=on_event,
            on_video_frames=on_video_frames,
            on_audio=on_audio,
            keyframe_anchors=keyframe_anchors,
            lowres_condition_rows=lowres_condition_rows,
            lowres_noise=lowres_noise,
            start_picture=keyframes[0] if keyframes else None,
            step_cache_default=self._step_cache_default(
                num_inference_steps, num_latent_frames, keyframe_anchors=keyframe_anchors
            ),
            sampler_noise=MiniMaxH3Scheduler.lcm_noise_generator(seed),
            seed=seed,
            keep_color=keep_color,
        )

    def _draw_request_noise_beside(
        self,
        seed: int,
        condition_latent_shapes: tuple[tuple[int, int, int], ...],
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        lowres,
    ) -> tuple[Future, Future | None]:
        """Start the request's noise on a host thread: `draw_request_latents` off the seed, and, when `lowres` is a
        stage, the rows it starts from, cut from that draw's video rows. The thread ends with the draws."""
        beside = ThreadPoolExecutor(1, "h3_request_noise")
        request_noise = beside.submit(
            draw_request_latents,
            torch.Generator().manual_seed(seed),
            condition_latent_shapes=condition_latent_shapes,
            latent_channels=self.vae_config.latent_channels,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            audio_latent_channels=self.audio_config["latent_channels"],
            patch_size=self.patch_size,
        )
        lowres_noise = None
        if isinstance(lowres, tuple):
            lowres_noise = beside.submit(
                lambda: self._lowres_noise_rows(
                    request_noise.result()[1],
                    num_latent_frames,
                    latent_height,
                    latent_width,
                    self.vae_config.latent_channels,
                    self.patch_size,
                    *lowres[1:],
                )
            )
        beside.shutdown(wait=False)
        return request_noise, lowres_noise

    @torch.no_grad()
    def _call_ref2va(
        self,
        prompt: str,
        *,
        references: Sequence[MiniMaxH3Reference],
        num_frames: int | None,
        aspect_ratio: tuple[int, int],
        height: int | None,
        width: int | None,
        reference_resize_mode: str,
        num_inference_steps: int,
        seed: int,
        on_event: PipelineEventCallback,
        on_video_frames: Callable[[np.ndarray], None] | None = None,
        on_audio: Callable[[torch.Tensor, int], None] | None = None,
    ) -> MiniMaxH3Output:
        """`ref2va`: an ordered list of references in, a video and its soundtrack out.

        The order of operations is the reference's and is not interchangeable. A reference's latent
        geometry is only known **after** it is encoded, and the packed layout is built from that
        geometry, so the VAE encode has to run before the layout -- unlike `fl2va`, where a keyframe's
        geometry is the target's by construction. The conditioning noise is then drawn at those
        resolved shapes, and it is the *first* draw off the request generator, ahead of the video and
        audio noise. When every picture is anchored its shapes are known beforehand and the draw runs on a
        host thread beside the prompt encode; a free picture or a video draws here, after the encode.
        """
        if reference_resize_mode != MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE:
            raise ValueError(
                f"served ref2va resize mode is {MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE!r}, "
                f"got {reference_resize_mode!r}"
            )
        # 1. Setup. The canvas comes from the request, never from a reference: references do not bind
        # the generated geometry, which is the property that makes them cost extra rows rather than
        # change the output shape.
        if height is not None:
            height, width = self._resolve_explicit_canvas(height, width)
        else:
            height, width = resolve_canvas_size(*aspect_ratio)
        ratio = self.vae_config.spatial_compression_ratio

        prepare_start = time.perf_counter()
        prepared, num_frames = prepare_references(
            references,
            num_frames,
            self.audio_sampling_rate,
            reference_resize_mode=reference_resize_mode,
            target_height=height,
            target_width=width,
        )
        prepare_seconds = time.perf_counter() - prepare_start
        latent_height, latent_width = height // ratio, width // ratio
        num_audio_latents = audio_latent_num_frames(num_frames)
        num_latent_frames = video_latent_num_frames(num_frames)
        kinds = "+".join(reference.kind + ("(+audio)" if reference.has_audio else "") for reference in prepared)
        self._log(
            f"ref2va {width}x{height}, {num_frames} frames ({num_frames / MINIMAX_H3_FPS:.2f} s), "
            f"{num_latent_frames} latent frames, {num_audio_latents} audio latents, "
            f"{num_inference_steps} steps, reference_resize_mode={reference_resize_mode}, "
            f"references=[{kinds}]"
        )
        self._log(f"ref2va: reference prepare {prepare_seconds:.2f} s")

        scheduler, audio_scheduler = self._build_schedulers(num_inference_steps)

        # A low-res first stage the request's keys ask for runs on a request with a soundtrack, which has no size,
        # whose other references are anchored pictures: the stage sees those shrunk to its own size as a frame job's
        # are. A request of free pictures alone runs it where its own key is set too: a free picture has a grid of its
        # own, so the stage sees it as the full size does. Any other request runs its one pass.
        voiced = any(reference.kind == "audio" for reference in prepared) and all(
            reference.kind == "audio" or reference.anchor for reference in prepared
        )
        free = os.environ.get(LOWRES_FREE_PICTURES_ENV) == "1" and all(
            reference.kind == "image" and not reference.anchor for reference in prepared
        )
        lowres = (
            self._lowres_keyed()
            and (voiced or free)
            and self._lowres_stage(scheduler.num_inference_steps, num_latent_frames, latent_height, latent_width)
        )

        # The request's noise hangs on the seed and the shapes alone. An anchored picture is prepared onto the target
        # canvas, so its latent shape is known before the encode and the draws start now, beside the prompt encode; a
        # free picture or video reference has its shape from the encode and its draw waits for it (the check below).
        visual = [reference for reference in prepared if reference.kind != "audio"]
        guessed = ((1, latent_height, latent_width),) * len(visual) if all(r.anchor for r in visual) else None
        request_noise = lowres_noise = None
        if guessed is not None:
            request_noise, lowres_noise = self._draw_request_noise_beside(
                seed, guessed, num_latent_frames, latent_height, latent_width, num_audio_latents, lowres
            )

        # 2. Text, plus one vision block per image reference and one per merged frame pair of a video.
        with self._track_cache_misses(on_event, "encoder"):
            shown = prompt_references(os.environ, prepared)
            if len(shown) < len(prepared):
                self._log("text-only anchored pictures: they condition the clip through their VAE rows alone")
            prompt_embeds, text_token_tags = self._encode_request_prompt("ref2va", prompt, [], shown)

        small = {}
        if isinstance(lowres, tuple):
            low_height, low_width = lowres[1] * ratio, lowres[2] * ratio
            small = {
                index: replace(reference, image=prepare_keyframe_image(reference.image, low_height, low_width, True))
                for index, reference in enumerate(prepared)
                if reference.anchor
            }

        # 3. Reference VAE encode.
        has_visual = any(reference.kind != "audio" for reference in prepared)
        has_video = any(reference.kind == "video" for reference in prepared)
        has_audio = any(reference.has_audio for reference in prepared)
        vae = self._vae if has_visual else None

        encode_start = time.perf_counter()
        with (
            self._track_cache_misses(on_event, "vae_encode"),
            self.vae_ccl_manager.transient_ping_pong_buffers(),
            self._audio_ccl_transient(),
        ):
            # One encode for the references and the low-res copies: the copies' rows come last.
            condition_rows, audio_condition_rows = encode_references(
                [*prepared, *small.values()],
                encode_clip=None,
                encode_video=(lambda pixels: vae.encode(pixels)) if has_video else None,
                # Loaded only for a soundtrack whose rows are not kept.
                encode_audio=(lambda waveform: self._prepare_audio_encoder()(waveform)[0]) if has_audio else None,
                latents_mean=self.vae_config.latents_mean,
                latents_std=self.vae_config.latents_std,
                audio_latents_mean=self.audio_config["latents_mean"],
                audio_latents_std=self.audio_config["latents_std"],
                patch_size=self.patch_size,
                audio_latent_channels=self.audio_config["latent_channels"],
                raw_pixels=True,
                encode_clips=vae.encode_clips if has_visual else None,
                kept=self._reference_rows,
                audio_pad_to_max_duration=self._reference_audio_pad_to_max_duration,
            )
        self._log(f"ref2va: reference encode {time.perf_counter() - encode_start:.2f} s")

        # 4. All the noise for the request, off one generator, in the reference's draw order:
        # conditioning first (one draw per VISUAL reference, at its own resolved shape), then video,
        # then audio. A free reference's shape is known only after the encode, so its draw waits for it.
        shapes = reference_condition_shapes(prepared)
        if request_noise is not None and shapes == guessed:
            condition_noise, video_rows, audio_rows = request_noise.result()
        else:
            lowres_noise = None
            condition_noise, video_rows, audio_rows = draw_request_latents(
                torch.Generator().manual_seed(seed),
                condition_latent_shapes=shapes,
                latent_channels=self.vae_config.latent_channels,
                num_latent_frames=num_latent_frames,
                latent_height=latent_height,
                latent_width=latent_width,
                num_audio_latents=num_audio_latents,
                audio_latent_channels=self.audio_config["latent_channels"],
                patch_size=self.patch_size,
            )

        # 5. Noise-augment the VISUAL condition rows to t = 0.999. The audio rows are left clean and
        # run at a literal t = 1.0 for every step -- see `references.py`.
        lowres_condition_rows = None
        if small:
            canvas = sum(reference.num_video_rows for reference in prepared)
            condition_rows, low_rows = condition_rows[:canvas], condition_rows[canvas:]
            lowres_condition_rows = self._lowres_keyframe_rows(
                scheduler, low_rows, condition_noise, len(small), (latent_height, latent_width), lowres[1:]
            )
        if condition_rows is not None:
            condition_rows = scheduler.scale_noise(condition_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, condition_noise)
        if isinstance(lowres, tuple) and not small:
            lowres_condition_rows = condition_rows

        # 6. Layout, from the geometry the encode resolved.
        layout = build_ref2va_packed_sequence(
            text_token_tags,
            prepared,
            num_latent_frames,
            latent_height,
            latent_width,
            num_audio_latents,
            self.patch_size,
        )
        if condition_rows is not None:
            assert condition_rows.shape[0] == layout.num_condition_video_rows, (
                f"reference encode produced {condition_rows.shape[0]} video condition rows but the layout "
                f"expects {layout.num_condition_video_rows}"
            )
            video_rows = torch.cat([condition_rows, video_rows])
        if audio_condition_rows is not None:
            assert audio_condition_rows.shape[0] == layout.num_condition_audio_rows, (
                f"reference encode produced {audio_condition_rows.shape[0]} audio condition rows but the "
                f"layout expects {layout.num_condition_audio_rows}"
            )
            audio_rows = torch.cat([audio_condition_rows, audio_rows])

        # The typed conditioning region, in packed order. Derived from the same reference walk as the
        # layout, so the two cannot disagree about where a block starts.
        condition_spec = [
            (modality, block.shape[0])
            for block, modality in split_condition_blocks(prepared, condition_rows, audio_condition_rows)
        ]
        reference_kinds = [reference.job_kind for reference in prepared]
        lowres_job = None
        if isinstance(lowres, tuple):
            # The stage's own layout and block list: the soundtrack and free pictures as they are, the
            # anchored pictures at its size.
            lowres_references = [small.get(index, reference) for index, reference in enumerate(prepared)]
            lowres_blocks = split_condition_blocks(lowres_references, lowres_condition_rows, audio_condition_rows)
            lowres_job = (
                build_ref2va_packed_sequence(
                    text_token_tags,
                    lowres_references,
                    num_latent_frames,
                    *lowres[1:],
                    num_audio_latents,
                    self.patch_size,
                ),
                {
                    "condition_spec": [(modality, block.shape[0]) for block, modality in lowres_blocks],
                    "reference_kinds": reference_kinds,
                },
            )

        return self._denoise_and_decode(
            layout=layout,
            prompt_embeds=prompt_embeds,
            video_rows=video_rows,
            audio_rows=audio_rows,
            scheduler=scheduler,
            audio_scheduler=audio_scheduler,
            num_inference_steps=num_inference_steps,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            on_event=on_event,
            condition_spec=condition_spec,
            reference_kinds=reference_kinds,
            on_video_frames=on_video_frames,
            on_audio=on_audio,
            lowres_condition_rows=lowres_condition_rows,
            lowres_job=lowres_job,
            lowres_noise=lowres_noise,
            sampler_noise=MiniMaxH3Scheduler.lcm_noise_generator(seed),
            seed=seed,
        )

    def _build_schedulers(self, num_inference_steps: int) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        """The video and audio schedules for one request."""
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
        if self._pdd is not None:
            # PDD: the node sigmas of the fine grid (top at grid_max_t, not 1), per modality shift.
            contract = self._pdd["contract"]
            listed = pdd_step_nodes(self._lowres_weights(), num_inference_steps - 1)
            indices = list(listed) if listed else comfy_h3.pdd_step_indices(contract, num_inference_steps - 1)
            weights = {}
            for modality, sched in (("video", scheduler), ("audio", audio_scheduler)):
                nodes, weights[modality] = comfy_h3.pdd_plan(contract, indices, self._pdd["shifts"][modality])
                sched.set_timesteps(sigmas=nodes.to(torch.float32))
            self._pdd_active = ({"video": indices, "audio": indices}, weights)
            return scheduler, audio_scheduler
        scheduler.set_timesteps(num_inference_steps)
        audio_scheduler.set_timesteps(num_inference_steps)
        return scheduler, audio_scheduler

    def _step_endpoints(
        self, scheduler: MiniMaxH3Scheduler, audio_scheduler: MiniMaxH3Scheduler
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Each step's video and audio endpoint `r` for two-time conditioning; None for single-time."""
        return None

    def _timestep_rows(
        self, timestep: torch.Tensor, endpoint: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        return timestep.reshape(-1, 1), None if endpoint is None else endpoint.reshape(-1, 1)

    def _tile_layout(self) -> bool:
        """Whether a full-grid stage lays its rows out in VSA's 4x4x4 tiles though VSA is off."""
        return False

    def _tile_warm(self, geometry) -> bool:
        """Whether the programs of the routing `_tile_stage` binds for this geometry are compiled at its rung."""
        return True

    def _tile_stage(self, transformer, geometry, traced: bool) -> None:
        """Called once per denoising stage, before its forwards, with its tile geometry (None: the packed order)."""

    def _before_denoise(self, rung: int, canvas: tuple[int, int] | None, steps: int) -> None:
        """Per-stage state a subclass keeps for `_before_step`: the request's rung, its latent canvas (None on a
        low-res stage) and its number of forwards; nothing by default."""

    def _before_step(self, transformer: MiniMaxH3Transformer3DModel, step: int) -> None:
        """Per-step model state a subclass swaps in ahead of forward `step`: here the request's SDPA fidelity."""
        fidelity = math_fidelity_from_env(REQUEST_SDPA_FIDELITY_ENV)
        if fidelity is not None and self.dynamic_length:
            raise ValueError(
                f"{REQUEST_SDPA_FIDELITY_ENV} needs MINIMAX_H3_DYNAMIC_LENGTH=0: dynamic length keeps the built one"
            )
        transformer.set_sdpa_matmul_fidelity(fidelity)

    def _refine_schedulers(self) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler] | None:
        """The video and audio schedules of the refine pass `MINIMAX_H3_REFINE_STEPS` asks for, None without one.
        The audio grid is the video one with the video shift taken out and the audio shift put in, as ComfyUI's
        MiniMaxH3SigmaShift pairs them. A file with PDD heads steps through its own nodes (`_pdd_refine_nodes`),
        the only sigmas its heads have. Raises for what the pass has no form for: step endpoints, and a step
        cache `MINIMAX_H3_STEP_CACHE` forces, which its forwards would run under."""
        steps = refine_steps(os.environ)
        if steps == 0:
            return None
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
        sigmas = refine_sigmas(steps, refine_denoise(os.environ))
        if self._pdd is not None:
            nodes = self._pdd_refine_nodes()
            for modality, sched in (("video", scheduler), ("audio", audio_scheduler)):
                node_sigmas, _ = comfy_h3.pdd_plan(self._pdd["contract"], nodes, self._pdd["shifts"][modality])
                sched.set_timesteps(sigmas=node_sigmas.to(torch.float32))
        else:
            scheduler.set_timesteps(sigmas=sigmas)
            audio_scheduler.set_timesteps(sigmas=shift_sigmas(sigmas, self.audio_shift / self.video_shift))
        if self._step_endpoints(scheduler, audio_scheduler) is not None:
            raise ValueError(f"{REFINE_STEPS_ENV}: no refine pass for a file with step endpoints")
        if _step_cache_threshold() != 0.0:
            raise ValueError(
                f"{REFINE_STEPS_ENV}: the refine pass runs without the step cache: unset {_STEP_CACHE_ENV}"
            )
        return scheduler, audio_scheduler

    def _pdd_refine_nodes(self) -> list[int]:
        """The fine-grid nodes the refine pass of a file with PDD heads steps through: the node nearest each video
        sigma of the pass's grid, down to the clean end. Raises when two of its forwards would start on one node."""
        contract = self._pdd["contract"]
        grid = int(contract["pdd_steps"])
        node_sigmas, _ = comfy_h3.pdd_plan(contract, list(range(grid)), self._pdd["shifts"]["video"])
        sigmas = refine_sigmas(refine_steps(os.environ), refine_denoise(os.environ))[:-1]
        nodes = (node_sigmas[None, :] - sigmas[:, None]).abs().argmin(dim=1).tolist()
        if len(set(nodes)) != len(nodes):
            raise ValueError(
                f"{REFINE_STEPS_ENV}: two refine forwards start on one node of the file's {grid}-interval PDD grid"
                f" ({nodes}): ask for fewer"
            )
        return [*nodes, grid]

    def _check_fast_sound(self, num_inference_steps: int) -> None:
        """Raises for a bad `MINIMAX_H3_FAST_SOUND`, and for `grid4` and `even4` where the sound's levels are not
        free: under the LCM sampler, and on a file with step endpoints, PDD heads or a grid of its own."""
        asked = fast_sound(os.environ)
        if asked in (None, "last") or self._warming:
            return
        if os.environ.get(SAMPLER_ENV) == "lcm":
            raise ValueError(f"{FAST_SOUND_ENV}={asked} has no form for the LCM sampler: use the Euler sampler")
        plain = MiniMaxH3Scheduler(shift=self.audio_shift)
        plain.set_timesteps(num_inference_steps)
        schedulers = None if self._pdd is not None else self._build_schedulers(num_inference_steps)
        if (
            schedulers is None
            or self._step_endpoints(*schedulers) is not None
            or not torch.equal(schedulers[1].sigmas, plain.sigmas)
        ):
            raise ValueError(
                f"{FAST_SOUND_ENV}={asked} has no form for a file with step endpoints, PDD heads or a grid of its own "
                "(HyperFlow, Flash, PDD): unset it"
            )

    def _fast_sound(self, layout: MiniMaxH3PackedSequence, two_pass: bool) -> str | None:
        """The `policy.fast_sound` of this request, None where it changes nothing; the log line says which. `two_pass`:
        the request runs a low-res first stage and a refine pass."""
        asked = fast_sound(os.environ)
        if asked is None or self._warming:
            return None
        if not two_pass:
            why = "no low-res first stage with a refine pass"
        elif os.environ.get(SAMPLER_ENV) == "lcm":
            why = "the LCM sampler"
        elif asked == "last" and layout.num_condition_audio_rows:
            why = "with a reference soundtrack the refine pass gives the sound already"
        else:
            why = None
        self._log(f"{FAST_SOUND_ENV}={asked}" + (f" changes nothing: {why}" if why else ""))
        return None if why else asked

    def _denoise_and_decode(
        self,
        *,
        layout: MiniMaxH3PackedSequence,
        prompt_embeds: ttnn.Tensor,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        num_inference_steps: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        on_event: PipelineEventCallback,
        condition_spec: Sequence[tuple[str, int]] | None = None,
        reference_kinds: Sequence[str] | None = None,
        on_video_frames: Callable[[np.ndarray], None] | None = None,
        on_audio: Callable[[torch.Tensor, int], None] | None = None,
        step_cache_default: str = "",
        keyframe_anchors: Sequence[str] = (),
        lowres_condition_rows: torch.Tensor | None = None,
        lowres_job: tuple[MiniMaxH3PackedSequence, dict] | None = None,
        lowres_noise: Future | None = None,
        sampler_noise: torch.Generator | None = None,
        seed: int = 0,
        start_picture: Image.Image | None = None,
        keep_color: bool = False,
    ) -> MiniMaxH3Output:
        """The half every task shares: denoise the packed sequence, then decode both modalities.

        Only `ref2va` passes `condition_spec` and `reference_kinds`, and only an image job its `keyframe_anchors`
        (and, for a low-res first stage it asked for, its `lowres_condition_rows`: the frames at that size). A job
        whose stage size is known beforehand passes the stage's `lowres_noise`: its start rows, which a host thread
        cuts from the request's noise.
        A `ref2va` request whose references such a stage can carry passes its `lowres_job` too: the stage's layout
        and the `condition_spec` and `reference_kinds` of its forwards.
        `sampler_noise` is the request's generator for the noise an LCM step draws (ComfyUI seeds its own with
        the seed plus one), apart from the one the starting latents came off. `seed` is the request's, for the
        noise of a refine pass (`MINIMAX_H3_REFINE_STEPS`). `start_picture` is an image job's first keyframe on the
        canvas, for the colour a `ChromaRampTrim` holds its clip at.
        """
        transformer = self._prepare_transformer()
        if self.dynamic_length and self.resident_kv_gather_pair:
            self._bind_kv_gather_pair(transformer)
        dram_probe.report("after transformer load, before denoise")
        vsa_grid = None
        if self.vsa_config is not None or self._tile_layout():
            p_t, p_h, p_w = self.patch_size
            vsa_grid = (num_latent_frames // p_t, latent_height // p_h, latent_width // p_w)
        with self._track_cache_misses(on_event, "denoising"):
            whole_schedule = scheduler
            refine = self._refine_schedulers()
            first_pass = self._first_pass(
                layout,
                scheduler.num_inference_steps,
                num_latent_frames,
                latent_height,
                latent_width,
                lowres_condition_rows,
                lowres_job,
            )
            if refine is not None and (self._warming or isinstance(first_pass, str)):
                # Warm-up runs no refine pass: its forwards are a job's dense ones. Nor does a request whose first
                # pass does not run (`_denoise_lowres` logs why): it is one pass, and no noise is drawn for a second.
                refine = None
            if refine is not None:
                # The pass's noise hangs on the seed alone: a host thread draws it while the passes before it run.
                beside = ThreadPoolExecutor(1, "h3_refine_noise")
                refine_noise = beside.submit(
                    self._refine_noise, seed, num_latent_frames, latent_height, latent_width, num_audio_latents
                )
                beside.shutdown(wait=False)  # the thread ends with the draw
            ratio = self.vae_config.spatial_compression_ratio
            # Never a traced pipeline: a step's noise is a fresh device tensor, and a captured trace leaves it no
            # room. Its cold request runs untraced, but stepping that one on the device would give its seed two clips.
            listed_weights = self._tile_overlap_weights() if reference_kinds is None else None
            recipe = (int(os.environ.get(LOWRES_STEPS_ENV, 0)), scheduler.num_inference_steps, refine_steps(os.environ))
            sound = self._fast_sound(layout, refine is not None and isinstance(first_pass, tuple))
            if sound in ("grid4", "even4"):
                forwards = scheduler.num_inference_steps
                grid = MiniMaxH3Scheduler(shift=self.audio_shift if sound == "grid4" else 1.0)
                grid.set_timesteps(forwards + refine[1].num_inference_steps + 1)
                audio_scheduler = grid.window(0, forwards)
                refine = refine[0], grid.window(forwards, grid.num_inference_steps)
            lcm_on_device = not self.trace_denoise and lcm_device_step(
                os.environ,
                listed_weights,
                keyframe_anchors,
                recipe,
                (latent_width * ratio, latent_height * ratio),
                num_latent_frames,
            )
            video_rows, audio_rows, scheduler, audio_scheduler = self._denoise_lowres(
                transformer,
                layout,
                prompt_embeds,
                video_rows,
                audio_rows,
                scheduler,
                audio_scheduler,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                on_event,
                sampler_noise,
                keyframe_anchors,
                lowres_condition_rows,
                lowres_job,
                lowres_noise,
                lcm_on_device,
                stage=first_pass,
            )
            video_rows, audio_rows = self._denoise(
                transformer,
                layout,
                prompt_embeds,
                video_rows,
                audio_rows,
                scheduler,
                audio_scheduler,
                condition_spec=condition_spec,
                reference_kinds=reference_kinds,
                keyframe_anchors=keyframe_anchors,
                on_event=on_event,
                num_latent_frames=num_latent_frames,
                # the default was checked on the whole schedule, not on the rest a low-res first stage leaves
                step_cache_default=step_cache_default if scheduler is whole_schedule else "",
                sol_first_step=self._sol_first_step(whole_schedule.num_inference_steps - scheduler.num_inference_steps),
                after_lowres=scheduler is not whole_schedule,
                sampler_noise=sampler_noise,
                vsa_grid=vsa_grid,
                keep_prompt=refine is not None,
                canvas=(latent_height, latent_width),
                lcm_on_device=lcm_on_device,
            )
            if refine is not None:
                noise = refine_noise.result()
                if sound in ("grid4", "even4"):
                    noise = noise[0], None
                with event_section(on_event, "refine"):  # a stop asked since the last step acts before the long forward
                    video_rows, audio_rows = self._denoise_refine(
                        transformer,
                        layout,
                        prompt_embeds,
                        video_rows,
                        audio_rows,
                        *refine,
                        seed,
                        num_latent_frames,
                        noise,
                        condition_spec=condition_spec,
                        reference_kinds=reference_kinds,
                        keyframe_anchors=keyframe_anchors,
                        on_event=on_event,
                        vsa_grid=vsa_grid,
                        keep_color=keep_color,
                        own_sound=isinstance(first_pass, tuple)
                        and refine_sound(os.environ)
                        and (
                            bool(layout.num_condition_audio_rows)
                            or sound is not None
                            or refine_sound_listed(os.environ, listed_weights, recipe)
                        ),
                        canvas=(latent_height, latent_width),
                        lcm_on_device=lcm_on_device,
                    )
                ttnn.deallocate(prompt_embeds)

        def decode_audio() -> torch.Tensor:
            with self._track_cache_misses(on_event, "audio"):
                audio = self._decode_audio(
                    self._prepare_audio_decoder(), audio_rows, num_audio_latents, layout.num_condition_audio_rows
                )
            if on_audio is not None:
                on_audio(audio, self.audio_sampling_rate)
            return audio

        # The audio decode is short; ahead of the video VAE, its encode overlaps the video decode instead
        # of following it. Only a coresident pipeline has room for the audio decoder while the transformer
        # is loaded: elsewhere the VAE decoder evicts the transformer first, and the audio waits for that.
        audio = decode_audio() if self.coresident else None
        one_pass = scheduler is whole_schedule and refine is None
        self._set_decode_tile_overlap(
            reference_kinds,
            keyframe_anchors,
            num_latent_frames,
            latent_height,
            latent_width,
            whole_schedule.num_inference_steps if one_pass else None,
        )
        self._vae.decoder.set_matmul_fidelity(self._decoder_fidelity())
        on_frames = self._decode_on_frames(
            on_video_frames,
            reference_kinds,
            keyframe_anchors,
            num_latent_frames,
            latent_height,
            latent_width,
            first_pass if refine is not None else None,
            start_picture,
        )
        with self._track_cache_misses(on_event, "vae"):
            video = self._decode_video(
                self._vae,
                video_rows,
                num_latent_frames,
                latent_height,
                latent_width,
                layout.num_condition_video_rows,
                on_frames=on_frames,
            )
        if audio is None:
            audio = decode_audio()
        dram_probe.report("end of request (after both decodes)")

        self._log(f"program cache misses: {self.last_program_cache_misses}")
        yuv = self.vae_output_type == "yuv420"
        return MiniMaxH3Output(
            video=video,
            audio=audio,
            sampling_rate=self.audio_sampling_rate,
            num_frames=video.shape[0] if yuv else video.shape[2],
            video_format="yuv420" if yuv else "rgb_float",
        )

    @staticmethod
    def _warmup_image(size: int = 512) -> Image.Image:
        y, x = np.mgrid[0:size, 0:size].astype(np.uint8)
        return Image.fromarray(np.stack([x, y, x ^ y], axis=-1), "RGB")

    def _warmup_audio(self, seconds: float = 1.0) -> tuple[torch.Tensor, int]:
        rate = self.audio_sampling_rate
        return torch.zeros(MINIMAX_H3_AUDIO_CHANNELS, int(seconds * rate), dtype=torch.float32), rate

    def _warmup_video(self, num_frames: int, size: int = 256) -> np.ndarray:
        return np.zeros((num_frames, size, size, 3), dtype=np.uint8)

    def _warmup_on_init(self) -> None:
        """Compile and (when tracing) capture every module a served request touches, per task: the
        keyframe encoder for t2va/fl2va, and the image, video and audio encoders for ref2va."""
        height, width = resolve_canvas_size(16, 9)
        num_frames = get_num_frames(5)
        if self.task != "ref2va":
            rung_requests = {
                self.max_sequence_length: dict(
                    image=self._warmup_image(),
                    last_image=self._warmup_image(),
                    num_frames=num_frames,
                    height=height,
                    width=width,
                )
            }
            self.warmup(
                image=self._warmup_image(),
                num_frames=num_frames,
                height=height,
                width=width,
                rung_requests=rung_requests,
            )
            return

        full_frames = get_num_frames(MINIMAX_H3_MAX_DURATION)
        mid_frames = get_num_frames(10)
        waveform, sample_rate = self._warmup_audio(MINIMAX_H3_MAX_DURATION)
        ladder = sorted(self.bucket_ladder, reverse=True)
        video_audio = MiniMaxH3Reference(
            video=self._warmup_video(full_frames),
            fps=float(MINIMAX_H3_FPS),
            audio=waveform,
            sample_rate=sample_rate,
        )
        rung_requests: dict[int, dict] = {}
        if len(ladder) > 1:
            images = [MiniMaxH3Reference(image=self._warmup_image()) for _ in range(MINIMAX_H3_MAX_REFERENCE_IMAGES)]
            rung_requests[ladder[1]] = dict(
                references=images,
                num_frames=num_frames,
                height=height,
                width=width,
            )
        if len(ladder) > 2:
            rung_requests[ladder[2]] = dict(
                references=[MiniMaxH3Reference(video=self._warmup_video(mid_frames), fps=float(MINIMAX_H3_FPS))],
                num_frames=mid_frames,
                height=height,
                width=width,
            )
        # Last: the full-duration request owns the cap (the top rung, or a dynamic cap that lands on a lower rung).
        rung_requests[self.max_sequence_length] = dict(
            references=[MiniMaxH3Reference(image=self._warmup_image()), video_audio],
            num_frames=full_frames,
            height=height,
            width=width,
        )
        self.warmup(
            references=[MiniMaxH3Reference(image=self._warmup_image())],
            num_frames=num_frames,
            height=height,
            width=width,
            rung_requests=rung_requests,
        )

    def warmup(
        self,
        *,
        prompt: str = "warmup",
        image: Image.Image | None = None,
        last_image: Image.Image | None = None,
        references: Sequence[MiniMaxH3Reference] | None = None,
        num_frames: int | None = 124,
        height: int | None = None,
        width: int | None = None,
        aspect_ratio: tuple[int, int] = (16, 9),
        rung_requests: Mapping[int, dict] | None = None,
        rungs: Sequence[int] | None = None,
    ) -> None:
        """
        Buffer allocation and, when tracing, trace capture. A bucketed pipeline compiles one program set
        per rung, a dynamic-length one warms its single set at the capacity point, the shortest request and
        one point per uncovered class; the legacy unbucketed pipeline has nothing bounded to warm. Both end
        with `lowres_default_requests`, each run as served, and with `warm_split_voice`.

        `rungs` binds only those rungs of the ladder in use (on a traced denoise it then captures their
        traces) and runs nothing else. It is for a host that set its own `bucket_ladder` after the load or
        dropped its buckets on a model switch: the first request at a cold rung compiles the rung's programs
        in its first step, and on a traced denoise it also drops the traces of every other rung. Name every
        rung the host serves in one call, each with its request in `rung_requests`: a rung that is not on the
        ladder, or that has no request there, raises ValueError.

        A reference soundtrack encoder that is kept loaded runs once here on the `ref2va` task. One that is
        not kept, time-sharded or not, gets no warm-up: the first soundtrack after a load pays its first
        forward.
        """
        if not (self.bucket_denoise or self.dynamic_length):
            return
        if rungs is not None and not self.bucket_denoise:
            return  # a dynamic-length pipeline has one program set, warmed at the load
        generation_kwargs = dict(
            image=image,
            last_image=last_image,
            references=references,
            num_frames=num_frames,
            height=height,
            width=width,
            aspect_ratio=aspect_ratio,
        )
        overrides = dict(rung_requests or {})
        if rungs is not None:
            if off := sorted(set(rungs) - set(self.bucket_ladder)):
                raise ValueError(f"warmup(rungs=...): {off} not on bucket_ladder {tuple(self.bucket_ladder)}")
            if missing := sorted(set(rungs) - set(overrides)):
                raise ValueError(f"warmup(rungs=...): no rung_requests entry for {missing}")
        # Warmup generations decode audio untraced so every program is compiled before any trace
        # is captured; `_capture_audio` is the only place audio traces are taken. A `rungs` call comes on a
        # live host, where an untraced decode releases that length's kept audio trace: there audio decodes as served.
        trace_audio = self.trace_audio
        self._warming_audio_trace = trace_audio
        self.trace_audio = trace_audio and rungs is not None
        self._log_generation = False
        self._warming = True
        try:
            if self._audio_encoder_kept and self.task == "ref2va":
                # A kept reference-audio encoder runs once here, at the one padded length every soundtrack is encoded
                # at and before any capture: else the first soundtrack after a load pays its first forward.
                with self._audio_ccl_transient():
                    silence = pad_waveform_to_max_duration(torch.zeros(MINIMAX_H3_AUDIO_CHANNELS, 1))
                    self._prepare_audio_encoder()(silence[:, None])
            # The ladder walk goes before the rest: it is the only stage that can run out of DRAM (each rung's
            # forced request binds the DiT's buffers and compiles its own decodes on the way), and on a
            # memory-tight mesh an OOM should surface minutes after launch, not after the compile-only
            # warms below have run for half an hour. Those only compile programs and cache a few MB of
            # filter constants, so the DRAM picture at each rung is the same either way.
            if self.dynamic_length:
                fitted = self._warm_denoise_envelope(prompt, generation_kwargs, overrides)
            else:
                fitted = self._warm_denoise_buckets(prompt, generation_kwargs, overrides, rungs)
            if rungs is not None:
                self._capture_denoise(prompt, fitted, overrides)
                return
            # Diagnostic mode (MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1): skip the decode length/canvas warms
            # (the audio length warm has hung on this mesh). An audio capture needs the eager warm of every
            # length it captures (it prepares the trace's CCL buffers), so with audio traced that warm stays.
            skip_decode_warm = _skip_decode_warm()
            # TT_DIT_WARM_BUILD_ONLY=1: these two only compile programs, so they build and cache them
            # without running them on the device (a failure reruns that stage eagerly). The forced
            # generations above stay eager: they read device values on the host.
            if not skip_decode_warm and self.vae_output_type == "yuv420":
                cache.warm_stage(self._warm_vae_decode, self._warm_vae_decode, name="vae decode")
            if not skip_decode_warm or trace_audio:
                cache.warm_stage(self._warm_audio_decode, self._warm_audio_decode, name="audio decode")
            self._warm_prompt_encoder()
            # Every program is compiled by now; traces are captured last.
            self._capture_traces(prompt, fitted, overrides, trace_audio)
        finally:
            self.trace_audio = trace_audio
            self._warming_audio_trace = False
            self._log_generation = True
            self._warming = False
        for request in self.lowres_default_requests():
            self(prompt, **request)
        self.warm_split_voice()

    def warm_split_voice(self) -> None:
        """Run one 10 s 16:9 clip of a voice job on the split recipe, as served under the request keys
        `MINIMAX_H3_WARMUP_SPLIT_VOICE` holds; nothing without that key or on another task, whatever the key holds.

        The clip compiles that job's low-res forwards, its upscale and its encodes of the voice and the two anchored
        pictures, which no other warm-up request runs, on the rungs of the ladder in use: a host that sets its own
        `bucket_ladder` after the load calls this after that. The stand-in voice is as long as the clip, which puts
        the clip on the rungs of a served job with a longer prompt and a shorter voice.
        """
        value = os.environ.get(WARMUP_SPLIT_VOICE_ENV, "")
        if self.task != "ref2va" or not value.split():
            return
        try:
            keys = dict(item.split("=", 1) for item in value.split())
            if "" in keys:  # `=3`: os.environ would refuse it without naming this key
                raise KeyError
            forwards = int(keys[LOWRES_STEPS_ENV])
        except (KeyError, ValueError):
            raise ValueError(
                f"{WARMUP_SPLIT_VOICE_ENV} is KEY=VALUE items, {LOWRES_STEPS_ENV}=<forwards> among them, got {value!r}"
            ) from None
        duration = 10
        height, width = resolve_canvas_size(16, 9)
        voice, sample_rate = self._warmup_audio(duration)
        last = self._warmup_image().transpose(Image.Transpose.FLIP_LEFT_RIGHT)  # a second picture: one encode of two
        references = [
            MiniMaxH3Reference(audio=voice, sample_rate=sample_rate),
            MiniMaxH3Reference(image=self._warmup_image(), anchor="first"),
            MiniMaxH3Reference(image=last, anchor="last"),
        ]
        before = {key: os.environ[key] for key in keys if key in os.environ}
        os.environ.update(keys)
        try:
            self(
                "warmup",
                references=references,
                num_frames=get_num_frames(duration),
                height=height,
                width=width,
                num_inference_steps=forwards + 1,
            )
        finally:
            for key in keys:
                del os.environ[key]
            os.environ.update(before)

    def _warm_denoise_buckets(
        self, prompt: str, generation_kwargs: dict, overrides: Mapping[int, dict], rungs: Sequence[int] | None = None
    ) -> dict[int, dict]:
        """Bind the buffers of each rung, or of `rungs` only. Returns the request that fit each rung."""
        fitted: dict[int, dict] = {}
        shrunk = generation_kwargs
        host = _is_host_rank()
        bind_rungs = sorted(self.bucket_ladder if rungs is None else rungs, reverse=True)
        if host:
            _tqdm_spacer()
        for rung in tqdm.tqdm(
            bind_rungs,
            desc=f"Initializing bucket buffers: {','.join(map(str, bind_rungs))}",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            bucket = self._buckets.get(rung)
            shrink = rung not in overrides
            request = overrides.get(rung, shrunk)
            if bucket is None or not bucket.warm:
                # A rung whose forced request does not fit raises the allocator's "Out of Memory" here,
                # before dispatch: the first unfittable rung ends the warmup.
                request = self._run_forced_fit(rung, prompt, request, shrink=shrink)
                if request is None:
                    continue
                if shrink:
                    shrunk = request
            fitted[rung] = request
            table = self._table_key_request(rung, request)
            if table is not None and not self._buckets[rung].warm_table:
                self._run_forced_fit(rung, prompt, table, shrink=True)
        return fitted

    def _warm_denoise_envelope(
        self, prompt: str, generation_kwargs: dict, overrides: Mapping[int, dict]
    ) -> dict[int, dict]:
        """Dynamic-length warm-up: one two-step generation at the capacity, one at the shortest request, one
        per remaining class. Returns the request that fit the capacity point."""
        cap = self.max_sequence_length
        request = self._run_forced_fit(cap, prompt, overrides.get(cap, generation_kwargs), shrink=cap not in overrides)
        fitted = {cap: request} if request is not None else {}
        dram_probe.report(f"after the capacity warm-up point, padded length {cap}")
        # The shortest served request: the smallest canvas at the shortest duration, without keyframes.
        height, width = resolve_canvas_size(1, 1)
        short = dict(
            generation_kwargs,
            image=None,
            last_image=None,
            num_frames=get_num_frames(MINIMAX_H3_DURATIONS_S[0]),
            height=height,
            width=width,
            aspect_ratio=(1, 1),
        )
        self._run_forced(None, prompt, short)
        warmed = [cap, self.last_seq_len.padded]
        for pad_to in uncovered_class_lengths(warmed, self.sp_factor):
            self._run_forced(pad_to, prompt, short)
            warmed.append(pad_to)
        self._host_log(
            f"dynamic-length denoise warmed at padded lengths {sorted(warmed)}: "
            f"{self.mesh_device.num_program_cache_entries()} programs cached"
        )
        return fitted

    def _capture_traces(
        self, prompt: str, fitted: Mapping[int, dict], overrides: Mapping[int, dict], trace_audio: bool
    ) -> None:
        """Capture every trace a served request replays, after all programs are compiled."""
        self._capture_denoise(prompt, fitted, overrides)
        self._capture_audio(trace_audio)

    def _capture_denoise(self, prompt: str, fitted: Mapping[int, dict], overrides: Mapping[int, dict]) -> None:
        """Capture each fitted rung's denoise trace by replaying the request that fit it."""
        if not self.trace_denoise:
            return
        capture_rungs = sorted(fitted, reverse=True)
        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        for rung in tqdm.tqdm(
            capture_rungs,
            desc=f"Capturing bucket traces: {','.join(map(str, capture_rungs))}",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            if not self._rung_captured(rung):
                self._run_forced_fit(rung, prompt, fitted[rung], shrink=rung not in overrides)

    def _run_forced(self, rung: int | None, prompt: str, generation_kwargs: dict) -> None:
        """One short generation padded to `rung` regardless of its natural length -- warmup's ladder walk or
        the dynamic-length capacity point; `None` pads naturally."""
        if self.bucket_denoise:
            self._force_bucket = rung
        else:
            self._force_pad_to = rung
        # With Sol-Attn on, run a second step (three schedule points), which `_is_sol_dense_step` makes a sparse one:
        # a sparse step must run untraced, and then be captured, here, because `block_stack` captures a new trace key
        # without a prep run.
        steps = 2 if self._requested_sol_schedule() is None else 3
        try:
            self(prompt, num_inference_steps=steps, **generation_kwargs)
        finally:
            self._force_bucket = self._force_pad_to = None

    def _run_forced_fit(self, rung: int, prompt: str, generation_kwargs: dict, *, shrink: bool) -> dict | None:
        """`_run_forced`; with `shrink`, halve `num_frames` until the request fits `rung`. Returns the
        kwargs that ran, or None when even the shortest video does not fit.
        """
        kwargs = dict(generation_kwargs)
        while True:
            try:
                self._run_forced(rung, prompt, kwargs)
                return kwargs
            except ValueError as error:
                if not shrink or "smaller than the packed length" not in str(error):
                    raise
                frames = kwargs.get("num_frames") or 124
                if frames <= 5:
                    return None
                kwargs["num_frames"] = max(5, frames // 2)

    def _filler_prompt(self, num_tokens: int) -> str:
        """A prompt of exactly `num_tokens` tokens: only length keys the encoder's programs, so any
        single-token word repeated works."""
        return " village" * num_tokens

    def _warm_prompt_encoder(self) -> None:
        """Compile every prompt-encoding program the pipeline's task can reach."""
        if self.task == "ref2va":
            self._warm_ref2va_prompt_encoder_envelope()
        else:
            self._warm_prompt_encoder_envelope()

    def _warm_prompt_encoder_envelope(self) -> None:
        """Compile every prompt-encoding program a served t2va/fl2va request can reach, strictly
        before trace capture (a replay can overwrite a program compiled after capture).
        """
        if self.sp_factor <= 1:
            return

        caps = self.arena_caps
        alignment = self.sp_factor * ttnn.TILE_SIZE

        def align_up(value: int) -> int:
            return ((value + alignment - 1) // alignment) * alignment

        warm_image = Image.new("RGB", (64, 64), (127, 127, 127))
        before = self.mesh_device.num_program_cache_entries()
        tower_sizes = set()

        def keyframes_of(n_keyframes: int, canvas: tuple[int, int] | None) -> list[Image.Image]:
            if canvas is None:
                return []
            height, width = canvas
            return [prepare_keyframe_image(warm_image, height, width, stretch=(i == 0)) for i in range(n_keyframes)]

        # One unit per vision layout, text-only first: the layout, its rows in the prompt and its text budget.
        units = []
        for n_keyframes, canvas in served_envelope(self.task, patch_alignment=alignment):
            vision_len = 0
            if canvas is not None:
                probe = self._filler_prompt(1)
                probe_ids, _tags, _type_ids, pixel_values, _grid = self._build_presentation(
                    probe, keyframes_of(n_keyframes, canvas)
                )
                tower_sizes.add(align_up(pixel_values.shape[0]))
                probe_tokens = len(self.tokenizer(probe, add_special_tokens=False)["input_ids"])
                vision_len = probe_ids.shape[1] - probe_tokens
            units.append((n_keyframes, canvas, vision_len, min(MINIMAX_H3_MAX_TEXT_TOKENS, caps.prompt - vision_len)))
        spans = [(align_up(vision_len + 1), align_up(vision_len + budget)) for *_, vision_len, budget in units]

        reduced = self._reduced_prompt_warm
        if reduced:
            lengths = None
            if self.encoder_dynamic_length:
                rows = dynamic_length_warm_rows(max(last for _, last in spans) // self.sp_factor)
                lengths = [n * self.sp_factor for n in rows]
            walk = prompt_warm_walk(spans, alignment, lengths=lengths)
        else:
            walk = [
                (unit, bucket)
                for unit, (first, last) in enumerate(spans)
                for bucket in range(first, last + 1, alignment)
            ]

        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        self._warm_encoder_layers = _PROMPT_WARM_LAYERS if reduced else None
        try:
            for unit, bucket in tqdm.tqdm(
                walk,
                desc="Warming prompt encoder lengths and layouts",
                disable=not host,
                file=sys.stderr,
                bar_format=_TQDM_BAR_FORMAT,
            ):
                n_keyframes, canvas, vision_len, budget = units[unit]
                prompt = self._filler_prompt(min(bucket - vision_len, budget))
                landed = align_up(vision_len + len(self.tokenizer(prompt, add_special_tokens=False)["input_ids"]))
                assert (
                    landed == bucket
                ), f"filler landed on {landed}, expected bucket {bucket} (vision_len {vision_len})"
                embeds, _ = self.encode_prompt(prompt, keyframes=keyframes_of(n_keyframes, canvas))
                spec = embeds.spec
                ttnn.deallocate(embeds)
        finally:
            self._warm_encoder_layers = None

        self._warm_prompt_pad(spec, range(alignment, caps.prompt, alignment))
        # The `dynamic_length` encoder's merge is keyed on the tower size alone.
        merge_lengths = range(alignment, align_up(caps.prompt) + 1, alignment)
        if reduced and self.encoder_dynamic_length:
            merge_lengths = merge_lengths[-1:]
        self._warm_vision_merge(merge_lengths, sorted(tower_sizes))
        self._host_log(
            f"prompt encoder envelope warmed in {len(walk)} encodes: "
            f"+{self.mesh_device.num_program_cache_entries() - before} programs"
        )

    def _warm_vae_decode(self) -> None:
        """Compile the yuv420 decode at every canvas a request can reach, strictly before trace capture.

        The post-decoder stitch and colour conversion bake the canvas width and height into their
        kernels, and one decoder chunk per canvas reaches all of them. The gather stitch slices each
        tile out of the wave by its slot, one program per slot, and the slots are shared by every
        canvas: the first canvas whose chunks fill a wave exactly decodes a full wave, which reaches
        every slot.
        """
        config = self.vae_config
        ratio = config.spatial_compression_ratio
        chunk_latents = self._vae.decode_unit_shape()[0]
        wave_size = self.mesh_device.get_num_devices()
        canvases = decodable_canvases()

        def tiles_per_chunk(height: int, width: int) -> int:
            (_, y_lengths, _), (_, x_lengths, _) = self._vae.decode_tile_grid(height // ratio, width // ratio)
            return len(y_lengths) * len(x_lengths)

        # A chunk wider than the wave asserts in the gather stitch (the 33-tile 4:1 and 1:4 canvases
        # on 4x8); those stay unwarmed until the stitch splits a chunk across waves.
        canvases = [canvas for canvas in canvases if tiles_per_chunk(*canvas) <= wave_size]
        tiles = [tiles_per_chunk(*canvas) for canvas in canvases]
        full = max(count for count in tiles if wave_size % count == 0)
        full_canvas = canvases[tiles.index(full)]

        before = self.mesh_device.num_program_cache_entries()
        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        for canvas in tqdm.tqdm(
            canvases,
            desc="Warming VAE decode canvases",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            height, width = canvas
            num_latents = chunk_latents
            if canvas == full_canvas:
                num_latents = config.tokens_chunk_size * (wave_size // full + 1) - config.token_drop
            latents = torch.zeros(1, config.latent_channels, num_latents, height // ratio, width // ratio)
            self._warm_decode(latents)
        self._warm_vae_decode_overlap_32()
        self._host_log(f"VAE decode warmed: +{self.mesh_device.num_program_cache_entries() - before} programs")

    def _audio_warm_inputs(self) -> list[torch.Tensor]:
        """One zero latent per served audio length, shared by the compile and capture passes.

        The vocoder's pad-masking slices bake in the T pad, which differs at every length, so each
        length needs its own programs and its own trace.
        """
        channels = self.audio_config["latent_channels"]
        frames = sorted({get_num_frames(duration) for duration in MINIMAX_H3_DURATIONS_S})
        return [torch.zeros(2, channels, audio_latent_num_frames(num_frames)) for num_frames in frames]

    def _audio_ccl_transient(self):
        """Scope that frees the audio VAE's CCL ping-pong pairs on exit, on untraced non-persistent presets.

        The audio decoder gathers through `audio_ccl_manager`, whose cache is keyed by shape and never
        evicts, so the pairs outlive the decoder's own eviction and starve the DiT's top rung. The reference
        audio encoder shares the manager. Traced presets keep the pairs their captures replay.
        """
        if (
            self.audio_ccl_manager is None
            or self.use_persistent_ccl_buffers
            or self.trace_audio
            or getattr(self, "_warming_audio_trace", False)
        ):
            return nullcontext()
        return self.audio_ccl_manager.transient_ping_pong_buffers()

    def _warm_audio_decode(self) -> None:
        """Compile the audio decode at every served length, strictly before trace capture."""
        decoder = self._prepare_audio_decoder()
        before = self.mesh_device.num_program_cache_entries()
        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        for latents in tqdm.tqdm(
            self._audio_warm_inputs(),
            desc="Warming audio decode lengths",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            with self._audio_ccl_transient():
                decoder(latents)
        self._host_log(f"audio decode warmed: +{self.mesh_device.num_program_cache_entries() - before} programs")

    def _capture_audio(self, trace_audio: bool) -> None:
        """Capture the audio decode trace at every served length, keyed on the shape `_decode_audio` serves."""
        if not trace_audio:
            return
        decoder = self._prepare_audio_decoder()
        inputs = self._audio_warm_inputs()
        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        for latents in tqdm.tqdm(
            inputs,
            desc="Capturing audio decode traces",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            decoder(latents, traced=True)
        # A traced call after capture refreshes the trace's input slot with `ttnn.copy` (Tracer._update_input:
        # the decoder hands in a fresh row-major interleaved tensor), a program the untraced warm never builds.
        # Replay each length once so the first served request at any length compiles nothing.
        before = self.mesh_device.num_program_cache_entries()
        for latents in inputs:
            decoder(latents, traced=True)
        replay_added = self.mesh_device.num_program_cache_entries() - before
        self._host_log(f"audio decode traces captured: {len(inputs)}, replay-warmed: +{replay_added} programs")

    def _warm_ref2va_prompt_encoder_envelope(self) -> None:
        """Compile every prompt-encoding program a served ref2va request can reach, strictly before
        trace capture.
        """
        if self.sp_factor <= 1:
            return

        prompt = self._filler_prompt(1)
        before = self.mesh_device.num_program_cache_entries()

        pad_canvas = min(served_canvases(), key=lambda canvas: canvas[0] * canvas[1])
        height, width = min(served_reference_image_sizes(*pad_canvas), key=lambda size: size[0] * size[1])
        image = Image.new("RGB", (width, height), (127, 127, 127))
        references = [MiniMaxH3PreparedReference(kind="image", image=image)]

        # One unit per vision rung, the first few also carrying a presentation rung: the two pads are
        # independent, so this compiles both ladders in max(len) encoder calls.
        extra = len(self.vision_patch_ladder) - len(self.presentation_ladder)
        units = list(zip(self.vision_patch_ladder, self.presentation_ladder + (None,) * extra))

        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        for vision_pad, pad_to in tqdm.tqdm(
            units,
            desc="Warming ref2va prompt encoder",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            unit_before = self.mesh_device.num_program_cache_entries()
            self._force_prompt_pad = pad_to
            self._force_vision_pad = vision_pad
            try:
                embeds, _ = self.encode_prompt(prompt, references=references)
            finally:
                self._force_prompt_pad = None
                self._force_vision_pad = None
            if pad_to is not None:
                assert (
                    embeds.shape[1] == pad_to
                ), f"forced pad landed on {embeds.shape[1]}, expected presentation rung {pad_to}"
            spec = embeds.spec
            ttnn.deallocate(embeds)
            # self._host_log(
            #     f"warmed prompt encoder for vision rung {vision_pad}: "
            #     f"+{self.mesh_device.num_program_cache_entries() - unit_before} programs"
            # )

        self._warm_prompt_pad(spec, self.presentation_ladder)
        self._warm_vision_merge(self.presentation_ladder, self.vision_patch_ladder)
        self._host_log(
            f"ref2va prompt encoder envelope warmed: "
            f"+{self.mesh_device.num_program_cache_entries() - before} programs"
        )

    def _warm_prompt_pad(self, spec: ttnn.TensorSpec, lengths: Sequence[int]) -> None:
        """Compile the transformer's pad of the prompt to its refiner rows at every padded prompt length
        in `lengths`, strictly before trace capture.

        `prepare_static_sources` pads before the token refiner and the pad program is keyed on its
        input length, which the warmup generations do not visit exhaustively. `spec` is a real
        encoder output's, so the warmed programs are the served ones; a length at its refiner rows is
        not padded.
        """
        cap = self.arena_caps.prompt
        for length in lengths:
            target = prompt_refine_rows(length, cap, traced=self.trace_denoise)
            if length >= target:
                continue
            rows = ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, 1, length, spec.shape[-1])),
                spec.dtype,
                spec.layout,
                self.mesh_device,
                spec.memory_config,
            )
            ttnn.deallocate(pad_single(rows, dim=2, back=target - length))
            ttnn.deallocate(rows)

    def _warm_vision_merge(self, seq_lens: Sequence[int], tower_sizes: Sequence[int]) -> None:
        """Compile the text encoder's `merge_vision` for every reachable `(sequence length, tower size)`
        pair, strictly before trace capture.

        Its programs are keyed only on those two shapes, and the prompt-encoder warm units do not visit
        every pair. `tower_sizes` is ascending, in padded patches; a size is reachable at a sequence
        length only if the tokens of the size below it fit.
        """
        encoder = self._prepare_text_encoder()
        tower = self._prepare_vision_tower()
        merge = tower.spatial_merge_size**2
        hidden = encoder.embed_tokens.weight.total_shape[-1]

        def zeros(shape: tuple[int, ...]) -> ttnn.Tensor:
            return ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh_device)

        host = _is_host_rank()
        if host:
            _tqdm_spacer()
        with (
            self.encoder_ccl_manager.transient_ping_pong_buffers(),
            self.vae_ccl_manager.transient_ping_pong_buffers(),
        ):
            self._warm_vision_merge_lengths(seq_lens, tower_sizes, encoder, tower, merge, hidden, zeros, host)

    def _warm_vision_merge_lengths(self, seq_lens, tower_sizes, encoder, tower, merge, hidden, zeros, host) -> None:
        for seq_len in tqdm.tqdm(
            seq_lens,
            desc="Warming vision merge sequence lengths",
            disable=not host,
            file=sys.stderr,
            bar_format=_TQDM_BAR_FORMAT,
        ):
            text = zeros((1, seq_len // self.sp_factor, hidden))
            below = 0
            for size in tower_sizes:
                if below // merge >= seq_len:
                    break
                vision = zeros((size // merge, hidden))
                merged, deepstack = encoder.merge_vision(
                    text, vision, [(0, 1)], [vision] * len(tower.deepstack_visual_indexes)
                )
                for x in (merged, *deepstack, vision):
                    ttnn.deallocate(x)
                below = size
            ttnn.deallocate(text)

    def _rung_captured(self, rung: int) -> bool:
        transformer = self._transformer
        if transformer is None:
            return False
        tracers = type(transformer).block_stack._tracers_keyed.get(transformer, {})
        return any(key[0] == rung and tracer.trace_captured for key, tracer in tracers.items())

    def _timestep_inputs(
        self, levels: tuple[torch.Tensor, torch.Tensor | None]
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The transformer's `timestep` / `endpoint_timestep` host values for one step's per-slot levels."""
        timestep, endpoint = levels
        if self._adaln_t_table is not None:
            # Pruned ComfyUI weights: the AdaLN input is the table's curve at these timesteps.
            curve = comfy_h3.adaln_curve_embedding(self._adaln_t_table, timestep.flatten())
            timestep_value = comfy_h3.pad_curve(curve).reshape(1, 1, -1, comfy_h3.CURVE_PAD)
            return timestep_value, None if endpoint is None else endpoint.reshape(1, 1, -1, 1)
        # `_timestep_rows` is a subclass's hook: HyperFlow Flash hands over its host temb rows instead.
        timestep_rows, endpoint_rows = self._timestep_rows(timestep, endpoint)
        endpoint_value = None if endpoint_rows is None else endpoint_rows.reshape(1, 1, *endpoint_rows.shape)
        return timestep_rows.reshape(1, 1, *timestep_rows.shape), endpoint_value

    def _allocate_adaln_tables(self, transformer: MiniMaxH3Transformer3DModel) -> bool:
        """Allocate `transformer`'s resident AdaLN tables and start their row plan. False, with nothing allocated,
        while a trace is live: its replay may overwrite a buffer allocated after its capture (#59645)."""
        if Tracer._traces_live.get(self.mesh_device.id(), 0):
            return False
        capacity = adaln_capacity_rows()
        transformer.allocate_adaln_tables(capacity)
        self._adaln_plan = AdalnRowPlan(capacity, self.adaln_slot_roles)
        self._adaln_plan_owner = transformer
        return True

    def _adaln_segment(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        slot_roles: tuple[str, ...],
        levels: list[tuple[torch.Tensor, torch.Tensor | None]],
    ) -> AdalnSegment | None:
        """Where this request's schedule sits in the resident AdaLN tables, writing it there first if needed.

        None keeps the request on the on-device projection: `MINIMAX_H3_ADALN_PRECOMPUTE=0`, a non-coresident
        preset (the tables would outlive the DiT's eviction), tables that could not be allocated before a trace
        was captured, or a schedule larger than the tables. The build allocates the tables of the transformer it
        loads; one swapped in later gets its own here, only while no trace is live. A new schedule's rows are
        written in place beside the resident ones.
        """
        if not (self._adaln_precompute and self.coresident):
            return None
        if self._adaln_plan_owner is not transformer:
            if transformer.adaln_tables_allocated:
                raise RuntimeError("this transformer's AdaLN tables belong to another row plan")
            if not self._allocate_adaln_tables(transformer):
                self._host_log(
                    "adaLN tables not allocated: a trace is already live, and a buffer allocated after its capture "
                    f"can be overwritten by its replay; AdaLN stays on device (set {ADALN_PRECOMPUTE_ENV}=0 to silence)"
                )
                self._adaln_precompute = False
                return None
        plan = self._adaln_plan
        full = self.adaln_slot_roles
        if tuple(slot_roles) != full:
            # The tables carry every pinned role; a request routes its own slots onto them through the selector.
            index = [slot_roles.index(role) if role in slot_roles else None for role in full]
            if any(i is None for i in index):
                return None
            levels = [(t[index], None if r is None else r[index]) for t, r in levels]
        has_endpoints = levels[0][1] is not None if levels else False
        schedule = AdalnSchedule(
            roles=full,
            levels=tuple(t for t, _ in levels),
            endpoints=tuple(r for _, r in levels) if has_endpoints else None,
        )
        segment = plan.find(schedule)
        if segment is not None:
            return segment
        segments = plan.placed(schedule)
        if segments is None:
            self._log(
                f"adaLN schedule of {schedule.num_steps} steps needs more rows than the {plan.capacity}-row tables "
                f"({ADALN_PRECOMPUTE_ENV}_ROWS); AdaLN stays on device for this request"
            )
            return None
        writes = []
        for write_levels, write_endpoints, placement, keep in plan.write_inputs(segments):
            timestep_value, endpoint_value = self._timestep_inputs((write_levels, write_endpoints))
            endpoint = None
            if endpoint_value is not None:
                endpoint = from_torch(endpoint_value, device=self.mesh_device, dtype=ttnn.float32)
            writes.append(
                (
                    from_torch(timestep_value, device=self.mesh_device, dtype=ttnn.float32),
                    endpoint,
                    from_torch(placement, device=self.mesh_device, dtype=ttnn.bfloat16),
                    from_torch(keep, device=self.mesh_device, dtype=ttnn.bfloat16),
                )
            )
        transformer.write_adaln_tables(writes)
        plan.segments = segments
        self._log(f"adaLN tables: wrote {segments[-1].rows} rows, {len(segments)} schedule(s) resident")
        return segments[-1]

    def release_traces(self) -> None:
        # ltx-rt: release only the audio vocoder's and the denoise traces (main's mixin releases every live tracer).
        decoder = self._audio_decoder
        if decoder is not None:
            decoder.decoder.release_trace()
        self._release_denoise_traces()

    def _release_denoise_traces(self) -> None:
        """Release only the denoise traces. The audio decoder's release also drops its traces, the
        vocoder's tpad masks and its prepared CCL buffers, so its next traced decode pays an eager
        warm and a capture again."""
        transformer = self._transformer
        if transformer is None:
            return
        transformer.release_traces()

    def _release_traces_for_recapture(self) -> None:
        """Ahead of a denoise capture: the denoise traces, and with MINIMAX_H3_RECAPTURE_KEEPS_AUDIO=0 the audio
        vocoder's as well."""
        if os.environ.get(_RECAPTURE_KEEPS_AUDIO_ENV, "1") == "0":
            self.release_traces()
        else:
            self._release_denoise_traces()

    def _requested_sol_schedule(self) -> SolSchedule | None:
        """The Sol-Attn schedule the environment asks for; a dynamic-length pipeline stays dense."""
        if self.dynamic_length:
            return None
        # Sol-Attn is on by default only on the task its preset was measured on, with weights that default was judged
        # on, and on a ref2va pipeline for the jobs `_sol_ref_jobs` lists; elsewhere only by `H3_SOL_ATTN=1`.
        preset = self._sol_preset()
        on_task = self.task == SOL_PRESET_TASK.get(preset, "t2va") and self._sol_default_judged()
        return sol_schedule(os.environ, preset, default_on=on_task or self._sol_ref_jobs() is not None)

    def _sol_default_judged(self) -> bool:
        """Whether the default of this pipeline's file stem holds for its weights (`policy.SOL_DEFAULT_ON_WEIGHTS`)."""
        judged = SOL_DEFAULT_ON_WEIGHTS.get(self.transformer_file.stem) if self.transformer_file is not None else None
        return judged is None or safetensors_header_digest(self.transformer_file) in judged

    def _sol_ref_jobs(self) -> Mapping[tuple[str, int], int] | None:
        """The `policy.SOL_DEFAULT_ON_REF` entry of a ref2va pipeline's weights, if any."""
        if self.task != "ref2va" or self.transformer_file is None:
            return None
        return SOL_DEFAULT_ON_REF.get(safetensors_header_digest(self.transformer_file))

    def _sol_t2va_jobs(self) -> Mapping[tuple[str, int], int]:
        """The `policy.SOL_DEFAULT_ON_T2VA` entry of a t2va pipeline's weights: its jobs with a length of their own."""
        if self.task != "t2va" or self.transformer_file is None:
            return {}
        return SOL_DEFAULT_ON_T2VA.get(safetensors_header_digest(self.transformer_file), {})

    def _is_sol_dense_step(
        self,
        step: int,
        first_stage: bool = False,
        *,
        num_latent_frames: int,
        job: tuple[str, int] | None = None,
        after_lowres: bool = False,
        dense_steps: int | None = None,
    ) -> bool:
        """Whether step `step` of a denoise stage runs dense under the Sol-Attn schedule in force: all of a low-res
        first stage does, and all of a clip over the schedule's `max_frames`. A ref2va pipeline's default goes by
        `_sol_ref_jobs` instead: `job`, the kind and step count, names the longest clip there, and a job with no entry
        runs dense; on a t2va pipeline a job `_sol_t2va_jobs` lists runs sparse up to its length there, unless a low-res
        first stage took some of its steps (`after_lowres`): the entry was judged on the whole schedule. Warm-up runs
        its first step dense if a clip can run one (a dense step count, or a `max_frames` to exceed) and its second one
        sparse. A request with `H3_SOL_DENSE_JOB=1` (`policy.SOL_DENSE_JOB_ENV`) runs every step dense, on the same two
        traces; one with `dense_steps` (`_sol_job_dense_steps`) runs the schedule's dense steps from that step on
        sparse, on them too, and one with `H3_SOL_SPARSE_STEPS_JOB` or `H3_SOL_SPARSE_STEPS` (`policy.sol_sparse_steps`)
        runs every step outside the named ones dense."""
        schedule = self._sol_schedule
        if schedule is None:
            return False
        if first_stage:
            return True
        if self._warming:
            return step == 0 and (schedule.dense_steps > 0 or schedule.max_frames is not None)
        if os.environ.get(SOL_DENSE_JOB_ENV) == "1":
            return True
        sparse_steps = sol_sparse_steps(os.environ)
        if sparse_steps is not None and step not in sparse_steps:
            return True
        # The Sol-Attn request and both traces stay as for a short clip: a length change recaptures nothing.
        max_frames = schedule.max_frames
        ref_jobs = self._sol_ref_jobs()
        if max_frames is not None and ref_jobs is not None:
            if job not in ref_jobs:
                return True
            max_frames = ref_jobs[job]
        elif max_frames is not None and not after_lowres:
            max_frames = self._sol_t2va_jobs().get(job, max_frames)
            if max_frames == 0:  # an entry of 0: the job runs dense at every length
                return True
        long = max_frames is not None and num_latent_frames > video_latent_num_frames(max_frames)
        return long or schedule.is_dense_step(step) and (dense_steps is None or step < dense_steps)

    def _sol_job_dense_steps(self) -> int | None:
        """The dense step count `H3_SOL_DENSE_STEPS_JOB` (`policy.SOL_DENSE_STEPS_JOB_ENV`) asks of this request, from
        1 to that of the Sol-Attn schedule in force. None, the schedule's own: unset, or any other value, logged."""
        value, schedule = os.environ.get(SOL_DENSE_STEPS_JOB_ENV), self._sol_schedule
        if value is None or schedule is None:
            return None
        if value.isdecimal() and 1 <= int(value) <= schedule.dense_steps:
            return int(value)
        self._log(
            f"{SOL_DENSE_STEPS_JOB_ENV}={value!r} ignored: not a count from 1 to the schedule's "
            f"{schedule.dense_steps} dense steps"
        )
        return None

    def _sol_preset(self) -> str | None:
        """The `policy.SOL_PRESETS` entry this pipeline's files name, if any."""
        eros_max = self.transformer_file is not None and self.transformer_file.stem in EROS_MAX_TURBO_STEMS
        return "10eros-max" if eros_max else None

    def _sol_first_step(self, lowres_forwards: int) -> int:
        """The step of the Sol-Attn schedule the full-resolution stage starts at, after `lowres_forwards` forwards of
        a low-res first stage: that count with `H3_SOL_COUNT_LOWRES=1`, else 0."""
        return lowres_forwards if os.environ.get(SOL_COUNT_LOWRES_ENV) == "1" else 0

    def _set_sol_attention(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        rung: int,
        logical_n: int,
        sink_tokens: int,
        *,
        first_stage: bool = False,
    ) -> None:
        """Switch the ring attention between dense and Sol-Attn for this request (see `policy.sol_schedule`).

        The schedule (`policy.sol_schedule`: the model's preset, `H3_SOL_TAU`, `H3_SOL_DENSE_STEPS`) says which
        leading steps and blocks stay dense. `sink_tokens` is the always-dense prefix: text, condition and audio
        rows, everything in front of the target video (`sinks=False` drops it). The packed length and the sink
        reach the Sol programs as data and each rung keeps its own Sol state, so a new prompt length costs an
        in-place update of the route constants: no compile, and the denoise traces stay. Only a change of schedule
        releases them and marks every bucket cold, so the gen runs eager and recaptures.

        A low-res first stage always runs dense (`_is_sol_dense_step`) and takes only a change of schedule from
        here: each rung's request stays for the full-resolution stage, whose steps the schedule counts, from
        `_sol_first_step` on.
        """
        schedule = self._requested_sol_schedule()
        if schedule == self._sol_schedule and (schedule is None or first_stage):
            return
        sol = None
        if schedule is not None and not first_stage:
            sol = (rung // self.sp_factor, logical_n, sink_tokens if schedule.sinks else 0)
        if schedule != self._sol_schedule:
            self._release_denoise_traces()
            for state in (*self._buckets.values(), self._request_state):
                state.warm = state.warm_table = False
        if sol is None:
            transformer.set_sol_request(None)
        else:
            transformer.set_sol_request(
                sol,
                tau=schedule.tau,
                dense_layers=schedule.dense_layers,
                pooled=schedule.pooled,
                dense_blocks=schedule.dense_blocks,
            )
        if (sol, schedule) != (self._sol_key, self._sol_schedule):
            self._log(
                "attention: dense ring"
                if sol is None
                else f"attention: Sol-Attn (tau {schedule.tau}, dense steps {schedule.dense_steps}, dense layers "
                f"{schedule.dense_layers}{f', dense blocks {schedule.dense_blocks}' if schedule.dense_blocks else ''}, "
                f"{sol[0]} rows/device, logical {sol[1]}, sink {sol[2]}"
                f"{'' if schedule.pooled else ', no pooled term'})"
            )
        self._sol_key, self._sol_schedule = sol, schedule

    def _lowres_weights(self) -> str | None:
        """What `LOWRES_DEFAULTS` and `MINIMAX_H3_STEP_CACHE_DEFAULTS` name these weights by; None: the plain ones."""
        return safetensors_header_digest(self.transformer_file) if self.transformer_file is not None else None

    def lowres_default_requests(self) -> list[dict]:
        """The served request of each `LOWRES_DEFAULTS` cell of the loaded weights, as `__call__` arguments. A
        process that has run each once compiles nothing on the first served request of those cells: `warmup`
        runs them, and so can a server that warms by requests of its own. Empty while `MINIMAX_H3_LOWRES_STEPS`
        is set, and on a ref2va pipeline, whose requests carry condition rows: no request reads the table then."""
        if LOWRES_STEPS_ENV in os.environ or self.task == "ref2va":
            return []
        weights, ratio = self._lowres_weights(), self.vae_config.spatial_compression_ratio
        served = {video_latent_num_frames(frames): frames for frames in map(get_num_frames, MINIMAX_H3_DURATIONS_S)}
        return [
            dict(num_frames=served[frames], height=height * ratio, width=width * ratio, num_inference_steps=total + 1)
            for named, frames, height, width, total in LOWRES_DEFAULTS
            if named == weights and frames in served
        ]

    def _denoise_refine(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        layout: MiniMaxH3PackedSequence,
        prompt_embeds: ttnn.Tensor,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        seed: int,
        num_latent_frames: int,
        noise: tuple[torch.Tensor, torch.Tensor | None],
        keep_color: bool = False,
        own_sound: bool = False,
        **job,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The refine pass of `MINIMAX_H3_REFINE_STEPS` on its two schedules: the target rows go back to the grid's
        first sigma under fresh noise (`_refine_noise` of this `seed`) and are denoised from there, at this size.
        Returns the video rows and the sound's rows. The sound stays the first pass's, the pass steps a copy of the
        audio rows, but under `own_sound` the copy is the sound: its forwards at full size stepped it, beside the clean
        reference rows of a request with a reference soundtrack. The caller sets `own_sound` when the first pass was a
        low-res stage, `policy.refine_sound` has it and the request has a reference soundtrack, a recipe
        `policy.REFINE_SOUND_ON` lists or a `_fast_sound`. With no audio noise (None) the sound is stepped as the first
        pass left it, at its schedule's first sigma. `job` is what `_denoise` takes of the job.
        `keep_color` is `policy.refine_color` of the request.
        """
        video_noise, audio_noise = noise
        first_pass_sound, audio_rows = audio_rows, audio_rows.clone()
        target, channels = layout.num_condition_video_rows, self.vae_config.latent_channels
        if keep_color:
            before = frame_color(video_rows[target:], num_latent_frames, channels)
        for rows, first, schedule, noise in (
            (video_rows, layout.num_condition_video_rows, scheduler, video_noise),
            (audio_rows, layout.num_condition_audio_rows, audio_scheduler, audio_noise),
        ):
            if noise is not None:
                rows[first:] = schedule.scale_noise(rows[first:], schedule.timesteps[0], noise)
        if self._pdd is not None:
            nodes = self._pdd_refine_nodes()
            self._pdd_active = ({"video": nodes, "audio": nodes}, self._pdd_active[1])
        self._log(f"refine pass: {scheduler.num_inference_steps} forwards from sigma {scheduler.sigmas[0]:.3f}")
        video_rows, audio_rows = self._denoise(
            transformer,
            layout,
            prompt_embeds,
            video_rows,
            audio_rows,
            scheduler,
            audio_scheduler,
            # for what it gives a stage: every forward dense, no step cache default, the prompt left in place
            first_stage=True,
            after_lowres=True,  # nor a clip's first steps
            num_latent_frames=num_latent_frames,
            sampler_noise=MiniMaxH3Scheduler.lcm_noise_generator(_refine_seed(seed)),
            **job,
        )
        if keep_color:
            # The pass's forwards move the first latent frame's mean per channel by one amount and the later frames'
            # by others: the later frames get back, as one amount, the mean of what they moved against the first.
            after = frame_color(video_rows[target:], num_latent_frames, channels)
            back = ((before - before[:1]) - (after - after[:1]))[1:].mean(0)
            later = target + (len(video_rows) - target) // num_latent_frames
            video_rows[later:] = (video_rows[later:].unflatten(-1, (channels, -1)) + back[:, None]).flatten(-2)
            self._log("refine pass: the later frames' colour put back by one amount per channel")
        return video_rows, audio_rows if own_sound else first_pass_sound

    def _refine_noise(
        self, seed: int, num_latent_frames: int, latent_height: int, latent_width: int, num_audio_latents: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The fresh noise of a refine pass, as video and audio rows: a request's draw at the seed plus 1000."""
        _, video_noise, audio_noise = draw_request_latents(
            torch.Generator().manual_seed(_refine_seed(seed)),
            condition_latent_shapes=(),
            latent_channels=self.vae_config.latent_channels,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            audio_latent_channels=self.audio_config["latent_channels"],
            patch_size=self.patch_size,
        )
        return video_noise, audio_noise

    def _learned_upscale(self, latents: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
        """`latents` at `size` (latent height, width) from the learned upscaler, which works on normalised latents."""
        stats = (self.vae_config.latents_mean, self.vae_config.latents_std)
        mean, std = (torch.tensor(v, dtype=torch.float32).view(1, -1, 1, 1, 1) for v in stats)
        start = time.perf_counter()
        upscaled = self._latent_upscaler((latents.float() - mean) / std, size) * std + mean
        self._log(f"learned latent upscale to {size[1]}x{size[0]}: {time.perf_counter() - start:.3f}s")
        return upscaled.to(latents.dtype)

    def _lowres_stage(
        self, total: int, num_latent_frames: int, latent_height: int, latent_width: int
    ) -> tuple[int, int, int] | str | None:
        """The low-res first stage this request's size and schedule of `total` forwards ask for, as (forwards,
        latent height, latent width), or None: `MINIMAX_H3_LOWRES_STEPS` forwards at `MINIMAX_H3_LOWRES_SCALE`
        (default 1/2) of the height and width. With `MINIMAX_H3_LOWRES_STEPS` unset, `LOWRES_DEFAULTS` gives both
        for this request, or none; 0 turns the stage off. A stage that is asked for and cannot run is the reason
        instead, as `_no_lowres` takes it: a latent the scale does not put on the patch grid, or no full-resolution
        forward left: the stage runs all `total` only when a refine pass (`MINIMAX_H3_REFINE_STEPS`) follows, the card's
        two-pass recipe, which warm-up, running no refine, never does.
        """
        steps = os.environ.get(LOWRES_STEPS_ENV)
        if steps is None:
            request = (self._lowres_weights(), num_latent_frames, latent_height, latent_width, total)
            steps, scale = LOWRES_DEFAULTS.get(request, (0, None))
            if LOWRES_SCALE_ENV in os.environ:
                self._log(f"{LOWRES_SCALE_ENV} is ignored: it applies only with {LOWRES_STEPS_ENV}")
        else:
            steps, scale = int(steps), os.environ.get(LOWRES_SCALE_ENV, "1/2")
        if steps <= 0:
            return None
        scale = Fraction(scale)
        lowres_height, lowres_width = latent_height * scale, latent_width * scale
        patch_size = self.patch_size
        last = total if refine_steps(os.environ) and not self._warming else total - 1
        reason = None
        if steps > last:
            reason = f"its {steps} forwards leave none of the request's {total} for full size"
        elif not 0 < scale < 1 or lowres_height % patch_size[1] or lowres_width % patch_size[2]:
            reason = f"{scale} of this size is not a smaller one on the patch grid"
        return reason or (steps, int(lowres_height), int(lowres_width))

    def _lowres_keyed(self) -> bool:
        """Whether a reference request asks for a first stage at a smaller latent."""
        return LOWRES_STEPS_ENV in os.environ

    def _lowres_noise_rows(self, rows: torch.Tensor, *video_shape) -> torch.Tensor:
        """Noise `rows` of the full latent as the first stage's noise at its smaller latent."""
        return lowres_noise_rows(rows, *video_shape)

    def _lowres_window(self, scheduler: MiniMaxH3Scheduler, steps: int) -> MiniMaxH3Scheduler:
        """The video schedule of the first stage's `steps` forwards."""
        return scheduler.window(0, steps, to_clean=True)

    def _lowres_handoff(
        self, lowres_rows: torch.Tensor, noise_rows: torch.Tensor, sigma: float, video_shape: tuple, last: bool
    ) -> torch.Tensor:
        """The first stage's video rows as full-latent rows at `sigma`, under the request's noise `noise_rows`;
        `last` when no forward follows."""
        return lowres_handoff_rows(
            lowres_rows,
            noise_rows,
            sigma,
            *video_shape,
            os.environ.get(LOWRES_UPSCALE_ENV, "bicubic" if last else "trilinear"),
            upscaler=self._learned_upscale,
        )

    def _lowres_keyframe_rows(
        self,
        scheduler: MiniMaxH3Scheduler,
        rows: torch.Tensor,
        noise: torch.Tensor,
        blocks: int,
        canvas: tuple[int, int],
        size: tuple[int, int],
    ) -> torch.Tensor:
        """The encoded rows of a request's pictures at a low-res first stage's latent `size`, noise-augmented as the
        rows at the `canvas` size are, under the low frequencies of the same conditioning `noise` (its `blocks`
        blocks at the canvas size): no further draw."""
        low = self._lowres_noise_rows(noise, blocks, *canvas, self.vae_config.latent_channels, self.patch_size, *size)
        return scheduler.scale_noise(rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, low)

    def _first_pass(
        self,
        layout: MiniMaxH3PackedSequence,
        total: int,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        lowres_condition_rows: torch.Tensor | None,
        lowres_job: tuple[MiniMaxH3PackedSequence, dict] | None = None,
    ) -> tuple[int, int, int] | str | None:
        """`_lowres_stage` for this request's rows: a stage does not run on condition rows that have no low-res form
        (a `ref2va` request with no `lowres_job`, a frame job that did not ask for the stage itself), and that is
        its reason then."""
        stage = self._lowres_stage(total, num_latent_frames, latent_height, latent_width)
        no_form = lowres_job is None and (
            layout.num_condition_audio_rows or (layout.num_condition_video_rows and lowres_condition_rows is None)
        )
        return "its reference rows have no low-res form" if isinstance(stage, tuple) and no_form else stage

    @staticmethod
    def _no_lowres(num_latent_frames: int, latent_height: int, latent_width: int, reason: str) -> str:
        """The one log line of a request whose low-res first stage does not run."""
        shape = f"{num_latent_frames} latent frames at {latent_width}x{latent_height}"
        return f"low-res first stage does not run for {shape}: {reason}; one pass at full size"

    def _denoise_lowres(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        layout: MiniMaxH3PackedSequence,
        prompt_embeds: ttnn.Tensor,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_audio_latents: int,
        on_event: PipelineEventCallback,
        sampler_noise: torch.Generator | None = None,
        keyframe_anchors: Sequence[str] = (),
        lowres_condition_rows: torch.Tensor | None = None,
        lowres_job: tuple[MiniMaxH3PackedSequence, dict] | None = None,
        lowres_noise: Future | None = None,
        lcm_on_device: bool = False,
        *,
        stage: tuple[int, int, int] | str | None,
    ) -> tuple[torch.Tensor, torch.Tensor, MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        """The first forwards at the low resolution of `stage`, which is what `_first_pass` gives for this request,
        then the hand-off to full resolution. Returns the rows and the schedules for the steps that are left.

        The video's last low-res step lands on its clean estimate, which is upscaled and re-noised to the sigma of
        the next step; the audio rows keep stepping through their own schedule, whatever the video's resolution.
        A start or last frame job runs the stage on its `lowres_condition_rows`, the frames encoded at the low
        size, and gets its full-resolution condition rows back untouched; its `lowres_noise` is the stage's start
        rows, cut from the request's noise on a host thread when the request had them cut (a text request, a frame job
        or a `ref2va` with anchored pictures), else here. A `ref2va`
        request runs it on its `lowres_job`, the stage's layout and the block list of its forwards: its soundtrack
        rows have no size and ride through as they are, as its free pictures do. Any other request with condition rows
        (`ref2va` with a video or a mix the stage has no form for, a frame job that did not ask for the stage itself)
        is returned as it came, with the log line of a stage that does not run.
        """
        if isinstance(stage, str):
            self._log(self._no_lowres(num_latent_frames, latent_height, latent_width, stage))
        if not isinstance(stage, tuple):
            return video_rows, audio_rows, scheduler, audio_scheduler
        total, num_cond = scheduler.num_inference_steps, layout.num_condition_video_rows
        steps, *lowres_size = stage
        patch_size = self.patch_size
        self._log(f"low-res first stage: {steps} of {total} forwards at latent {lowres_size[0]}x{lowres_size[1]}")
        video_shape = (
            num_latent_frames,
            latent_height,
            latent_width,
            self.vae_config.latent_channels,
            patch_size,
            *lowres_size,
        )
        if lowres_job is None:
            lowres_layout, job = (
                build_packed_sequence(
                    layout.token_tags[layout.text_indices],
                    num_latent_frames,
                    *lowres_size,
                    num_audio_latents,
                    patch_size,
                    keyframe_anchors,
                ),
                {},
            )
        else:
            lowres_layout, job = lowres_job
        lowres_rows = (
            lowres_noise.result() if lowres_noise else self._lowres_noise_rows(video_rows[num_cond:], *video_shape)
        )
        if num_cond:
            assert lowres_condition_rows.shape[0] == lowres_layout.num_condition_video_rows, (
                f"{lowres_condition_rows.shape[0]} low-res conditioning rows but the low-res layout expects "
                f"{lowres_layout.num_condition_video_rows}"
            )
            lowres_rows = torch.cat([lowres_condition_rows, lowres_rows])
        pdd = self._pdd_active
        if pdd is not None:
            # The video head of the last low-res step fuses every fine interval down to clean.
            indices, weights = pdd
            video = indices["video"][:steps] + indices["video"][-1:]
            self._pdd_active = ({"video": video, "audio": indices["audio"][: steps + 1]}, weights)
        lowres_rows, audio_rows = self._denoise(
            transformer,
            lowres_layout,
            prompt_embeds,
            lowres_rows,
            audio_rows,
            self._lowres_window(scheduler, steps),
            audio_scheduler.window(0, steps),
            on_event=on_event,
            first_stage=True,
            num_latent_frames=num_latent_frames,
            keyframe_anchors=keyframe_anchors,
            sampler_noise=sampler_noise,
            lcm_on_device=lcm_on_device,
            **job,
        )
        if pdd is not None:
            self._pdd_active = ({modality: nodes[steps:] for modality, nodes in indices.items()}, weights)
        handoff = self._lowres_handoff(
            lowres_rows[lowres_layout.num_condition_video_rows :],
            video_rows[num_cond:],
            float(scheduler.sigmas[steps]),
            video_shape,
            steps == total,
        )
        video_rows = torch.cat([video_rows[:num_cond], handoff])
        return video_rows, audio_rows, scheduler.window(steps, total), audio_scheduler.window(steps, total)

    def _step_cache_serves(self) -> bool:
        """Whether the cache serves this pipeline's denoise: bucketed, untraced, on one host. The cache decides each
        step from a host readback of one host's sums; the mask is one rung's shape."""
        return not (self.trace_denoise or self.dynamic_length or ttnn.using_distributed_env())

    def _tile_overlap_weights(self) -> str | None:
        """What `VAE_TILE_OVERLAP_32` and `LCM_DEVICE_STEP_ON` name this pipeline's weights by. Only a t2va
        pipeline's own transformer file can be listed: an adapter pipeline and the reference weights have no name
        there."""
        listed = type(self) is MiniMaxH3Pipeline and self.task == "t2va"
        return self._lowres_weights() if listed else None

    def _set_decode_tile_overlap(
        self,
        reference_kinds: Sequence[str] | None,
        keyframe_anchors: Sequence[str],
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        forwards: int | None,
    ) -> None:
        """Set the video decode's tile overlap for the job about to decode (`vae_tile_overlap`). Every job sets it, so
        one job's overlap never reaches the next. `forwards` is a one-pass job's forward count, None after a low-res
        stage or a refine pass. A job with references is never listed: it decodes at the VAE's overlap unless
        `H3_VAE_TILE_OVERLAP` is set.

        A listed job's first decode on this pipeline builds its programs and stitch constants, unless the load's
        warm-up did (`_warm_vae_decode_overlap_32`): a weights switch brings the list in after it. A replay of a
        denoise trace captured before them could overwrite them, so the traces are released first, and each warm
        length captures again at its next job."""
        ratio = self.vae_config.spatial_compression_ratio
        height, width = latent_height * ratio, latent_width * ratio
        overlap = vae_tile_overlap(
            os.environ,
            self._tile_overlap_weights() if reference_kinds is None else None,
            keyframe_anchors,
            num_latent_frames,
            width,
            height,
            forwards,
        )
        job = (num_latent_frames, height, width)
        if (
            overlap is not None
            and VAE_TILE_OVERLAP_ENV not in os.environ
            and job not in self._overlap_32_built
            and self.trace_denoise  # a pipeline that traces no denoise has none to release, as in `_denoise`
        ):
            self._release_traces_for_recapture()  # as a length's first job (`_denoise`)
            self._overlap_32_built |= {job}
        self._vae.set_decode_tile_overlap(overlap)

    def _decode_on_frames(
        self,
        on_video_frames: Callable[[np.ndarray], None] | None,
        reference_kinds: Sequence[str] | None,
        keyframe_anchors: Sequence[str],
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        first_pass: tuple[int, int, int] | str | None,
        start_picture: Image.Image | None,
    ) -> Callable[[np.ndarray], None] | None:
        """The video decode's `on_frames` for the job about to decode: the request's own, behind a `ChromaRampTrim`
        for a job `chroma_ramp_trim` lists. `first_pass` is the low-res stage of a job that ran both passes
        (`_first_pass`), None for any other job.
        `start_picture` is the job's first keyframe on the canvas: the trim holds the clip at its colour unless
        `chroma_picture_ref` says no. With `ANCHOR_FADE_ENV` set an `AnchorFade` goes ahead of either."""
        ratio = self.vae_config.spatial_compression_ratio
        height, width = latent_height * ratio, latent_width * ratio
        passes = None
        if isinstance(first_pass, tuple):
            forwards, low_height, low_width = first_pass
            passes = (forwards, low_width * ratio, low_height * ratio, refine_steps(os.environ))
        listed = chroma_ramp_trim(
            os.environ,
            self._tile_overlap_weights(),
            sol_ref_job_kind(reference_kinds, keyframe_anchors),
            num_latent_frames,
            width,
            height,
            passes,
        )
        on_frames = on_video_frames
        if listed:
            with_picture = start_picture is not None and chroma_picture_ref(os.environ)
            picture = np.asarray(start_picture) if with_picture else None
            on_frames = ChromaRampTrim(height, on_video_frames, self._log, picture)
        if os.environ.get(ANCHOR_FADE_ENV) == "1" and self.vae_output_type == "yuv420":
            return AnchorFade(height, on_frames)
        return on_frames

    def _decoder_fidelity(self) -> ttnn.MathFidelity | str | None:
        """Math fidelity of the video decoder blocks (`VAE_DECODER_FIDELITY_ENV`); None is each op's own,
        `ATTENTION_HIFI4` HiFi4 on the attention only."""
        value = os.environ.get(VAE_DECODER_FIDELITY_ENV, "").lower()
        if value == "off":
            return None
        if value in ("", ATTENTION_HIFI4):
            return ATTENTION_HIFI4
        return math_fidelity_from_env(VAE_DECODER_FIDELITY_ENV, ttnn.MathFidelity.HiFi4)

    def _warm_decode(self, latents: torch.Tensor) -> None:
        """Decode `latents` once at the decoder fidelity a job sets (`_decoder_fidelity`), so a served decode's
        fidelity compiles no program after the traces are captured."""
        self._vae.decoder.set_matmul_fidelity(self._decoder_fidelity())
        self._vae.decode(latents, output_type="yuv420")

    def _warm_vae_decode_overlap_32(self) -> None:
        """Decode each job `VAE_TILE_OVERLAP_32` lists for the loaded weights once at 32 px tile overlap, at its own
        length, so every program of its decode exists before any trace is captured: at that overlap the stitch packs
        the wave's spare columns, with a program per wave of the job's chunk count that one chunk does not reach.
        The VAE is left at its own overlap, also when the decode raises."""
        config, vae = self.vae_config, self._vae
        ratio = config.spatial_compression_ratio
        for num_latents, height, width in vae_tile_overlap_32_jobs(os.environ, self._tile_overlap_weights()):
            vae.set_decode_tile_overlap(32)
            try:
                (_, y_lengths, _), (_, x_lengths, _) = vae.decode_tile_grid(height // ratio, width // ratio)
                if len(y_lengths) * len(x_lengths) <= self.mesh_device.get_num_devices():  # as `_warm_vae_decode`
                    latents = torch.zeros(1, config.latent_channels, num_latents, height // ratio, width // ratio)
                    self._warm_decode(latents)
                    self._overlap_32_built |= {(num_latents, height, width)}
            finally:
                vae.set_decode_tile_overlap(None)

    def _step_cache_default(
        self, num_inference_steps: int, num_latent_frames: int, *, keyframe_anchors: Sequence[str]
    ) -> str:
        """MINIMAX_H3_STEP_CACHE for a request where the variable is unset. Only the text-only requests of the
        weights `MINIMAX_H3_STEP_CACHE_DEFAULTS` lists (the base checkpoint or a transformer file), and the start-frame
        requests of a file `MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS` lists, have lengths whose quality was checked with
        the cache, and only on the denoise the cache serves: any other transformer file (fine-tuned or pruned), an
        adapter pipeline, the reference weights, a request with a last frame (alone or beside a first frame) and a
        traced, dynamic-length or multi-host denoise stay off.
        Warmup hands every rung it walks the threshold of the loaded weights, from either table, whatever the run.
        Where its request is one forward long (two steps), that builds only what a computed first step adds: the
        change test and the reuse add are built by the first served clip. Warm-up with the cache on has run on a
        device for Non-Turbo, on its 6 s and 10 s rungs, and for the base checkpoint, on rungs 48896, 73728 and
        120320."""
        if not (type(self) is MiniMaxH3Pipeline and self.task == "t2va" and self._step_cache_serves()):
            return ""
        weights = self._lowres_weights()
        if self._warming:
            tables = (MINIMAX_H3_STEP_CACHE_DEFAULTS, MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS)
            return next((value for table in tables for value in table.get(weights, {}).values()), "")
        return step_cache_default(num_inference_steps, num_latent_frames, weights, keyframe_anchors=keyframe_anchors)

    def _step_cache(
        self, transformer, rung: int, sequence_length: int, default: str = ""
    ) -> tuple[DBCache | None, ttnn.Tensor | None]:
        """This denoise's First Block Cache and its row mask (1 on the sequence's rows, 0 on the rung's padding, which
        stays out of the change test) when MINIMAX_H3_STEP_CACHE, or `default` where it is unset, turns it on, else
        `(None, None)`."""
        threshold = _step_cache_threshold(default)
        if threshold == 0.0:
            return None, None
        if not self._step_cache_serves():
            msg = (
                f"{_STEP_CACHE_ENV} serves the bucketed untraced single-host denoise only: set "
                f"{_DYNAMIC_LENGTH_ENV}=0 with trace_denoise off, or unset {_STEP_CACHE_ENV}"
            )
            raise RuntimeError(msg)
        config = DBCacheConfig(
            Fn_compute_blocks=1,
            Bn_compute_blocks=0,
            residual_diff_threshold=threshold,
            max_warmup_steps=0,
            max_continuous_cached_steps=-1,
        )
        valid = torch.zeros(1, 1, rung, 1)
        valid[:, :, :sequence_length] = 1.0
        valid_rows = from_torch(valid, device=self.mesh_device, mesh_axes=[None, None, self.sp_axis, None])
        return DBCache([transformer], config, devices=[self.mesh_device], name="minimax_h3"), valid_rows

    def _denoise(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        layout: MiniMaxH3PackedSequence,
        prompt_embeds: ttnn.Tensor,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        condition_spec: Sequence[tuple[str, int]] | None = None,
        on_event: PipelineEventCallback = null_callback,
        first_stage: bool = False,
        *,
        num_latent_frames: int,
        step_cache_default: str = "",
        reference_kinds: Sequence[str] | None = None,
        keyframe_anchors: Sequence[str] = (),
        sol_first_step: int = 0,
        after_lowres: bool = False,
        sampler_noise: torch.Generator | None = None,
        vsa_grid: tuple[int, int, int] | None = None,
        keep_prompt: bool = False,
        canvas: tuple[int, int] | None = None,
        lcm_on_device: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Denoise in place. `video_rows` is `[condition rows | target rows]`, cond first, as the
        reference's `latents` is; `num_condition_video_rows` is 0 for `t2va`. `audio_rows` is the same
        shape for `ref2va`, whose reference soundtracks contribute audio condition rows.

        `condition_spec` is the conditioning region as `[(modality, rows), ...]` in **packed order**,
        which is how the model wants it: `ref2va` interleaves the two modalities there, so the row
        counts alone cannot say where each block starts. Left out, it is derived as one `"video"` block
        covering the layout's video condition rows -- exactly `t2va` and `fl2va`.

        `reference_kinds` is each reference's `job_kind` (`image`, `video`, `audio` or `anchored-image`), which
        the spec cannot say: an image and a video reference are both `"video"` rows there. `keyframe_anchors` is
        `first` or `last` per keyframe of an image job, which the row count cannot say either. `sol_first_step` is
        the step of the Sol-Attn schedule this stage's first forward counts as (`_sol_first_step`), and
        `after_lowres` says a low-res first stage ran before this one.

        The steps are Euler's, on the device, or LCM's where `policy.sampler` says so: those keep the target rows
        in fp32 on the host, read each forward's output back and upload the noised rows, drawing off `sampler_noise`
        the video rows' noise, then the audio rows', at each step. With `lcm_on_device` (`policy.lcm_device_step`,
        on an untraced pipeline) they step on the device too and upload only that noise.
        """
        if not len(scheduler.timesteps):
            return video_rows, audio_rows  # a low-res stage ran every forward, ahead of a refine pass
        num_cond = layout.num_condition_video_rows
        num_cond_audio = layout.num_condition_audio_rows
        if (condition_spec is None) != (reference_kinds is None):
            raise ValueError("a reference job passes `condition_spec` and `reference_kinds` together")
        if reference_kinds is None and bool(keyframe_anchors) != (num_cond > 0):
            raise ValueError("an image job passes the `keyframe_anchors` of its condition rows")
        job_kind = sol_ref_job_kind(reference_kinds, keyframe_anchors)
        if condition_spec is None:
            condition_spec = [("video", num_cond)] if num_cond else []
        spec_video = sum(rows for modality, rows in condition_spec if modality == "video")
        spec_audio = sum(rows for modality, rows in condition_spec if modality == "audio")
        if (spec_video, spec_audio) != (num_cond, num_cond_audio):
            raise ValueError(
                f"condition_spec covers {spec_video} video / {spec_audio} audio rows but the layout has "
                f"{num_cond} / {num_cond_audio}; the block list and the layout disagree"
            )
        # Kept to assert the invariant at the end of the loop. `fl2va` is the first task for which the
        # write mask matters, nothing re-imposes the anchors, and an overwritten anchor still denoises
        # into a plausible video that merely ignores the keyframe -- so no output metric would catch it.
        # `ref2va` needs the same guarantee on the audio rows, which it is the first task to have.
        t_preamble = time.time()
        anchor_rows = video_rows[:num_cond].clone() if num_cond else None
        anchor_audio_rows = audio_rows[:num_cond_audio].clone() if num_cond_audio else None

        caps = self.arena_caps
        l_len = layout.text_indices.shape[0]
        v_target = video_rows.shape[0] - num_cond
        a_target = audio_rows.shape[0] - num_cond_audio
        over = [
            f"{name} {count} > {cap}"
            for name, count, cap in (
                ("prompt tokens", l_len, caps.prompt),
                ("target video rows", v_target, caps.video_rows),
                ("target audio rows", a_target, caps.audio_rows),
                ("condition video rows", num_cond, caps.condition_video_rows),
                ("condition audio rows", num_cond_audio, caps.condition_audio_rows if self.task == "ref2va" else 0),
            )
            if count > cap
        ]
        if over:
            raise ValueError(f"request exceeds the arena caps: {', '.join(over)} (see MiniMaxH3ArenaCaps)")

        if vsa_grid is not None:
            vsa_geometry = self._vsa_geometry(layout, vsa_grid, keyframe_anchors, canvas)
        else:
            vsa_geometry = self._sound_column_geometry(layout, after_lowres)
        if vsa_geometry is not None:
            rung = vsa_geometry.padded_len
        elif self.bucket_denoise:
            rung = self._select_bucket(layout.sequence_length, keyframe_anchors, canvas=canvas)
        else:
            rung = self._padded_length(layout.sequence_length)
        self.last_seq_len = SeqLen(padded=rung, logical=layout.sequence_length)
        # The full-size passes say their canvas; a low-res stage's rung has no pins by rows.
        rows_pins = canvas is None or self._balanced_pins_at(rung, canvas)
        transformer.set_balanced_rows_pins(rows_pins)
        if isinstance(vsa_geometry, SoundColumnGeometry):
            transformer.set_sound_column_rows(rung // self.sp_factor)
        self._log(
            f"packed sequence {layout.sequence_length} -> bucket {rung}, "
            f"{rung // self.sp_factor} rows/device, {num_cond} condition rows"
        )

        timesteps = scheduler.timesteps
        audio_timesteps = audio_scheduler.timesteps
        self._before_denoise(rung, canvas, len(timesteps))
        endpoints = self._step_endpoints(scheduler, audio_scheduler)

        row_slot, slot_roles = build_slot_routing(layout, roles=self.adaln_slot_roles)
        row_adaln = adaln_indices(layout.token_tags, row_slot)
        if vsa_geometry is not None:
            row_slot = vsa_geometry.permute_metadata(row_slot)
            row_adaln = vsa_geometry.permute_metadata(row_adaln)

        state = self._buckets.setdefault(rung, _BucketState()) if self.bucket_denoise else self._request_state
        self._set_sol_attention(
            transformer,
            rung,
            layout.sequence_length,
            l_len + num_cond + num_cond_audio + a_target,
            first_stage=first_stage,
        )
        # The schedule is now in force for the whole denoise: which of its steps run dense.
        dense_steps_job = None if first_stage else self._sol_job_dense_steps()
        sol_dense_steps = [
            self._is_sol_dense_step(
                sol_first_step + i,
                first_stage,
                num_latent_frames=num_latent_frames,
                job=(job_kind, len(timesteps)),
                after_lowres=after_lowres,
                dense_steps=dense_steps_job,
            )
            for i in range(len(timesteps))
        ]
        attention = None
        if not (first_stage or after_lowres or _step_cache_threshold(step_cache_default)):
            attention = "dense" if self._sol_schedule is None or all(sol_dense_steps) else "sol"
        lcm = sampler(os.environ, self._lowres_weights(), (job_kind, len(timesteps)), attention) == "lcm"
        # Refused here, before the denoise holds anything on the devices. A PDD head is fused to the mean velocity
        # over its step's interval, exact for an Euler step only: `sample + sigma * v` is not the clean latent.
        if lcm and (endpoints is not None or self._pdd is not None):
            raise ValueError(
                "the LCM step has no form for a model that takes step endpoints or has PDD heads: "
                "use the Euler sampler"
            )
        if lcm and sampler_noise is None:
            raise ValueError("the LCM step needs `sampler_noise`: torch's global generator is not the request's")
        # The table's programs at the pinned rows are not the pins': the first request `_balanced_pins_at` turns down
        # at a warm rung compiles them untraced, as a cold rung does, before `block_stack` captures its trace key.
        # So does the first request of a condition-video buffer: it binds the buffer and compiles its programs.
        # And the first stage of a tile routing a subclass binds (`_tile_warm`): its attention runs other programs.
        cond_video, cond_rows = self._condition_video_buffer(num_cond, caps.condition_video_rows)
        cond_bound = cond_video.value is not None
        warm = (state.warm if rows_pins else state.warm_table) and cond_bound and self._tile_warm(vsa_geometry)
        traced = self.trace_denoise and warm
        if self.trace_denoise and not warm:
            self._release_traces_for_recapture()

        self._tile_stage(transformer, vsa_geometry, traced)
        if vsa_geometry is not None and self.vsa_config is not None:
            if state.vsa_prepass is None or state.vsa_prepass.rung != rung:
                state.vsa_prepass = VSAPrepass(
                    rung=rung,
                    sp_factor=self.sp_factor,
                    sparsity=self.vsa_config.sparsity,
                    num_heads=self.transformer_config["num_attention_heads"] // self.tp_factor,
                    head_dim=self.transformer_config["attention_head_dim"],
                    mesh_device=self.mesh_device,
                    ccl_manager=self.ccl_manager,
                    sp_axis=self.sp_axis,
                )
            state.vsa_prepass.update(vsa_geometry, traced=traced)
            transformer.set_vsa_prepass(state.vsa_prepass)

        max_mixed_tiles = int(os.environ.get("MINIMAX_H3_ADALN_MIXED_TILES", DEFAULT_MAX_MIXED_TILES))
        shape_key = (
            layout.digest(),
            rung,
            tuple(condition_spec),
            caps,
            v_target,
            a_target,
            max_mixed_tiles,
            vsa_grid,
            vsa_geometry is not None and vsa_geometry.logical_n,
        )
        # A repeat of the shape this rung last served finds its RoPE tables and indices already on the devices;
        # where a trace replay may have overwritten them it uploads their host tensors again and builds nothing.
        held = state.holds(shape_key)
        host = None if held else state.kept_tables(shape_key)
        rebuild = not held and host is None
        t_rope = time.time()
        if rebuild:
            state.shape_key = state.host_tables = None
            rope_cos, rope_sin = self._device_metadata(layout, rung, vsa_geometry)
            host = {"rope_cos": rope_cos, "rope_sin": rope_sin}
        if not held:
            state.rope_cos.update(ttnn.to_device(host["rope_cos"], self.mesh_device), traced=traced)
            state.rope_sin.update(ttnn.to_device(host["rope_sin"], self.mesh_device), traced=traced)
        t_rope = time.time() - t_rope

        prompt_device = ttnn.reshape(prompt_embeds, (1, 1, prompt_embeds.shape[1], prompt_embeds.shape[2]))

        cond_video.update(
            self._pad_host_rows(video_rows[:num_cond], cond_rows).reshape(1, 1, cond_rows, -1),
            traced=traced,
            dtype=ttnn.bfloat16,
            device=self.mesh_device,
        )
        if self.trace_denoise and self.condition_video_short_rows is not None and not cond_bound:
            # With two buffers the second's first traced request can follow the first's captures: the copy that
            # request refreshes it with is compiled here, where the denoise traces are released.
            ttnn.copy(cond_video.value, cond_video.value)
        if self.task == "ref2va":
            self._tt_cond_audio.update(
                self._pad_host_rows(audio_rows[:num_cond_audio], caps.condition_audio_rows).reshape(
                    1, 1, caps.condition_audio_rows, -1
                ),
                traced=traced,
                dtype=ttnn.bfloat16,
                device=self.mesh_device,
            )

        # The refiner / projection pass runs its collectives outside the step loop's transient scope below;
        # on untraced non-persistent presets its cap-sized all-gather pairs would stay cached for the life of
        # the process and starve the VAE decoder. Free them here; traced presets keep what a capture replays.
        static_transient = (
            self.ccl_manager.transient_ping_pong_buffers()
            if not (self.use_persistent_ccl_buffers or self.trace_denoise)
            else nullcontext()
        )
        with static_transient:
            try:
                transformer.prepare_static_sources(
                    prompt_1BLP=prompt_device,
                    prompt_len=l_len,
                    condition_video_1BKC=cond_video.value,
                    condition_video_cap=caps.condition_video_rows,
                    condition_audio_1BKC=self._tt_cond_audio.value if self.task == "ref2va" else None,
                    prompt_cap=caps.prompt,
                    traced=traced,
                )
            except RuntimeError as err:
                if "Out of Memory" in str(err):
                    dram_probe.report(f"after OOM in prepare_static_sources, rung {rung}")
                raise
            ttnn.synchronize_device(self.mesh_device)
        # The refiner has consumed the prompt (its rows now live in the source table); nothing reads
        # `prompt_embeds` after this point, but as a caller's local it would stay pinned in the middle of
        # the heap through the whole denoise and decode, where the DiT's pairs and activations need to fit.
        # A low-res first stage leaves it for the full-resolution stage to consume, and so does a stage a refine
        # pass follows (`keep_prompt`).
        if not (first_stage or keep_prompt):
            ttnn.deallocate(prompt_device)
        dram_probe.report(f"after prepare_static_sources, rung {rung}")

        if rebuild:
            host["adaln"] = self._row_indices(row_adaln, rung)
            # The norms read their modulation through a per-tile-row map built once per shape; a request with
            # more run-boundary tiles than the map has slots falls back to the per-token one-hot gather.
            padded_adaln = torch.cat([row_adaln, torch.zeros(rung - row_adaln.shape[0], dtype=row_adaln.dtype)])
            try:
                tile_map, expanded = tilerow_remap(
                    padded_adaln,
                    num_rows=len(slot_roles) * MINIMAX_H3_MODALITY_NUM,
                    sp_factor=self.sp_factor,
                    max_mixed_tiles=max_mixed_tiles,
                )
            except ValueError as err:
                self._log(f"adaLN tile-row map not used for this request ({err}); per-token gather instead")
                tile_map = None
            if tile_map is not None:
                host["adaln_tile_map"] = self._row_indices(tile_map, tile_map.shape[0])
                host["adaln_expanded"] = self._row_indices(expanded, expanded.shape[0])
            host["tsi"] = self._row_indices(row_slot, rung)
            host["assembly_idx"] = self._assembly_indices(
                condition_spec, caps, l_len, a_target, v_target, rung, vsa_geometry
            )
        if not held:
            state.tile_rows = "adaln_tile_map" in host
            for name in ("adaln", "adaln_tile_map", "adaln_expanded", "tsi", "assembly_idx"):
                if name in host:
                    getattr(state, name).update(ttnn.to_device(host[name], self.mesh_device), traced=traced)
            state.keep(shape_key, host)
        tilerow_kwargs = {}
        if state.tile_rows:
            tilerow_kwargs = {
                "adaln_tile_map": state.adaln_tile_map.value,
                "adaln_expanded_indices": state.adaln_expanded.value,
            }
        index_tensors = (self._tt_logical_n, self._tt_video_out_idx, self._tt_audio_out_idx)
        if self._index_shape_key != shape_key or not all(tensor.keeps_value for tensor in index_tensors):
            self._index_shape_key = None
            logical_n = vsa_geometry.logical_n if vsa_geometry is not None else layout.sequence_length
            self._tt_logical_n.update(self._logical_length(logical_n), traced=traced)
            audio_start = l_len + num_cond + num_cond_audio
            video_start = audio_start + a_target
            self._tt_video_out_idx.update(
                self._output_indices(video_start, v_target, caps.video_rows, vsa_geometry), traced=traced
            )
            self._tt_audio_out_idx.update(
                self._output_indices(audio_start, a_target, caps.audio_rows, vsa_geometry), traced=traced
            )
            self._index_shape_key = shape_key

        self._tt_video.update(
            self._pad_host_rows(video_rows[num_cond:], caps.video_rows).reshape(1, 1, caps.video_rows, -1),
            traced=traced,
            dtype=ttnn.bfloat16,
            device=self.mesh_device,
        )
        self._tt_audio.update(
            self._pad_host_rows(audio_rows[num_cond_audio:], caps.audio_rows).reshape(1, 1, caps.audio_rows, -1),
            traced=traced,
            dtype=ttnn.bfloat16,
            device=self.mesh_device,
        )

        t_preamble = time.time() - t_preamble
        t_first = t_steady = 0.0

        def step_levels(i: int) -> tuple[torch.Tensor, torch.Tensor | None]:
            t = float(timesteps[i])
            level_kwargs = {"video_timestep": t, "audio_timestep": float(audio_timesteps[i])}
            if "condition_video" in slot_roles:
                level_kwargs["condition_video_timestep"] = max(t, MINIMAX_H3_KEYFRAME_NOISE_AUG)
            if "condition_audio" in slot_roles:
                level_kwargs["condition_audio_timestep"] = MINIMAX_H3_AUDIO_CONDITION_TIMESTEP
            if endpoints is None:
                return slot_levels(slot_roles, **level_kwargs), None
            # Conditioning slots are anchors with nowhere to go, so their interval is empty: r == t.
            endpoint_kwargs = {
                **level_kwargs,
                "video_timestep": float(endpoints[0][i]),
                "audio_timestep": float(endpoints[1][i]),
            }
            return slot_levels(slot_roles, **level_kwargs), slot_levels(slot_roles, **endpoint_kwargs)

        # Resident AdaLN tables for this schedule, or None: every block then projects `temb` on device.
        adaln_segment = self._adaln_segment(transformer, slot_roles, [step_levels(i) for i in range(len(timesteps))])

        def upload_levels(i: int) -> bool:
            timestep_value, endpoint_value = self._timestep_inputs(step_levels(i))
            self._tt_timestep.update(timestep_value, traced=traced, dtype=ttnn.float32, device=self.mesh_device)
            if endpoint_value is not None:
                self._tt_endpoint_timestep.update(
                    endpoint_value, traced=traced, dtype=ttnn.float32, device=self.mesh_device
                )
            if adaln_segment is not None:
                selector = self._adaln_plan.selector(adaln_segment, i, slot_roles)
                state = self._tt_adaln_selector.setdefault(selector.shape[0], StateTensor())
                state.update(selector, traced=traced, dtype=ttnn.bfloat16, device=self.mesh_device)
            return endpoint_value is not None

        def adaln_selector_kwargs() -> dict:
            if adaln_segment is None:
                return {}
            return {"adaln_step_selector": self._tt_adaln_selector[len(slot_roles) * MINIMAX_H3_MODALITY_NUM].value}

        has_endpoint = upload_levels(0)
        pdd_steps = None
        if self._pdd is not None and self._pdd_active is not None:
            pdd_steps = self._pdd_device_heads(transformer, *self._pdd_active)
            if len(pdd_steps) != len(timesteps):
                raise RuntimeError(f"PDD plan has {len(pdd_steps)} steps but the schedule has {len(timesteps)}")
        # Every step's adaLN tables projected before the denoise, a tile row a call (with FSDP each call gathers the
        # block's weight); each forward then picks its step's rows by an embedding lookup. The stacked rows are
        # padded to ADALN_PREPARED_ROWS so the programs do not depend on the step count (the warmup compiles them).
        # The prepared table is freed after every request, which a trace replay cannot follow, so a trace_denoise
        # config projects once a step on every request, its untraced first one included.
        precompute_adaln_modulation = (
            not self.trace_denoise
            and self.precompute_adaln_modulation
            # ltx-rt: the resident schedule tables already serve this schedule, and the ComfyUI curve
            # embedding is not a per-slot scalar the stacked rows can carry.
            and adaln_segment is None
            and not getattr(transformer, "adaln_curve", False)
        )
        if precompute_adaln_modulation:
            levels = [step_levels(i) for i in range(len(timesteps))]
            num_slots = levels[0][0].numel()
            if len(levels) * num_slots > ADALN_PREPARED_ROWS:
                raise ValueError(
                    f"{len(levels)} denoising steps x {num_slots} adaLN slots need {len(levels) * num_slots} prepared "
                    f"rows, more than the {ADALN_PREPARED_ROWS} the warmup compiles for; use at most "
                    f"{ADALN_PREPARED_ROWS // num_slots} steps or precompute_adaln_modulation=False"
                )

            step_rows = [self._timestep_rows(*lv) for lv in levels]

            def stacked(k: int) -> ttnn.Tensor:
                rows = torch.cat([sr[k] for sr in step_rows])
                rows = torch.nn.functional.pad(rows, (0, 0, 0, ADALN_PREPARED_ROWS - rows.shape[0]))
                return from_torch(rows.reshape(1, 1, *rows.shape), device=self.mesh_device, dtype=ttnn.float32)

            def modulation_row_indices(i: int) -> dict:
                rows = torch.arange(i * num_slots, (i + 1) * num_slots, dtype=torch.int32)
                self._tt_modulation_row_indices.update(self._replicated_indices(rows), traced=False)
                return {"modulation_row_indices": self._tt_modulation_row_indices.value}

        if _is_host_rank():
            _tqdm_spacer()
        # Untraced only: a capture replays these buffers, so they must outlive it. The sync at the
        # end of the scope lands the last step's CCL traffic before the pairs are freed.
        transient = (
            self.ccl_manager.transient_ping_pong_buffers()
            if not (self.use_persistent_ccl_buffers or self.trace_denoise)
            else nullcontext()
        )
        step_cache, valid_rows = self._step_cache(transformer, rung, layout.sequence_length, step_cache_default)
        lcm_rows = None
        if lcm:
            lcm_rows = (video_rows[num_cond:].float().clone(), audio_rows[num_cond_audio:].float().clone())
            self._log(f"sampler: lcm, {len(timesteps)} steps" + (", stepped on the device" if lcm_on_device else ""))

        def forward(**inputs):
            if step_cache is None:
                return transformer(**inputs)
            step_cache.start(0, diff_mask=valid_rows, **inputs)
            return step_cache.finish()[0]

        with transient:
            try:
                if precompute_adaln_modulation:
                    # Inside the scope, so the FSDP gather pair of the projection is freed with the steps' pairs;
                    # inside the try, so a failed prepare releases the tables already built.
                    stacked_ts = stacked(0)
                    stacked_ep = stacked(1) if has_endpoint else None
                    transformer.prepare_modulation(stacked_ts, stacked_ep)
                    ttnn.deallocate(stacked_ts)
                    if stacked_ep is not None:
                        ttnn.deallocate(stacked_ep)
                for i, t in enumerate(
                    tqdm.tqdm(
                        timesteps,
                        desc="Denoising",
                        disable=(not _is_host_rank()),
                        file=sys.stderr,
                        bar_format=_TQDM_BAR_FORMAT,
                    )
                ):
                    t_step = time.time()
                    if pdd_steps is not None:
                        for dst, (weight, bias) in pdd_steps[i].items():
                            linear = getattr(transformer, dst)
                            linear.weight.data, linear.bias.data = weight, bias
                    transformer.set_sol_dense_step(sol_dense_steps[i])
                    self._before_step(transformer, i)
                    try:
                        video_velocity, audio_velocity = forward(
                            video_1BVC=self._tt_video.value,
                            audio_1BAC=self._tt_audio.value,
                            assembly_indices=state.assembly_idx.value,
                            video_out_indices=self._tt_video_out_idx.value,
                            audio_out_indices=self._tt_audio_out_idx.value,
                            timestep=self._tt_timestep.value,
                            adaln_indices=state.adaln.value,
                            timestep_indices=state.tsi.value,
                            rope_cos=state.rope_cos.value,
                            rope_sin=state.rope_sin.value,
                            logical_n=self._tt_logical_n.value,
                            pad_to=rung,
                            traced=traced,
                            **tilerow_kwargs,
                            **adaln_selector_kwargs(),
                            **({"endpoint_timestep": self._tt_endpoint_timestep.value} if has_endpoint else {}),
                            **(modulation_row_indices(i) if precompute_adaln_modulation else {}),
                        )
                    except RuntimeError as err:
                        if "Out of Memory" in str(err):
                            # The forward's locals are gone by now; this is the resident set that remains.
                            dram_probe.report(f"after OOM in step {i + 1}, rung {rung} (forward unwound)")
                        raise

                    if lcm_rows is None:
                        ttnn.multiply_(video_velocity, float(scheduler.step_coefficient(i)))
                        ttnn.add_(self._tt_video.value, video_velocity)
                        ttnn.multiply_(audio_velocity, float(audio_scheduler.step_coefficient(i)))
                        ttnn.add_(self._tt_audio.value, audio_velocity)
                    elif lcm_on_device:
                        for rows, velocity, schedule, held, capacity in (
                            (lcm_rows[0], video_velocity, scheduler, self._tt_video, caps.video_rows),
                            (lcm_rows[1], audio_velocity, audio_scheduler, self._tt_audio, caps.audio_rows),
                        ):
                            keep, gain, back = schedule.lcm_step_coefficients(i)
                            # Drawn as the host step draws it, and uploaded, while the device still computes
                            # the forward: neither costs clip time.
                            noise = schedule.lcm_noise(i, rows, sampler_noise)
                            ttnn.multiply_(velocity, gain)
                            if noise is None:
                                ttnn.add_(held.value, velocity)
                                continue
                            noise = from_torch(
                                self._pad_host_rows(back * noise, capacity).reshape(1, 1, capacity, -1),
                                device=self.mesh_device,
                            )
                            ttnn.multiply_(held.value, keep)
                            ttnn.add_(held.value, velocity)
                            ttnn.add_(held.value, noise)
                            ttnn.deallocate(noise)
                    else:
                        # The step's noise needs no model output: drawn here, video then audio as the step
                        # draws them, it costs no clip time while the device still computes the forward.
                        drawn = (
                            scheduler.lcm_noise(i, lcm_rows[0], sampler_noise),
                            audio_scheduler.lcm_noise(i, lcm_rows[1], sampler_noise),
                        )
                        for rows, velocity, schedule, noise, held, capacity in (
                            (lcm_rows[0], video_velocity, scheduler, drawn[0], self._tt_video, caps.video_rows),
                            (lcm_rows[1], audio_velocity, audio_scheduler, drawn[1], self._tt_audio, caps.audio_rows),
                        ):
                            output = local_device_to_torch(velocity).float().reshape(-1, rows.shape[-1])
                            rows.copy_(schedule.lcm_step(i, rows, output[: rows.shape[0]], sampler_noise, noise))
                            if i + 1 < len(timesteps):
                                held.update(
                                    self._pad_host_rows(rows, capacity).reshape(1, 1, capacity, -1),
                                    traced=traced,
                                    dtype=ttnn.bfloat16,
                                    device=self.mesh_device,
                                )
                    if i + 1 < len(timesteps):
                        upload_levels(i + 1)
                    ttnn.synchronize_device(self.mesh_device)
                    if ttnn.using_distributed_env():
                        ttnn.distributed_context_barrier()
                    if i == 0:
                        dram_probe.report(f"after step 1, rung {rung}")
                    t_step = time.time() - t_step
                    if i == 0:
                        t_first = t_step
                    else:
                        t_steady += t_step
                    on_event(DenoiseStep(step=i + 1, total=len(timesteps), sigma=float(t)))
            finally:
                if precompute_adaln_modulation:
                    transformer.release_modulation()
                if step_cache is not None:
                    step_cache.release()
                    ttnn.deallocate(valid_rows)
            if rows_pins:
                state.warm = True
            else:
                state.warm_table = True
            if step_cache is not None:
                self._log(f"step cache: reused {len(step_cache.cached_steps)} of {len(timesteps)} steps")
            steady_steps = max(len(timesteps) - 1, 1)
            self._log(
                f"denoise breakdown: preamble {t_preamble:.1f}s (rope {t_rope:.1f}s) | "
                f"first step {t_first:.1f}s | steady {t_steady:.1f}s over {steady_steps} steps "
                f"({t_steady / steady_steps * 1000:.0f} ms/step)"
            )

            ttnn.synchronize_device(self.mesh_device)
        if ttnn.using_distributed_env():
            ttnn.distributed_context_barrier()
        if lcm_rows is None or lcm_on_device:
            video_rows[num_cond:] = (
                local_device_to_torch(self._tt_video.value)
                .reshape(-1, video_rows.shape[-1])[:v_target]
                .to(video_rows.dtype)
            )
            audio_rows[num_cond_audio:] = (
                local_device_to_torch(self._tt_audio.value)
                .reshape(-1, audio_rows.shape[-1])[:a_target]
                .to(audio_rows.dtype)
            )
        else:  # the fp32 host rows, not the device's bf16 copy of them
            video_rows[num_cond:] = lcm_rows[0].to(video_rows.dtype)
            audio_rows[num_cond_audio:] = lcm_rows[1].to(audio_rows.dtype)

        # RuntimeError, not AssertionError: these are real failures of the loop, not caller errors, and
        # they must not be strippable by `python -O`.
        for name, current, anchors in (
            ("video", video_rows[:num_cond], anchor_rows),
            ("audio", audio_rows[:num_cond_audio], anchor_audio_rows),
        ):
            if anchors is None or torch.equal(current, anchors):
                continue
            changed = int((current != anchors).any(dim=-1).sum())
            raise RuntimeError(
                f"{changed} of {anchors.shape[0]} {name} conditioning rows changed during denoising; the "
                "loop's write mask is wrong and the conditioning is not being honoured"
            )

        return video_rows, audio_rows

    def _decode_video(
        self,
        vae: MiniMaxH3Vae,
        rows: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_condition_video_rows: int,
        on_frames: Callable[[np.ndarray], None] | None = None,
    ) -> torch.Tensor:
        """Decode the *target* rows. `fl2va`'s leading condition rows are dropped, not decoded --- they
        are the keyframe, which the caller already has. `on_frames` streams the yuv420 frames out.
        """
        latents = unpatchify_video_tokens(
            rows[num_condition_video_rows:],
            num_latent_frames,
            latent_height,
            latent_width,
            self.vae_config.latent_channels,
            self.patch_size,
        )
        latents = self._denormalize(latents, self.vae_config.latents_mean, self.vae_config.latents_std)
        vae.log_profile = self._log_generation
        if self.vae_output_type == "yuv420":
            # De-normalized, clamped and colour-converted on device; nothing left to do on host.
            return vae.decode(latents, output_type="yuv420", on_frames=on_frames)
        video = vae.decode(latents, output_type="float")
        if self.vae_output_type == "uint8":
            # `float_to_uint8` already applied *both* halves of the mapping on device: `proj_out`'s
            # fold put pixels in [-1, 1], and the cast then took [-1, 1] -> [0, 255]. So the decode
            # returns 0..255 and the only step left is the scale. Treating it as [-1, 1] here (as
            # `add(1).mul(0.5).clamp(0,1)` does) de-normalizes twice and saturates every pixel at or
            # above 1/255 to white -- measured mean 0.994 against a correct 0.345.
            return video.float().div_(255.0)
        # The VAE emits ImageNet-normalized RGB.
        video = self._denormalize(video.float(), MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD).clamp(0, 1)
        return video

    def _decode_video_host(
        self,
        vae: MiniMaxH3Vae,
        rows: torch.Tensor,
        num_latent_frames: int,
        latent_height: int,
        latent_width: int,
        num_condition_video_rows: int,
    ) -> torch.Tensor:
        """Host/reference twin of `_decode_video`, for isolating device-decode issues.

        Decodes on the CPU and always returns `(1, 3, F, H, W)` float in `[0, 1]`; `vae` is unused.
        """

        latents = unpatchify_video_tokens(
            rows[num_condition_video_rows:],
            num_latent_frames,
            latent_height,
            latent_width,
            self.vae_config.latent_channels,
            self.patch_size,
        )
        latents = self._denormalize(latents, self.vae_config.latents_mean, self.vae_config.latents_std)
        reference = self._prepare_host_vae(want_decoder=True)
        self._log(f"decoding {num_latent_frames} latent frame(s) on HOST (reference VAE decoder)")
        with torch.no_grad():
            video = reference.decode(latents).sample
        return self._denormalize(video.float(), MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD).clamp(0, 1)

    def _decode_audio(
        self,
        audio_decoder: MiniMaxH3AudioDecoder,
        rows: torch.Tensor,
        num_audio_latents: int,
        num_condition_audio_rows: int = 0,
    ) -> torch.Tensor:
        """Decode the *target* audio rows. `ref2va`'s leading reference rows are dropped, not decoded.

        The drop is not optional bookkeeping: `unpack_audio_tokens` reshapes to
        `(2, num_audio_latents, C)` and would silently mis-split a longer tensor, folding half a
        reference soundtrack into the left channel. It asserts nothing, so this parameter is the only
        thing standing between a ref2va request and a scrambled soundtrack.
        """
        if num_condition_audio_rows:
            rows = rows[num_condition_audio_rows:]
        expected = num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS
        assert rows.shape[0] == expected, f"expected {expected} target audio rows to decode, got {rows.shape[0]}"
        latents = unpack_audio_tokens(rows, num_audio_latents)
        latents = self._denormalize(latents, self.audio_config["latents_mean"], self.audio_config["latents_std"])
        with self._audio_ccl_transient():
            waveform = audio_decoder(latents, traced=self.trace_audio)
        # The audio VAE is mono and took the two stereo channels as two batch items.
        return waveform.float().permute(1, 0, 2)
