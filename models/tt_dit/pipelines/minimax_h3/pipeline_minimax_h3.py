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

import json
import os
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, fields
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
from ...models.transformers.minimax_h3.adaln_tilerow import DEFAULT_MAX_MIXED_TILES, tilerow_remap
from ...models.transformers.minimax_h3.agmm_config import AgmmMode, resolve_agmm_mode
from ...models.transformers.minimax_h3.attention_minimax_h3 import prepare_rope_tables
from ...models.transformers.minimax_h3.length_classes import uncovered_class_lengths
from ...models.transformers.minimax_h3.sol_attn import MiniMaxH3SolConfig
from ...models.transformers.minimax_h3.transformer_minimax_h3 import MiniMaxH3Transformer3DModel
from ...models.transformers.minimax_h3.vsa_prepass import MiniMaxH3VSAConfig, VSAPrepass
from ...models.vae.minimax_h3.vae_minimax_h3 import MiniMaxH3Vae, MiniMaxH3VaeConfig
from ...parallel.config import DiTParallelConfig, EncoderParallelConfig, ParallelFactor, VAEParallelConfig
from ...parallel.manager import CCLManager
from ...utils import dram_probe
from ...utils.conv3d import conv3d_blocking_hash
from ...utils.dbcache import DBCacheConfig
from ...utils.dbcache_runner import DBCache, ResidualForecaster
from ...utils.tensor import bf16_tensor, from_torch, local_device_to_torch, pad_single
from ...utils.tracing import StateTensor
from ..events import DenoiseStep, PipelineEventCallback, event_section, null_callback
from ..pipeline_api import PipelineAPIMixin
from ..residency import Shard
from .conditioning import MINIMAX_H3_PIXEL_MEAN as _MINIMAX_H3_PIXEL_MEAN
from .conditioning import MINIMAX_H3_PIXEL_STD as _MINIMAX_H3_PIXEL_STD
from .conditioning import encode_keyframes, keyframe_condition_noise
from .dbcache_minimax_h3 import DEFAULT_DBCACHE, MiniMaxH3CachedRequest, real_rows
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
    MINIMAX_H3_DEFAULT_ASPECT_RATIO,
    MINIMAX_H3_DURATIONS_S,
    MINIMAX_H3_MAX_DECODABLE_KEYFRAME_PATCHES,
    MINIMAX_H3_MAX_KEYFRAME_TOKENS,
    MINIMAX_H3_MAX_REFERENCE_PATCHES,
    MINIMAX_H3_MAX_TEXT_TOKENS,
    MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE,
    align_num_frames,
    decodable_canvases,
    get_num_frames,
    served_canvases,
    served_envelope,
    served_reference_image_sizes,
    validate_request,
)
from .references import (
    MINIMAX_H3_AUDIO_HOP,
    encode_references,
    prepare_references,
    reference_condition_shapes,
    reference_condition_spec,
)
from .scheduler import MiniMaxH3Scheduler
from .vsa_geometry import MiniMaxH3VSAGeometry, Segment, build_vsa_geometry, segments_from_layout, vsa_min_padded_len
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


_DBCACHE_ENV = "MINIMAX_H3_DBCACHE"
# Per-knob overrides of a DBCache config resolved from the env or the preset (not of a kwarg config).
_DBCACHE_KNOB_ENVS = {
    "MINIMAX_H3_DBCACHE_THRESHOLD": ("residual_diff_threshold", float),
    "MINIMAX_H3_DBCACHE_WARMUP": ("max_warmup_steps", int),
    "MINIMAX_H3_DBCACHE_MAX_CONTINUOUS": ("max_continuous_cached_steps", int),
    "MINIMAX_H3_DBCACHE_MAX_CACHED": ("max_cached_steps", int),
    "MINIMAX_H3_DBCACHE_FN": ("Fn_compute_blocks", int),
    "MINIMAX_H3_DBCACHE_TAYLOR": ("taylorseer_order", int),
}


def _resolve_dbcache(
    preset: Mapping, *, dbcache_config: DBCacheConfig | bool | None, path: _DenoisePath, hosts: int
) -> tuple[DBCacheConfig | None, str]:
    """kwarg (a `DBCacheConfig`, True for `DEFAULT_DBCACHE`, False for off) > MINIMAX_H3_DBCACHE=0|1 > the preset's
    `dbcache` flag. On from the env or the preset, the config is `DEFAULT_DBCACHE` with the MINIMAX_H3_DBCACHE_*
    knobs applied; a kwarg config takes no knobs.

    DBCache needs a single-host eager denoise: its steps run untraced and its difference readback sees only this
    host's shards. An explicit config on another path raises; a default resolved on there is turned off. Returns
    (config, source or reason) for the construction log."""
    where = f"{path.name} on {hosts} host(s)"
    supported = not path.trace_denoise and hosts == 1
    if dbcache_config is True:
        dbcache_config = DEFAULT_DBCACHE
    if isinstance(dbcache_config, DBCacheConfig):
        if not supported:
            raise ValueError(
                f"DBCache needs a single-host eager denoise, got {where}: its steps run untraced and its difference "
                "readback sees only this host's shards"
            )
        return dbcache_config, "kwarg"
    if dbcache_config is False:
        return None, "kwarg"
    if dbcache_config is not None:
        raise TypeError(f"dbcache_config must be a DBCacheConfig, True, False or None, got {dbcache_config!r}")
    raw = os.environ.get(_DBCACHE_ENV)
    if raw is not None:
        if raw not in ("0", "1"):
            raise ValueError(f"{_DBCACHE_ENV}={raw!r} must be '0' or '1'")
        on, source = raw == "1", f"from {_DBCACHE_ENV}"
    else:
        on, source = bool(preset.get("dbcache", False)), "preset"
    if not on:
        return None, source
    if not supported:
        return None, f"{source}, but DBCache needs a single-host eager denoise, got {where}"
    knobs = {
        field: cast(os.environ[env])
        for env, (field, cast) in _DBCACHE_KNOB_ENVS.items()
        if os.environ.get(env, "").strip()
    }
    return DEFAULT_DBCACHE.replace(**knobs), source


_DIT_FSDP_ENV = "MINIMAX_H3_DIT_FSDP"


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
MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 = (
    24064, 28416, 33536, 39680, 46848, 55296, 65280, 76800, 90368, 106496, 125440, 147712, 173824,
    204544, 240640, 283136, 326656,
)  # fmt: skip

# ref2va text-encoder pad targets below the prompt arena cap; the cap itself is always the top rung.
MINIMAX_H3_REF2VA_PRESENTATION_RUNGS = (1024, 4096, 8192, 16384, 32768)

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


def select_bucket(seq_len: int, ladder: tuple[int, ...]) -> int:
    """The smallest rung >= `seq_len`. The top rung is the admission cap: beyond it raises."""
    for rung in ladder:
        if seq_len <= rung:
            return rung
    raise ValueError(
        f"packed sequence length {seq_len} exceeds the top bucket {ladder[-1]} "
        f"(ladder {ladder}); shorten the request or deploy with a taller ladder"
    )


def _row_runs(rows: torch.Tensor) -> tuple[tuple[int, int], ...]:
    """Half-open `(start, stop)` runs of consecutive row indices."""
    rows = torch.unique(rows)
    breaks = torch.nonzero(rows[1:] != rows[:-1] + 1).flatten() + 1
    starts = torch.cat([rows[:1], rows[breaks]])
    stops = torch.cat([rows[breaks - 1], rows[-1:]]) + 1
    return tuple(zip(starts.tolist(), stops.tolist()))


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
    The dynamic-length pipeline keeps a single one, rebound at the live padded length per request."""

    rope_cos: StateTensor = field(default_factory=StateTensor)
    rope_sin: StateTensor = field(default_factory=StateTensor)
    adaln: StateTensor = field(default_factory=StateTensor)
    tsi: StateTensor = field(default_factory=StateTensor)
    assembly_idx: StateTensor = field(default_factory=StateTensor)
    adaln_tile_map: StateTensor = field(default_factory=StateTensor)
    adaln_expanded: StateTensor = field(default_factory=StateTensor)
    warm: bool = False
    # The rung's VSA pre-pass; each request writes its geometry into it in place, so the rung's trace replays.
    vsa_prepass: VSAPrepass | None = None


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
        "trace_audio": True,
        # DBCache with `DEFAULT_DBCACHE` (MINIMAX_H3_DBCACHE=0 renders uncached); see `_resolve_dbcache`.
        "dbcache": True,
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
        # As on the Blackhole 4x8.
        "dbcache": True,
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


def _is_host_rank() -> bool:
    return not ttnn.using_distributed_env() or int(ttnn.distributed_context_get_rank()) == 0


_TQDM_BAR_FORMAT = "\033[A\r\033[K{l_bar}{bar}{r_bar}\n"
# Decoder layers per warm-up encode: every layer has the same programs; the deepstack adds follow layers 0 to 2 and
# layer 3 is the first without one.
_PROMPT_WARM_LAYERS = 4


def _tqdm_spacer() -> None:
    sys.stderr.write("\n")
    sys.stderr.flush()


def build_ref2va_presentation_inputs(tokenizer, image_processor, video_processor, prompt: str, references: Sequence):
    """H3's token presentation of a `ref2va` request, and the vision patches behind it.

    Returns `(input_ids [1, L], token_tags [L], mm_token_type_ids [1, L], pixel_values, grid_thw)`,
    with the vision inputs concatenated in **presentation order** -- which is the whole reason this
    is not two separate tower calls. `merge_vision` consumes the tower's merged rows *in run
    order*, so image and video patches batched separately (images first, then videos) would land in
    the wrong rows for any request whose video reference precedes an image. Concatenating both here,
    in reference order, makes the tower's output already correct and removes the reordering step
    that could disagree with the layout.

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

    merge = image_processor.merge_size**2

    images = [reference.image for reference in references if reference.kind == "image"]
    image_patches, image_grids, image_token_counts = [], [], []
    if images:
        vision = image_processor(images=images, return_tensors="pt")
        image_grids = list(vision["image_grid_thw"])
        image_patches = split(vision["pixel_values"], image_grids)
        image_token_counts = [int(grid.prod()) // merge for grid in image_grids]

    videos = [reference for reference in references if reference.kind == "video"]
    video_patches, video_grids, video_block_token_counts = [], [], []
    if videos:
        sampled = [sample_reference_video_frames(reference.frames) for reference in videos]
        for reference, (_, block_timestamps) in zip(videos, sampled):
            reference.block_timestamps = block_timestamps
        vision = video_processor(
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
            ordered_patches.append(image_patches[image_index])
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


def ref2va_layout_from_inputs(
    prompt: str,
    references: Sequence,
    *,
    num_frames: int,
    height: int,
    width: int,
    tokenizer,
    image_processor,
    video_processor,
    spatial_compression_ratio: int,
    latent_channels: int,
    audio_sampling_rate: int,
    audio_latent_channels: int,
    patch_size: tuple[int, int, int] = (1, 2, 2),
) -> tuple[MiniMaxH3PackedSequence, tuple[int, int, int], tuple[Segment, ...]]:
    """The packed layout a ``ref2va`` request gets, computed on the host from its inputs alone.

    Same steps and order as ``MiniMaxH3Pipeline.__call__`` for ref2va -- ``prepare_references``, the token presentation,
    ``encode_references``, ``build_ref2va_packed_sequence`` -- except that the three encoders are shape-only stand-ins:
    a reference's latent geometry is a function of its pixel and sample counts (``encode_references`` reads it off the
    encoder outputs' shapes), and the layout depends on nothing else. No device, no VAE weights; the tokenizer and the
    Qwen3-VL image / video processors decide the conditioner rows exactly as in the pipeline.

    Returns ``(layout, video_grid, segments)``: the packed sequence, the target video's ``(t, h, w)`` token grid, and
    the segments VSA lays out (``segments_from_layout``), each reference video a region.
    """
    height, width = resolve_canvas_size(width, height)
    prepared, num_frames = prepare_references(
        references,
        num_frames,
        audio_sampling_rate,
        reference_resize_mode=MINIMAX_H3_SERVED_REFERENCE_RESIZE_MODE,
        target_height=height,
        target_width=width,
    )
    latent_height, latent_width = height // spatial_compression_ratio, width // spatial_compression_ratio
    num_latent_frames = video_latent_num_frames(num_frames)
    num_audio_latents = audio_latent_num_frames(num_frames)
    _, text_token_tags, *_ = build_ref2va_presentation_inputs(
        tokenizer, image_processor, video_processor, prompt, prepared
    )

    def video_moments(pixels: torch.Tensor) -> torch.Tensor:
        # 17n + 5 frames encode to 5n + 2 latent frames; a single frame (the image path) to one.
        frames = pixels.shape[2]
        latent_frames = 1 if frames == 1 else 5 * ((frames - 5) // 17) + 2
        h, w = pixels.shape[3] // spatial_compression_ratio, pixels.shape[4] // spatial_compression_ratio
        return torch.zeros(1, 2 * latent_channels, latent_frames, h, w)

    def audio_mean(waveform: torch.Tensor) -> torch.Tensor:
        # The padded encode length; encode_references trims to ceil(samples / hop) itself.
        return torch.zeros(waveform.shape[0], audio_latent_channels, waveform.shape[-1] // MINIMAX_H3_AUDIO_HOP)

    encode_references(
        prepared,
        encode_clip=video_moments,
        encode_video=video_moments,
        encode_audio=audio_mean,
        latents_mean=[0.0] * latent_channels,
        latents_std=[1.0] * latent_channels,
        audio_latents_mean=[0.0] * audio_latent_channels,
        audio_latents_std=[1.0] * audio_latent_channels,
        patch_size=patch_size,
        audio_latent_channels=audio_latent_channels,
        raw_pixels=True,
    )
    layout = build_ref2va_packed_sequence(
        text_token_tags, prepared, num_latent_frames, latent_height, latent_width, num_audio_latents, patch_size
    )
    p_t, p_h, p_w = patch_size
    video_grid = (num_latent_frames // p_t, latent_height // p_h, latent_width // p_w)
    return layout, video_grid, segments_from_layout(layout, reference_condition_spec(prepared), video_grid)


class MiniMaxH3Pipeline(PipelineAPIMixin):
    """`t2va` and `fl2va` on a Blackhole mesh. Build with `create_pipeline`."""

    # Whether the mesh preset's `dbcache` flag applies. `DEFAULT_DBCACHE` is the 50-step base model's recipe; the
    # few-step distilled subclasses turn it off and take DBCache only from the kwarg or MINIMAX_H3_DBCACHE=1.
    _dbcache_from_preset = True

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
        sol_config: MiniMaxH3SolConfig | None = None,
        dbcache_config: DBCacheConfig | bool | None = None,
    ) -> None:
        """`dynamic_length` serves every packed length up to `max_sequence_length` with one program set per
        length class (eager only). It is the 4x8 presets' default on both architectures; `_resolve_denoise_path` has
        the precedence (kwarg > MINIMAX_H3_DYNAMIC_LENGTH > preset) and how the bucketed kwargs keep that path.
        `agmm_mode` (`accurate` / `balanced`; kwarg > MINIMAX_H3_AGMM_MODE > `balanced`) picks that path's
        all-gather matmul pins. `precompute_adaln_modulation` projects every step's adaLN tables once at the start of a
        denoise instead of once a step; `trace_denoise` configs always project once a step. `ff1_output_dtype`
        (e.g. `ttnn.bfloat8_b`, lossy) is the DiT feed-forward's ff1 -> ff2 intermediate dtype (None: bfloat16).

        `encoder_dynamic_length` does the same for the prompt encoder; None turns it on with `dynamic_length` where
        the mesh preset enables it (the Blackhole 4x8 and 4x32), for t2va/fl2va only.

        `coresident` and `vae_residency_mode` override the mesh preset's `residency` (`MiniMaxH3Residency`) for this
        pipeline's task. A task that is not coresident ignores `vae_residency_mode`: loading the transformer already
        evicts the video VAE.

        `dbcache_config` skips the trailing blocks of steps whose leading blocks barely changed (DBCache); single-host
        eager denoise paths only. It is on by default on the 4x8 presets with `DEFAULT_DBCACHE`, the serving report's
        "balanced" Cache-DiT recipe (F1B0, threshold 0.12, warmup 4, at most 2 cached steps in a row, TaylorSeer
        order 1). A `DBCacheConfig` is used as given, True means `DEFAULT_DBCACHE` and False turns it off; None resolves MINIMAX_H3_DBCACHE=0|1, then
        the preset, and a config resolved that way takes the MINIMAX_H3_DBCACHE_THRESHOLD / _WARMUP /
        _MAX_CONTINUOUS / _MAX_CACHED / _FN / _TAYLOR overrides. MINIMAX_H3_DBCACHE=0 is the uncached reference
        render. A default resolved on for a traced or multi-host denoise is turned off; see `_resolve_dbcache`."""
        self.mesh_device = mesh_device
        # VSA (video sparse attention): None leaves the dense path untouched; a config runs the
        # whole packed sequence in VSA tile order, each ref2va reference video a region of its own.
        self.vsa_config = vsa_config
        # Sol-Attn: every DiT attention runs block-sparse; eager denoise paths only (bucketed or dynamic-length).
        self.sol_config = sol_config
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
        env_audio_t_shard = os.environ.get("MINIMAX_H3_AUDIO_T_SHARD")
        self.audio_t_shard = (
            env_audio_t_shard == "1" if env_audio_t_shard is not None else preset.get("audio_t_shard", False)
        )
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
        if sol_config is not None and self.trace_denoise:
            raise ValueError(
                f"Sol-Attn needs an eager denoise path, got {path.name}: its routing pre-pass uploads the request's "
                "length as host constants. Set trace_denoise=False"
            )
        self.dbcache_config, dbcache_source = _resolve_dbcache(
            preset if self._dbcache_from_preset else {},
            dbcache_config=dbcache_config,
            path=path,
            hosts=int(ttnn.distributed_context_get_size()) if ttnn.using_distributed_env() else 1,
        )
        self.agmm_mode = resolve_agmm_mode(agmm_mode)
        self.precompute_adaln_modulation = precompute_adaln_modulation
        self.ff1_output_dtype = ff1_output_dtype
        self.dit_fsdp, fsdp_source = _resolve_dit_fsdp(
            preset, dit_fsdp=dit_fsdp, task=task, dynamic_length=self.dynamic_length
        )
        source = f" (from {_DYNAMIC_LENGTH_ENV})" if path.dynamic_from_env else ""
        fsdp = "on" if self.dit_fsdp else "off"
        self._host_log(f"denoise path: {path.name}{source}; dit_fsdp: {fsdp} ({fsdp_source})")
        if self.dbcache_config is None:
            self._host_log(f"DBCache: off ({dbcache_source})")
        else:
            self._host_log(f"DBCache: {self.dbcache_config.strify()} ({dbcache_source})")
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
        self._force_bucket: int | None = None
        self._force_pad_to: int | None = None
        self._force_prompt_pad: int | None = None
        self._force_vision_pad: int | None = None
        self._warm_encoder_layers: int | None = None
        self._tt_video = StateTensor()
        self._tt_audio = StateTensor()
        self._tt_cond_video = StateTensor()
        self._tt_cond_audio = StateTensor()
        self._tt_video_out_idx = StateTensor()
        self._tt_audio_out_idx = StateTensor()
        self._tt_timestep = StateTensor()
        self._tt_endpoint_timestep = StateTensor()
        self._tt_modulation_row_indices = StateTensor()
        self._tt_logical_n = StateTensor()
        # True during `warmup`, whose output is discarded.
        self._warming = False
        # One repository holds both partitions -- `transformer/` for t2va/fl2va and
        # `transformer_ref/` for ref2va -- with byte-identical `config.json`, so only the
        # weights differ. Fixed at construction because each is 62 GB and switching would
        # mean a full reload.
        if task not in ("t2va", "ref2va"):
            raise ValueError(f"task must be 't2va' (also serves fl2va) or 'ref2va', got {task!r}")
        self.task = task
        self.transformer_subfolder = "transformer_ref" if task == "ref2va" else "transformer"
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
        self.bucket_ladder = tuple(bucket_ladder)
        validate_bucket_ladder(self.bucket_ladder, self.sp_factor * ttnn.TILE_SIZE)
        self.arena_caps = arena_caps or preset.get(f"{task}_arena_caps") or MiniMaxH3ArenaCaps.for_task(task)
        self.arena_caps.validate()
        self.presentation_ladder = tuple(
            rung for rung in MINIMAX_H3_REF2VA_PRESENTATION_RUNGS if rung < self.arena_caps.prompt
        ) + (self.arena_caps.prompt,)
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
        # The steps of the last denoise that DBCache skipped the trailing blocks of.
        self.last_cached_steps: list[int] = []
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
            dtype=ttnn.bfloat16,
            device_stitch=yuv,
            pixel_denorm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD) if unit_pixels else None,
            pixel_norm=(MINIMAX_H3_PIXEL_MEAN, MINIMAX_H3_PIXEL_STD),
            readback_uint8=self.vae_output_type == "uint8",
            waves_per_device=self.vae_waves_per_device,
        )
        self._vae.load_state(self._read_safetensors("vae"))
        self._build_vision_tower()
        self._build_audio_decoder()
        if self.task == "ref2va":
            self._build_audio_encoder()
        self._register_residency()

        if self.coresident:
            self._prepare_transformer()
        self._prepare_text_encoder()
        self._prepare_audio_decoder()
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
        dbcache_config: DBCacheConfig | bool | None = None,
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
        `agmm_mode` (`accurate` / `balanced`; kwarg > MINIMAX_H3_AGMM_MODE > `balanced`) picks the dynamic-length
        path's all-gather matmul pins. `precompute_adaln_modulation` (default on) projects the adaLN tables once a
        denoise instead of once a step; `trace_denoise` configs always project once a step. `ff1_output_dtype`: see
        `__init__`. `dbcache_config` (a `DBCacheConfig`, True for `DEFAULT_DBCACHE`, False for off, None:
        MINIMAX_H3_DBCACHE=0|1 > preset) is on by default on the 4x8 presets with `DEFAULT_DBCACHE`; see `__init__`.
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
            dbcache_config=dbcache_config,
            **subclass_kwargs,
        )

    def _read_config(self, subfolder: str) -> dict:
        path = self.weights_dir / subfolder / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"no {subfolder}/config.json under {self.weights_dir}")
        return {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}

    def _read_safetensors(self, subfolder: str) -> dict[str, torch.Tensor]:
        """A partition's weights, sharded or single-file. `transformer` and `vae` are sharded here."""
        from safetensors.torch import load_file

        directory = self.weights_dir / subfolder
        index = directory / "diffusion_pytorch_model.safetensors.index.json"
        state: dict[str, torch.Tensor] = {}
        if index.is_file():
            for shard in sorted(set(json.loads(index.read_text())["weight_map"].values())):
                state.update(load_file(str(directory / shard)))
        else:
            single = directory / "diffusion_pytorch_model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(f"no safetensors (sharded or single) under {directory}")
            state.update(load_file(str(single)))
        return state

    # ------------------------------------------------------------------ residency

    def _host_log(self, message: str) -> None:
        """Construction / prepare logs: host rank only, including during warmup."""
        if _is_host_rank():
            logger.info(message)

    def _log(self, message: str) -> None:
        """Generation logs: host rank, measured call only. Warmup is silent."""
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

    def _build_presentation(self, prompt: str, keyframes: Sequence[Image.Image]):
        """MiniMax-H3's token presentation, exactly as `encoders.py::encode_prompt` assembles it.

        Returns `(input_ids [1, L], token_tags [L], mm_token_type_ids [1, L], pixel_values, grid_thw)`.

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

    def _build_ref2va_presentation(self, prompt: str, references: Sequence):
        """H3's token presentation of a `ref2va` request; see `build_ref2va_presentation_inputs`."""
        return build_ref2va_presentation_inputs(
            self.tokenizer, self.image_processor, self.video_processor, prompt, references
        )

    def _prepare_text_encoder(self):
        """Make the on-device Qwen3-VL conditioner resident."""
        self.residency.load(self._text_encoder)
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
        self.residency.load(self._vision_tower)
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

        if references:
            input_ids, tags, type_ids, pixel_values, grid_thw, vision_kinds = self._build_ref2va_presentation(
                prompt, references
            )
        else:
            input_ids, tags, type_ids, pixel_values, grid_thw = self._build_presentation(prompt, keyframes)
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
        if has_vision and self.vision_patch_ladder is not None:
            num_patches = pixel_values.shape[0]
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
            vis_cos, vis_sin = tower.prepare_rope(grid_thw)
            p_patches, p_pos, (p_cos, p_sin), p_cu, logical = pad_patches_for_sp(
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
            real_tokens = logical // tower.spatial_merge_size**2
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
        return taps[0], tags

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

    def _build_transformer(self) -> MiniMaxH3Transformer3DModel:
        config = {k: v for k, v in self.transformer_config.items() if k not in ("rope_freq_dim", "rope_theta")}
        config["patch_size"] = tuple(config["patch_size"])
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
            ff1_output_dtype=self.ff1_output_dtype,
            vsa_config=self.vsa_config,
            sol_config=self.sol_config,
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
        self.residency.load(self._transformer)
        return self._transformer

    @property
    def patch_size(self) -> tuple[int, int, int]:
        return tuple(self.transformer_config["patch_size"])

    def _device_metadata(
        self, layout: MiniMaxH3PackedSequence, padded_len: int, vsa_geometry: MiniMaxH3VSAGeometry | None = None
    ) -> tuple[ttnn.Tensor, ttnn.Tensor]:
        """Rotary tables for the padded global sequence, sharded on SP the way the model fractures it.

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
        cos, sin = build_rope_tables(position_ids, rope_freq_dim=self.rope_freq_dim, rope_theta=self.rope_theta)
        cos, sin = prepare_rope_tables(cos, sin, self.transformer_config["attention_head_dim"])
        rotary_dim = cos.shape[-1]

        def seq_sharded(t):
            # tt_dit's own from_torch, not ttnn's: `mesh_axes` is the wrapper's mesh-distribution
            # spec, and the row axis is fractured on SP exactly as the model fractures the sequence.
            table = from_torch(
                t.reshape(1, 1, padded_len, rotary_dim),
                device=self.mesh_device,
                dtype=ttnn.float32,
                mesh_axes=[..., self.sp_axis, None],
                on_host=self.dynamic_length,  # tilized on the host: no device tilize keyed on the length
            )
            return ttnn.to_device(table, self.mesh_device) if self.dynamic_length else table

        return seq_sharded(cos), seq_sharded(sin)

    def _row_indices(self, values: torch.Tensor, padded_len: int) -> ttnn.Tensor:
        """A per-row index tensor, ROW_MAJOR uint32 (what `ttnn.embedding` takes, so no device typecast; the
        builders emit only values >= 0, so the bits equal int32's) and sharded on SP along the row axis."""
        pad = padded_len - values.shape[0]
        if pad:
            values = torch.cat([values, torch.zeros(pad, dtype=values.dtype)])
        return from_torch(
            values.to(torch.int32).reshape(1, 1, 1, padded_len),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, self.sp_axis],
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

    def _replicated_indices(self, values: torch.Tensor) -> ttnn.Tensor:
        """An index tensor, ROW_MAJOR uint32 and replicated -- `_row_indices` without the shard."""
        return from_torch(
            values.to(torch.int32).reshape(1, 1, 1, -1),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.Layout.ROW_MAJOR,
            mesh_axes=[..., None, None],
        )

    def _select_bucket(self, seq_len: int) -> int:
        """The rung this request pads to: `warmup`'s forced rung, else the smallest that fits."""
        if self._force_bucket is not None:
            rung = self._force_bucket
            if rung not in self.bucket_ladder:
                raise ValueError(f"forced bucket {rung} is not in the ladder {self.bucket_ladder}")
            if seq_len > rung:
                raise ValueError(f"forced bucket {rung} is smaller than the packed length {seq_len}")
            return rung
        return select_bucket(seq_len, self.bucket_ladder)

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
        condition_spec: Sequence[tuple[str, int, tuple[int, int, int] | None]],
        caps: MiniMaxH3ArenaCaps,
        l_len: int,
        a_len: int,
        v_len: int,
        rung: int,
        vsa_geometry: MiniMaxH3VSAGeometry | None = None,
    ) -> ttnn.Tensor:
        """Source-table row of each packed row: `[text | condition blocks | audio | video | pad]`.

        Pad rows point at source row 0 so the gathered content is finite. Under VSA the rows are in tile order.
        """
        src = self._assembly_source_offsets(caps)
        indices = torch.zeros(rung, dtype=torch.int32)
        indices[:l_len] = torch.arange(l_len)
        pos = l_len
        cursors = {"video": 0, "audio": 0}
        for modality, rows, _ in condition_spec:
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
        return self._replicated_indices(indices)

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
        target_grid: tuple[int, int, int],
        condition_spec: Sequence[tuple[str, int, tuple[int, int, int] | None]],
    ) -> MiniMaxH3VSAGeometry:
        """Select the request's rung (on the dynamic-length path its own padded length) and lay its VSA tiles out in
        it. Host only.

        Everything before the generated video is dense prefix -- `[text | condition keyframes | audio]` for t2va /
        fl2va, `[text | reference blocks | target audio]` for ref2va -- except each reference video, which is a
        region with its own top-k unless `ref_keep_rate` is None. Each dense run of one modality is its own 1D
        segment, so a chunk never mixes a reference's audio with its frames. The rung is the smallest that holds the
        tiles in whole tile slots.
        """
        if self.vsa_config.ref_keep_rate is None:
            condition_spec = ()
        segments = segments_from_layout(layout, condition_spec, target_grid)
        tile_size = self.vsa_config.tile_size
        min_len = vsa_min_padded_len(segments, self.sp_factor, tile_size)
        rung = self._select_bucket(min_len) if self.bucket_denoise else self._padded_length(min_len)
        geometry = build_vsa_geometry(segments, sp_factor=self.sp_factor, padded_len=rung, tile_size=tile_size)
        regions = [span for span in segments if isinstance(span, tuple)]
        self._log(
            f"VSA geometry: {geometry.n_regions} regions {regions} {geometry.n_real_tiles} tiles ({tile_size}-token) "
            f"in {geometry.n_blocks} blocks at rung {rung}"
        )
        return geometry

    # ------------------------------------------------------------------ decode

    def _register_residency(self) -> None:
        """Coresident tasks keep the text encoder and the transformer loaded; unless `vae_residency_mode` is "keep",
        the transformer evicts the video VAE, which reloads (or gathers its shards) on its next use. Untraced and with
        its stitcher / blender caches freed by an eviction hook, an offloaded VAE module releases no trace. Other
        tasks evict each stage before the next one loads; the VAE encoders and the audio VAE halves yield to the video
        VAE decoder, and the audio halves to the DiT. The vision tower is permanent."""
        transformer, text_encoder, decoder = self._transformer, self._text_encoder, self._vae.decoder
        vae_modules = list(self._vae.modules)
        audio = [m for m in (self._audio_encoder, self._audio_decoder) if m is not None]
        register = self.residency.register
        if self.coresident:
            evict_vae = self.vae_residency_mode != "keep"
            register(transformer, self._transformer_spec(), evicts=vae_modules if evict_vae else [])
            register(text_encoder, self._text_encoder_spec())
            for module in vae_modules:
                if not evict_vae:
                    register(module, self._vae_spec(module))
                elif self.vae_residency_mode == "shard_decoder" and module is decoder:
                    # Releases traces: its shards are allocated after the capture and live through the next replay.
                    register(module, self._vae_spec(module), mode=Shard(self.sp_axis, self.vae_ccl_manager))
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
        register(
            self._vision_tower,
            {
                "model_name": MODEL_NAME,
                "subfolder": "vision_tower",
                "parallel_config": self._vision_parallel_config,
                "mesh_shape": tuple(self.mesh_device.shape),
                "mesh_device": self.mesh_device,
                "get_torch_state_dict": lambda: load_minimax_h3_vision_state_dict(self.weights_dir / "text_encoder"),
                "create_cache": False,
            },
        )
        if self._audio_encoder is not None:
            register(self._audio_encoder, self._audio_encoder_spec())
        register(self._audio_decoder, self._audio_decoder_spec())

    def _transformer_spec(self) -> dict:
        # VSA adds the zero-init `to_gate_compress` weights, so it caches apart.
        vsa = "_vsa" if self.vsa_config else ""
        return {
            "model_name": MODEL_NAME,
            "subfolder": f"{self.transformer_subfolder}_{self._dit_weight_mode()}{vsa}",
            "parallel_config": self.dit_parallel_config,
            "mesh_shape": tuple(self.mesh_device.shape),
            "mesh_device": self.mesh_device,
            "get_torch_state_dict": lambda: self._read_safetensors(self.transformer_subfolder),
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
        }

    def _load_vae_module(self, module: Module) -> None:
        """`MiniMaxH3Vae.weight_loader`: make one VAE sub-model resident through `residency`."""
        from_host = not module.is_loaded() and not module.is_transiently_sharded()
        self.residency.load(module)
        if from_host and self.vae_residency_mode == "shard_decoder" and module is self._vae.decoder:
            # Shard and gather once at each host load, so the shard and gather programs compile with the load (the
            # warmup) rather than at the first request's decode.
            module.shard(self.sp_axis)
            module.gather(self.vae_ccl_manager)

    @property
    def vae(self) -> MiniMaxH3Vae:
        """The video VAE orchestrator, constructed at init; sub-models load on first use."""
        return self._vae

    def _build_audio_encoder(self) -> None:
        """The audio VAE's encoder half, for `ref2va` reference soundtracks.

        Only `ref2va` needs it -- `t2va` and `fl2va` never encode audio. Its state filter is the encoder's four
        prefixes, which is what keeps the load *strict*: `convert_minimax_h3_audio_state_dict` returns both halves,
        and a non-strict load would hide a renamed key.
        """
        config = self.audio_config
        t_factor = tuple(self.mesh_device.shape)[1] if self.audio_t_shard else 1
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
        self.residency.load(self._audio_encoder)
        return self._audio_encoder

    def _encode_keyframes(self, vae: MiniMaxH3Vae, keyframes: Sequence[Image.Image]) -> torch.Tensor:
        """Prepared keyframes to packed conditioning rows, via the device VAE encoder.

        `encode_keyframes` takes the encoder as an injected callable, so the device VAE plugs straight
        in. `encode_clip` is the keyframe entry point (T=1, taps=1).
        """
        return encode_keyframes(
            keyframes,
            vae.encode_clip,
            self.vae_config.latents_mean,
            self.vae_config.latents_std,
            self.patch_size,
            raw_pixels=True,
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
        self.residency.load(self._audio_decoder)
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

    @torch.no_grad()
    def __call__(
        self,
        prompt: str,
        *,
        image: Image.Image | None = None,
        last_image: Image.Image | None = None,
        references: Sequence[MiniMaxH3Reference] | None = None,
        num_frames: int | None = 124,
        aspect_ratio: tuple[int, int] | None = None,
        height: int | None = None,
        width: int | None = None,
        reference_resize_mode: str = "match",
        num_inference_steps: int = 50,
        seed: int = 0,
        on_event: PipelineEventCallback | None = None,
    ) -> MiniMaxH3Output:
        """`image` and/or `last_image` select `fl2va`; `references` selects `ref2va`; neither `t2va`.

        `reference_resize_mode` applies to ref2va image references; only `match` is served.

        Note that `fl2va` at a given seed does **not** reproduce `t2va` at that seed, even with a
        keyframe that contributes nothing: the conditioning noise is the first draw off the request
        generator and shifts the video and audio streams behind it. That is the reference's draw
        order.
        """
        on_event = on_event if on_event is not None else null_callback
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
            )
        if num_frames is None:
            raise ValueError("num_frames may only be left to the references, and only for ref2va")

        # 1. Setup: keyframes, canvas, frame alignment and the derived latent geometry.
        # EXIF-transpose and RGB before anything else. `prepare_keyframe_image` does neither, and both
        # matter: a phone photo carries its rotation in EXIF and would encode sideways, and a palette or
        # RGBA PNG would reach `normalize_keyframe_pixels`'s channel permute with the wrong channel
        # count. The reference's setup block does both here too.
        keyframe_anchors = tuple(anchor for anchor, k in (("first", image), ("last", last_image)) if k is not None)
        sources = [ImageOps.exif_transpose(k).convert("RGB") for k in (image, last_image) if k is not None]

        if height is not None:
            height, width = self._resolve_explicit_canvas(height, width)
        else:
            # A keyframe's own dimensions decide the canvas; `aspect_ratio` only applies to t2va.
            height, width = resolve_canvas_size(
                *(sources[0].size if sources else aspect_ratio or MINIMAX_H3_DEFAULT_ASPECT_RATIO)
            )
        ratio = self.vae_config.spatial_compression_ratio
        num_frames = align_num_frames(num_frames)
        latent_height, latent_width = height // ratio, width // ratio
        num_audio_latents = audio_latent_num_frames(num_frames)
        num_latent_frames = video_latent_num_frames(num_frames)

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

        # 2. Text (plus the vision block, for fl2va).
        with self._track_cache_misses(on_event, "encoder"):
            prompt_embeds, text_token_tags = self.encode_prompt(prompt, keyframes=keyframes)

        # Both schedules. Built here rather than after the layout because the keyframe step below needs
        # `scale_noise`, which takes its `t` at face value and works before `set_timesteps` -- but they
        # are set up fully so there is only one place that decides the schedule.
        scheduler, audio_scheduler = self._build_schedulers(num_inference_steps)

        # All noise for the request, off one generator, in the reference's draw order: conditioning
        # first, then video, then audio. The reference spreads these across two blocks -- the keyframe
        # VAE encoder draws the conditioning noise and `prepare_latents` draws the rest -- but the
        # observable contract is the order of the draws off one generator, and keeping them in one
        # function is what makes that order testable without a mesh.
        generator = torch.Generator().manual_seed(seed)
        condition_noise, video_rows, audio_rows = draw_request_latents(
            generator,
            condition_latent_shapes=((1, latent_height, latent_width),) * len(keyframes),
            latent_channels=self.vae_config.latent_channels,
            num_latent_frames=num_latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            num_audio_latents=num_audio_latents,
            audio_latent_channels=self.audio_config["latent_channels"],
            patch_size=self.patch_size,
        )

        # 3. Keyframe VAE encode, then noise-augment to t = 0.999. The reference's `vae_encoder` block,
        # in the reference's position: before `prepare_layout`, and before the DiT exists, so the
        # encoder gets its residency window uncontended.
        condition_rows = None
        if keyframes:
            # Every keyframe tile is exactly `tile_size` square: `split_tiles` returns `[tile_size] * n`
            # lengths unless one tile already covers the axis, and at 1344x768 neither does. So one
            # `(1, 256, 256)` encoder serves all 28 tiles, which is one wave on a 32-device mesh.
            with self._track_cache_misses(on_event, "vae_encode"):
                condition_rows = self._encode_keyframes(self._vae, keyframes)
                condition_rows = scheduler.scale_noise(condition_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, condition_noise)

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
        )

    @torch.no_grad()
    def _call_ref2va(
        self,
        prompt: str,
        *,
        references: Sequence[MiniMaxH3Reference],
        num_frames: int | None,
        aspect_ratio: tuple[int, int] | None,
        height: int | None,
        width: int | None,
        reference_resize_mode: str,
        num_inference_steps: int,
        seed: int,
        on_event: PipelineEventCallback,
    ) -> MiniMaxH3Output:
        """`ref2va`: an ordered list of references in, a video and its soundtrack out.

        The order of operations is the reference's and is not interchangeable. A reference's latent
        geometry is only known **after** it is encoded, and the packed layout is built from that
        geometry, so the VAE encode has to run before the layout -- unlike `fl2va`, where a keyframe's
        geometry is the target's by construction. The conditioning noise is then drawn at those
        resolved shapes, and it is the *first* draw off the request generator, ahead of the video and
        audio noise.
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
            height, width = resolve_canvas_size(*(aspect_ratio or MINIMAX_H3_DEFAULT_ASPECT_RATIO))
        ratio = self.vae_config.spatial_compression_ratio

        prepared, num_frames = prepare_references(
            references,
            num_frames,
            self.audio_sampling_rate,
            reference_resize_mode=reference_resize_mode,
            target_height=height,
            target_width=width,
        )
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

        # 2. Text, plus one vision block per image reference and one per merged frame pair of a video.
        with self._track_cache_misses(on_event, "encoder"):
            prompt_embeds, text_token_tags = self.encode_prompt(prompt, references=prepared)

        scheduler, audio_scheduler = self._build_schedulers(num_inference_steps)

        # 3. Reference VAE encode.
        has_visual = any(reference.kind != "audio" for reference in prepared)
        has_video = any(reference.kind == "video" for reference in prepared)
        has_audio = any(reference.has_audio for reference in prepared)
        vae = self._vae if has_visual else None
        audio_encoder = self._prepare_audio_encoder() if has_audio else None

        with (
            self._track_cache_misses(on_event, "vae_encode"),
            self.vae_ccl_manager.transient_ping_pong_buffers(),
            self._audio_ccl_transient(),
        ):
            condition_rows, audio_condition_rows = encode_references(
                prepared,
                encode_clip=(lambda pixels: vae.encode_clip(pixels)) if has_visual else None,
                encode_video=(lambda pixels: vae.encode(pixels)) if has_video else None,
                encode_audio=(lambda waveform: audio_encoder(waveform)[0]) if has_audio else None,
                latents_mean=self.vae_config.latents_mean,
                latents_std=self.vae_config.latents_std,
                audio_latents_mean=self.audio_config["latents_mean"],
                audio_latents_std=self.audio_config["latents_std"],
                patch_size=self.patch_size,
                audio_latent_channels=self.audio_config["latent_channels"],
                raw_pixels=True,
            )

        # 4. All the noise for the request, off one generator, in the reference's draw order:
        # conditioning first (one draw per VISUAL reference, at its own resolved shape), then video,
        # then audio. Drawn after the encode because only the encode knows those shapes.
        generator = torch.Generator().manual_seed(seed)
        condition_noise, video_rows, audio_rows = draw_request_latents(
            generator,
            condition_latent_shapes=reference_condition_shapes(prepared),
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
        if condition_rows is not None:
            condition_rows = scheduler.scale_noise(condition_rows, MINIMAX_H3_KEYFRAME_NOISE_AUG, condition_noise)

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
        condition_spec = reference_condition_spec(prepared)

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
        )

    def _build_schedulers(self, num_inference_steps: int) -> tuple[MiniMaxH3Scheduler, MiniMaxH3Scheduler]:
        """The video and audio schedules for one request."""
        scheduler = MiniMaxH3Scheduler(shift=self.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=self.audio_shift)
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
        """Per-step `[slots, width]` rows for `timestep` and `endpoint`; a None endpoint means the subclass folded it in."""
        return timestep.reshape(-1, 1), None if endpoint is None else endpoint.reshape(-1, 1)

    def _dbcache_request_config(self) -> DBCacheConfig:
        """`dbcache_config`; during `warmup`, forced to compute the forwards that form every TaylorSeer derivative and
        cache the next one, so the difference and the forecaster's programs are compiled before the first request."""
        config = self.dbcache_config
        if not self._warming:
            return config
        return config.replace(
            max_warmup_steps=ResidualForecaster.steps_to_fill(config.taylorseer_order),
            warmup_interval=1,
            residual_diff_threshold=float("inf"),
            max_cached_steps=-1,
            max_continuous_cached_steps=-1,
            steps_computation_mask=None,
        )

    def _diff_mask(self, padded_len: int, logical_n: int, vsa_geometry: MiniMaxH3VSAGeometry | None) -> ttnn.Tensor:
        """DBCache's `[1, 1, padded_len, 1]` difference mask, sharded on SP: 1 on real rows, 0 on pad rows, whose
        residual is not zero (they gather source row 0)."""
        mask = from_torch(
            real_rows(padded_len, logical_n, vsa_geometry).reshape(1, 1, padded_len, 1),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            mesh_axes=[..., self.sp_axis, None],
            on_host=True,
        )
        return ttnn.to_device(mask, self.mesh_device)

    def _before_step(self, transformer: MiniMaxH3Transformer3DModel, step: int) -> None:
        """Per-step model state a subclass swaps in ahead of forward `step`; nothing by default."""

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
        condition_spec: Sequence[tuple[str, int, tuple[int, int, int] | None]] | None = None,
    ) -> MiniMaxH3Output:
        """The half every task shares: denoise the packed sequence, then decode both modalities.

        `condition_spec` is the only thing the tasks differ by here, and only `ref2va` passes one.
        """
        transformer = self._prepare_transformer()
        if self.dynamic_length and self.resident_kv_gather_pair:
            self._bind_kv_gather_pair(transformer)
        dram_probe.report("after transformer load, before denoise")
        vsa_grid = None
        if self.vsa_config is not None:
            p_t, p_h, p_w = self.patch_size
            vsa_grid = (num_latent_frames // p_t, latent_height // p_h, latent_width // p_w)
        with self._track_cache_misses(on_event, "denoising"):
            video_rows, audio_rows = self._denoise(
                transformer,
                layout,
                prompt_embeds,
                video_rows,
                audio_rows,
                scheduler,
                audio_scheduler,
                condition_spec=condition_spec,
                on_event=on_event,
                vsa_grid=vsa_grid,
            )

        with self._track_cache_misses(on_event, "vae"):
            video = self._decode_video(
                self._vae, video_rows, num_latent_frames, latent_height, latent_width, layout.num_condition_video_rows
            )

        with self._track_cache_misses(on_event, "audio"):
            audio = self._decode_audio(
                self._prepare_audio_decoder(), audio_rows, num_audio_latents, layout.num_condition_audio_rows
            )
        dram_probe.report("end of request (after audio decode)")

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
        aspect_ratio: tuple[int, int] | None = None,
        rung_requests: Mapping[int, dict] | None = None,
    ) -> None:
        """
        Buffer allocation and, when tracing, trace capture. A bucketed pipeline compiles one program set
        per rung, a dynamic-length one warms its single set at the capacity point, the shortest request and
        one point per uncovered class; the legacy unbucketed pipeline has nothing bounded to warm.
        """
        if not (self.bucket_denoise or self.dynamic_length):
            return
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
        # Warmup generations decode audio untraced so every program is compiled before any trace
        # is captured; `_capture_audio` is the only place audio traces are taken.
        trace_audio = self.trace_audio
        self.trace_audio = False
        self._log_generation = False
        self._warming = True
        try:
            # The ladder walk goes first: it is the only stage that can run out of DRAM (each rung's
            # forced request binds the DiT's buffers and compiles its own decodes on the way), and on a
            # memory-tight mesh an OOM should surface minutes after launch, not after the compile-only
            # warms below have run for half an hour. Those only compile programs and cache a few MB of
            # filter constants, so the DRAM picture at each rung is the same either way.
            if self.dynamic_length:
                fitted = self._warm_denoise_envelope(prompt, generation_kwargs, overrides)
            else:
                fitted = self._warm_denoise_buckets(prompt, generation_kwargs, overrides)
            # Diagnostic mode (MINIMAX_H3_WARMUP_SKIP_DECODE_WARM=1): skip the decode length/canvas warms
            # (the audio length warm has hung on this mesh).
            if not _skip_decode_warm():
                if self.vae_output_type == "yuv420":
                    self._warm_vae_decode()
                self._warm_audio_decode()
            self._warm_prompt_encoder()
            # Every program is compiled by now; traces are captured last.
            self._capture_traces(prompt, fitted, overrides, trace_audio)
        finally:
            self.trace_audio = trace_audio
            self._log_generation = True
            self._warming = False

    def _warm_denoise_buckets(
        self, prompt: str, generation_kwargs: dict, overrides: Mapping[int, dict]
    ) -> dict[int, dict]:
        """Bind each rung's buffers. Returns the request that fit each rung, for `_capture_denoise`."""
        fitted: dict[int, dict] = {}
        shrunk = generation_kwargs
        host = _is_host_rank()
        bind_rungs = sorted(self.bucket_ladder, reverse=True)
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
        # Two points are one forward. DBCache computes the forwards that fill its forecaster and caches one more, as
        # `_dbcache_request_config` forces; a grid has one more point than forwards.
        if self.dbcache_config is None:
            num_inference_steps = 2
        else:
            num_inference_steps = ResidualForecaster.steps_to_fill(self.dbcache_config.taylorseer_order) + 2
        try:
            self(prompt, num_inference_steps=num_inference_steps, **generation_kwargs)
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
            self._vae.decode(latents, output_type="yuv420")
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
        if self.audio_ccl_manager is None or self.use_persistent_ccl_buffers or self.trace_audio:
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
        self._host_log(f"audio decode traces captured: {len(inputs)}")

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
        """Compile the transformer's pad of the prompt to its cap at every padded prompt length in
        `lengths`, strictly before trace capture.

        `prepare_static_sources` pads before the token refiner and the pad program is keyed on its
        input length, which the warmup generations do not visit exhaustively. `spec` is a real
        encoder output's, so the warmed programs are the served ones; a length at the cap is not
        padded.
        """
        cap = self.arena_caps.prompt
        for length in lengths:
            if length >= cap:
                continue
            rows = ttnn.allocate_tensor_on_device(
                ttnn.Shape((1, 1, length, spec.shape[-1])),
                spec.dtype,
                spec.layout,
                self.mesh_device,
                spec.memory_config,
            )
            ttnn.deallocate(pad_single(rows, dim=2, back=cap - length))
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
        traced_blocks = type(transformer)._traced_blocks
        tracers = traced_blocks._tracers_keyed.get(transformer, {})
        return any(key[0] == rung and tracer.trace_captured for key, tracer in tracers.items())

    def _denoise(
        self,
        transformer: MiniMaxH3Transformer3DModel,
        layout: MiniMaxH3PackedSequence,
        prompt_embeds: ttnn.Tensor,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        scheduler: MiniMaxH3Scheduler,
        audio_scheduler: MiniMaxH3Scheduler,
        condition_spec: Sequence[tuple[str, int, tuple[int, int, int] | None]] | None = None,
        on_event: PipelineEventCallback = null_callback,
        vsa_grid: tuple[int, int, int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Denoise in place. `video_rows` is `[condition rows | target rows]`, cond first, as the
        reference's `latents` is; `num_condition_video_rows` is 0 for `t2va`. `audio_rows` is the same
        shape for `ref2va`, whose reference soundtracks contribute audio condition rows.

        `condition_spec` is the conditioning region as `[(modality, rows, grid), ...]` in **packed order**,
        which is how the model wants it: `ref2va` interleaves the two modalities there, so the row
        counts alone cannot say where each block starts. `grid` is a reference video's token grid (a VSA
        region), None otherwise. Left out, it is derived as one `"video"` block covering the layout's video
        condition rows -- exactly `t2va` and `fl2va`.
        """
        num_cond = layout.num_condition_video_rows
        num_cond_audio = layout.num_condition_audio_rows
        if condition_spec is None:
            condition_spec = [("video", num_cond, None)] if num_cond else []
        spec_video = sum(rows for modality, rows, _ in condition_spec if modality == "video")
        spec_audio = sum(rows for modality, rows, _ in condition_spec if modality == "audio")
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

        vsa_geometry = self._vsa_geometry(layout, vsa_grid, condition_spec) if vsa_grid is not None else None
        if vsa_geometry is not None:
            rung = vsa_geometry.padded_len
        elif self.bucket_denoise:
            rung = self._select_bucket(layout.sequence_length)
        else:
            rung = self._padded_length(layout.sequence_length)
        self.last_seq_len = SeqLen(padded=rung, logical=layout.sequence_length)
        self._log(
            f"packed sequence {layout.sequence_length} -> bucket {rung}, "
            f"{rung // self.sp_factor} rows/device, {num_cond} condition rows"
        )

        timesteps = scheduler.timesteps
        audio_timesteps = audio_scheduler.timesteps
        endpoints = self._step_endpoints(scheduler, audio_scheduler)

        row_slot, slot_roles = build_slot_routing(layout, roles=self.adaln_slot_roles)
        row_adaln = adaln_indices(layout.token_tags, row_slot)
        if vsa_geometry is not None:
            row_slot = vsa_geometry.permute_metadata(row_slot)
            row_adaln = vsa_geometry.permute_metadata(row_adaln)

        state = self._buckets.setdefault(rung, _BucketState()) if self.bucket_denoise else self._request_state
        if vsa_geometry is not None and state.vsa_prepass is not None:
            # The routing runs one pass per region, so a trace holds that many passes: re-capture on a change.
            state.warm = state.warm and state.vsa_prepass.n_regions == vsa_geometry.n_regions
        traced = self.trace_denoise and state.warm
        if self.trace_denoise and not state.warm:
            self.release_traces()

        if vsa_geometry is not None:
            # The dynamic-length path keeps one pre-pass, built at the longest served length; a request's rows are
            # taken at run time.
            prepass_rung = self.max_sequence_length if self.dynamic_length else rung
            if state.vsa_prepass is None or state.vsa_prepass.rung != prepass_rung:
                state.vsa_prepass = VSAPrepass(
                    rung=prepass_rung,
                    sp_factor=self.sp_factor,
                    config=self.vsa_config,
                    num_heads=self.transformer_config["num_attention_heads"] // self.tp_factor,
                    head_dim=self.transformer_config["attention_head_dim"],
                    mesh_device=self.mesh_device,
                    ccl_manager=self.ccl_manager,
                    sp_axis=self.sp_axis,
                )
            state.vsa_prepass.update(vsa_geometry, traced=traced)
            transformer.set_vsa_prepass(state.vsa_prepass)

        t_rope = time.time()
        rope_cos, rope_sin = self._device_metadata(layout, rung, vsa_geometry)
        state.rope_cos.update(rope_cos, traced=traced)
        state.rope_sin.update(rope_sin, traced=traced)
        t_rope = time.time() - t_rope

        prompt_device = ttnn.reshape(prompt_embeds, (1, 1, prompt_embeds.shape[1], prompt_embeds.shape[2]))

        self._tt_cond_video.update(
            self._pad_host_rows(video_rows[:num_cond], caps.condition_video_rows).reshape(
                1, 1, caps.condition_video_rows, -1
            ),
            traced=traced,
            dtype=ttnn.bfloat16,
            device=self.mesh_device,
        )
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
                    condition_video_1BKC=self._tt_cond_video.value,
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
        ttnn.deallocate(prompt_device)
        dram_probe.report(f"after prepare_static_sources, rung {rung}")

        state.adaln.update(self._row_indices(row_adaln, rung), traced=traced)
        # The norms read their modulation through a per-tile-row map built once per request; a request with more
        # run-boundary tiles than the map has slots falls back to the per-token one-hot gather.
        tilerow_kwargs = {}
        padded_adaln = torch.cat([row_adaln, torch.zeros(rung - row_adaln.shape[0], dtype=row_adaln.dtype)])
        try:
            tile_map, expanded = tilerow_remap(
                padded_adaln,
                num_rows=len(slot_roles) * MINIMAX_H3_MODALITY_NUM,
                sp_factor=self.sp_factor,
                max_mixed_tiles=int(os.environ.get("MINIMAX_H3_ADALN_MIXED_TILES", DEFAULT_MAX_MIXED_TILES)),
            )
        except ValueError as err:
            self._log(f"adaLN tile-row map not used for this request ({err}); per-token gather instead")
            tile_map = None
        if tile_map is not None:
            state.adaln_tile_map.update(self._row_indices(tile_map, tile_map.shape[0]), traced=traced)
            state.adaln_expanded.update(self._row_indices(expanded, expanded.shape[0]), traced=traced)
            tilerow_kwargs = {
                "adaln_tile_map": state.adaln_tile_map.value,
                "adaln_expanded_indices": state.adaln_expanded.value,
            }
        state.tsi.update(self._row_indices(row_slot, rung), traced=traced)
        state.assembly_idx.update(
            self._assembly_indices(condition_spec, caps, l_len, a_target, v_target, rung, vsa_geometry), traced=traced
        )
        logical_n = vsa_geometry.logical_n if vsa_geometry is not None else layout.sequence_length
        self._tt_logical_n.update(self._logical_length(logical_n), traced=traced)
        audio_start = l_len + num_cond + num_cond_audio
        video_start = audio_start + a_target
        if self.sol_config is not None:
            # ref2va interleaves reference media between the text and audio rows, so its text + audio sink is no prefix.
            sink_ranges = (
                _row_runs(torch.cat([layout.text_indices, layout.audio_indices])) if self.task == "ref2va" else None
            )
            transformer.set_sol_request(
                padded_length=rung,
                logical_n=layout.sequence_length,
                sink_tokens=video_start,
                sink_ranges=sink_ranges,
            )
        self._tt_video_out_idx.update(
            self._output_indices(video_start, v_target, caps.video_rows, vsa_geometry), traced=traced
        )
        self._tt_audio_out_idx.update(
            self._output_indices(audio_start, a_target, caps.audio_rows, vsa_geometry), traced=traced
        )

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

        def upload_levels(levels: tuple[torch.Tensor, torch.Tensor | None]) -> bool:
            timestep, endpoint = self._timestep_rows(*levels)
            self._tt_timestep.update(
                timestep.reshape(1, 1, *timestep.shape), traced=traced, dtype=ttnn.float32, device=self.mesh_device
            )
            if endpoint is not None:
                self._tt_endpoint_timestep.update(
                    endpoint.reshape(1, 1, *endpoint.shape), traced=traced, dtype=ttnn.float32, device=self.mesh_device
                )
            return endpoint is not None

        has_endpoint = upload_levels(step_levels(0))
        # Every step's adaLN tables in one projection a block (one FSDP gather of its weight a denoise, not a step);
        # each forward then picks its step's rows by an embedding lookup. The stacked rows are padded to
        # ADALN_PREPARED_ROWS so the programs do not depend on the step count (the warmup compiles them). The
        # prepared table is freed after every request, which a trace replay cannot follow, so a trace_denoise
        # config projects once a step on every request, its untraced first one included.
        precompute_adaln_modulation = not self.trace_denoise and self.precompute_adaln_modulation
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

        request_inputs = dict(
            assembly_indices=state.assembly_idx.value,
            video_out_indices=self._tt_video_out_idx.value,
            audio_out_indices=self._tt_audio_out_idx.value,
            adaln_indices=state.adaln.value,
            timestep_indices=state.tsi.value,
            rope_cos=state.rope_cos.value,
            rope_sin=state.rope_sin.value,
            logical_n=self._tt_logical_n.value,
            pad_to=rung,
            **tilerow_kwargs,
        )
        dbcache = diff_mask = None
        if self.dbcache_config is not None:
            dbcache = DBCache(
                [MiniMaxH3CachedRequest(transformer, **request_inputs)],
                self._dbcache_request_config(),
                devices=[self.mesh_device],
                name="minimax_h3",
                dynamic_length=self.dynamic_length,
                row_capacity=self.kv_gather_capacity // self.sp_factor if self.dynamic_length else None,
            )
            diff_mask = self._diff_mask(rung, logical_n, vsa_geometry)

        if _is_host_rank():
            _tqdm_spacer()
        # Untraced only: a capture replays these buffers, so they must outlive it. The sync at the
        # end of the scope lands the last step's CCL traffic before the pairs are freed.
        transient = (
            self.ccl_manager.transient_ping_pong_buffers()
            if not (self.use_persistent_ccl_buffers or self.trace_denoise)
            else nullcontext()
        )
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
                    self._before_step(transformer, i)
                    step_inputs = dict(
                        video_1BVC=self._tt_video.value,
                        audio_1BAC=self._tt_audio.value,
                        timestep=self._tt_timestep.value,
                        **({"endpoint_timestep": self._tt_endpoint_timestep.value} if has_endpoint else {}),
                        **(modulation_row_indices(i) if precompute_adaln_modulation else {}),
                    )
                    try:
                        if dbcache is None:
                            video_velocity, audio_velocity = transformer(**request_inputs, **step_inputs, traced=traced)
                        else:
                            dbcache.start(0, traced=False, diff_mask=diff_mask, **step_inputs)
                            ((video_velocity, audio_velocity),) = dbcache.finish()
                    except RuntimeError as err:
                        if "Out of Memory" in str(err):
                            # The forward's locals are gone by now; this is the resident set that remains.
                            dram_probe.report(f"after OOM in step {i + 1}, rung {rung} (forward unwound)")
                        raise

                    ttnn.multiply_(video_velocity, float(scheduler.step_coefficient(i)))
                    ttnn.add_(self._tt_video.value, video_velocity)
                    ttnn.multiply_(audio_velocity, float(audio_scheduler.step_coefficient(i)))
                    ttnn.add_(self._tt_audio.value, audio_velocity)
                    if i + 1 < len(timesteps):
                        upload_levels(step_levels(i + 1))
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
            state.warm = True
            if dbcache is not None:
                self.last_cached_steps = dbcache.cached_steps
                diffs = {step: round(diff, 4) for step, diff in dbcache.diffs.items()}
                self._log(f"DBCache cached steps {self.last_cached_steps}; differences {diffs}")
            steady_steps = max(len(timesteps) - 1, 1)
            self._log(
                f"denoise breakdown: preamble {t_preamble:.1f}s (rope {t_rope:.1f}s) | "
                f"first step {t_first:.1f}s | steady {t_steady:.1f}s over {steady_steps} steps "
                f"({t_steady / steady_steps * 1000:.0f} ms/step)"
            )

            ttnn.synchronize_device(self.mesh_device)
        if ttnn.using_distributed_env():
            ttnn.distributed_context_barrier()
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
    ) -> torch.Tensor:
        """Decode the *target* rows. `fl2va`'s leading condition rows are dropped, not decoded --- they
        are the keyframe, which the caller already has.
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
        video = vae.decode(latents, output_type="yuv420" if self.vae_output_type == "yuv420" else "float")
        if self.vae_output_type == "yuv420":
            # De-normalized, clamped and colour-converted on device; nothing left to do on host.
            return video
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
