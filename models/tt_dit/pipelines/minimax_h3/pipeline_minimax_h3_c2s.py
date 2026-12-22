# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MiniMax-H3 `t2va` with the hooks of the C2S experiment ("Coarse-to-Sparse Diffusion", arXiv 2612.10446):
a request may run its denoise on a smaller latent grid, or as a list of stages with a latent grid and a sigma
list each. The released checkpoint is used as it is; nothing here changes the model.

The hooks live in `MiniMaxH3C2SMixin`, which sits first in the class list of six thin classes, one per
pipeline the method can run on: `MiniMaxH3C2SPipeline` (the base model), `MiniMaxH3C2STurboPipeline`,
`MiniMaxH3C2SHyperFlowPipeline`, `MiniMaxH3C2SFastPipeline`, `MiniMaxH3C2SFlashPipeline` and
`MiniMaxH3C2SPDDPipeline` (the distilled students: their own grid of sigma points, the paper's recipe for a
distilled model is the same step count and schedule). What differs per class:

- the default number of sigma points of a request without `num_inference_steps` is the class's own
  (`_c2s_default_num_inference_steps`: base 50, Turbo 5 or the HyperFlow header's 9, FastH3 5, Flash 7, PDD the
  export's forwards + 1); the plan is built on the schedule the class builds (`_build_schedulers`), so a stage may
  hold a single forward;
- a PDD student swaps one fused head block per forward and pre-scales the target rows by the first node sigmas
  once per request: the C2S class keys the block on the forward's index over the whole request and pre-scales on
  the first stage only (`_pdd_step_index`, `_pdd_prescale`);
- HyperFlow's two-time conditioning asks `_step_endpoints` once per `_denoise` call, i.e. per stage, with the
  stage's own sigma slice; the slices share their boundaries with the full grid, so every endpoint `r` stays on
  the student's grid. The first forward after an expansion runs at the aligned sigma by default (the paper's
  re-timing); `retime: false` on the request runs it at the student's own grid time instead. Flash (its own
  pruned checkpoint, the fused `(t, r)` time embedding made on the host by `_timestep_rows`) takes the same
  per-stage endpoints, `r = 1 - the next sigma of the stage's slice`;
- FastH3's video sparse attention (VSA) runs on the full-grid stage only (`vsa_grid` per stage, as the base
  `_denoise_and_decode` passes it for the whole request); the coarse stages run dense, with the pre-pass unbound
  first (the base binds it and never clears it). A request with C2S windows is refused on a pipeline with VSA:
  one mask source per forward. `MINIMAX_H3_VSA_SPARSITY=0` builds the Fast pipeline dense, which then takes
  windows like the base.

Keyframes (`image`, `last_image`: the base's fl2va) run in modes `stages` and `c2s`; `references` (ref2va) run in
mode `c2s` on the classes that serve the task (`c2s_references`: the base, HyperFlow, Flash and PDD classes; the
Fast and Turbo students take none); keyframes are refused in mode `fixed_grid` (it runs the base call at the small
canvas, which would encode the keyframe there) and references in every mode but `c2s` and `off`. What the base
does with a keyframe (`MiniMaxH3Pipeline.__call__`
steps 1-5): the first keyframe's own size decides the canvas, each keyframe is prepared for it (the first one
stretched, a later one cover-cropped), the conditioner puts one video-tagged vision block per keyframe ahead of
the prompt, the video VAE encodes each into one latent frame of packed rows, those rows are noise-augmented once
with the request's condition noise (the first draw off the request generator, before the video and the audio
draws) and packed as one anchor block per keyframe between the text and the audio rows; every forward sees them
in the `condition_video` AdaLN slot at timestep max(t, 0.999), the solver never writes them and the decode drops
them. Here, since the base call runs at the first stage's canvas, the mixin keeps the keyframes prepared at the
full canvas and hands those to the conditioner (`encode_prompt`) and to the VAE encoder (`_encode_keyframes`),
so the text stream and the full-grid rows are the plain request's; `_denoise_and_decode` takes the plain
request's augmented full-grid rows (the base's own when the first stage is the full grid, else the same
augmentation with the full-grid request's condition noise from `_baseline_noise`) and gives every stage its
anchor block at the stage grid (`c2s_minimax_h3.C2SKeyframeAnchors`: the DCT crop of the full-grid rows, the
operator of the coupled noise; a copy at the full grid), re-taken from the full-grid rows at every hand-over,
with the layout of the stage built with the same anchors (`build_packed_sequence(..., keyframe_anchors)`). The
window masks treat the anchor rows as prefix rows (dense both ways, as the model attends them), and the decode
drops the final grid's anchor count as the base does. Mode `off` with keyframes is the plain class's own call.

References (ref2va) in mode `c2s`: the base call runs the plain request at the FULL canvas (`_call_ref2va`:
prepare, present, encode, draw, lay out; `ctx.canvas` stays None, so nothing is snapped), `encode_prompt` keeps the
prepared references it is given (the objects `encode_references` then fills with their latent geometry), and
`_denoise_and_decode` takes the base call's rows apart: the augmented reference video rows and the prepared list
become `c2s_minimax_h3.C2SReferenceBlocks` (the same interface as the keyframe anchors: `layout_at`, `spec_at`,
`rows_at`, `num_rows` per stage grid), the target draw at the full grid is the baseline the coupled noise is cut
from, and the reference audio rows stay in front of the target audio through every stage (the base loop writes
only the target audio and checks the condition rows came back unchanged). Every stage's layout comes from
`build_ref2va_packed_sequence` with the prepared list at that stage's geometry (`ref_pool: "stage"`: images and
videos pooled to the stage grid with the keyframe DCT-crop operator, re-taken from the plain rows at every stage,
the plain rows back at the full-grid stage; `ref_pool: "none"`: the plain geometry and rows at every stage), its
`_denoise` call gets that geometry's `condition_spec`, and the decode drops the full-grid counts. Mode `off` with
references is the plain class's own call; the keyframe path is unchanged.

`__call__` takes one extra argument, `c2s=` (a dict or a `C2SRequest`; the modes and every key are documented
on `c2s_minimax_h3.C2SRequest`). How the modes run here:

- mode `off` (or no `c2s`): the plain class, untouched (the same `__call__`, schedule, endpoints and VSA path).
  Only time marks are taken, and a copy of the final latents when asked. The output is bit-identical to the
  plain class.
- mode `fixed_grid`: the base `__call__` runs with the small grid's canvas (it would otherwise snap any canvas
  back to the served one), so the noise is drawn at that grid and the layout comes from `build_packed_sequence`
  at that grid.
- modes `stages` and `c2s`: one base `_denoise` call per stage. Between stages the latents are on the host as
  float32 rows, go through a re-grid function (nothing when the grid does not change) and into the next stage;
  audio rows pass through unchanged and keep the request's audio schedule at the same forward indices. Mode
  `c2s` takes its stages from `c2s_schedule.build_plan` and grows the grid by SPEED's spectral noise expansion
  (`c2s_spectral.spectral_expand`), after which the stage's first forward runs at the aligned (higher) sigma.
  `delta=None` gives one full-grid stage and is bit-identical to mode `off`.

Window attention (every mode but `off`): a window is a host-made block mask (`c2s_mask`) read by
`ttnn.transformer.sparse_ring_sdpa`; it is uploaded once per (layout, window), kept in a cache on the pipeline,
and bound to the transformer in `_before_step`; a dense forward binds nothing, and every `_denoise` call ends
with nothing bound. Mode `off` never touches any of it. Needs the dynamic-length denoise path and a pipeline
built without `sol_config` (that backend would take the forward before the mask does) and without VSA.

Decode of a final grid below the full one (`decode=`): `auto` tries the VAE at the small canvas ("native")
and falls back to "dct_up" (noise-free DCT zero-pad of the latents to the full grid, decode at full size) when
that raises; `native` and `dct_up` force one; `none` skips both decodes.

Every output carries `c2s`, a report with per-forward wall times and one record per `_denoise` call.

What each base trap needed:
- `__call__` snaps an explicit canvas: `_resolve_explicit_canvas` is overridden while a C2S request is active.
- `_denoise` frees the prompt embeddings it is given: every stage but the last gets a device copy of them.
- `set_timesteps(sigmas=...)` refuses a list that stops above 0: stage schedulers get their fields set directly.
- the K/V gather pair is bound before the loop, as the base `_denoise_and_decode` does.
- the seed's generator is local to the base `__call__`: the seed is kept on the request context.
- draw order (video, then audio): with a smaller first grid the audio noise is drawn again the way the
  full-grid request draws it (`audio_noise="baseline"`), so it does not depend on the video grid.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import ImageOps

import ttnn

from ...models.transformers.minimax_h3.length_classes import length_class
from ...utils import dram_probe
from ..events import DenoiseStep, null_callback
from .c2s_channel_handover import make_coupled_expand_clean
from .c2s_mask import mask_bytes_per_chip, mask_cache_entries, normalise_window, quantise_windows
from .c2s_minimax_h3 import (
    C2SKeyframeAnchors,
    C2SPlannedStage,
    C2SReferenceBlocks,
    C2SRequest,
    audio_rows_from_latents,
    build_c2s_plan,
    coupled_initial_noise,
    coupled_noise_field,
    dct_resize_latents,
    enter_stages_at,
    keyframe_anchor_rows,
    keyframe_rows_per_frame,
    make_catchup,
    make_coupled_expand,
    make_fresh_expand,
    make_stage_scheduler,
    plan_c2s_stages,
    plan_stages,
    plan_table,
    request_stage_shape,
    request_windows,
    resolve_regrid,
    split_for_catchup,
    start_state_grid,
    summarize_times,
)
from .c2s_sparse_minimax_h3 import C2SSparseLayout, C2SWindowMaskCache, bind_window, dram_summary, routing_record
from .packing import (
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    align_num_frames,
    build_packed_sequence,
    patchify_video_latents,
    prepare_keyframe_image,
    resolve_canvas_size,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from .pipeline_minimax_h3 import MiniMaxH3Output, MiniMaxH3Pipeline, _is_host_rank, draw_request_latents
from .pipeline_minimax_h3_fast import FASTH3_NUM_GRID_POINTS, MiniMaxH3FastPipeline
from .pipeline_minimax_h3_flash import FLASH_DEFAULT_FORWARDS, MiniMaxH3FlashPipeline
from .pipeline_minimax_h3_pdd import MiniMaxH3PDDPipeline
from .pipeline_minimax_h3_turbo import LIGHTX2V_NUM_GRID_POINTS, MiniMaxH3HyperFlowPipeline, MiniMaxH3TurboPipeline
from .policy import MINIMAX_H3_DEFAULT_ASPECT_RATIO
from .references import reference_condition_shapes, resolve_num_frames
from .scheduler import MiniMaxH3Scheduler

# Window masks kept on the device at most (least recently used freed first), and the per-chip DRAM they may take
# together (`c2s_mask.mask_cache_entries`): at 14 heads a t2va mask (capacity 120,320 rows, nb_pad 256) is 29.4 MB,
# so 32 fit the budget as before; a ref2va mask (capacity 326,656 rows, nb_pad 640) is 183.5 MB, so 5 do. All the
# distinct windows of a planned request should stay resident from its warm pass to the next pass (`max_masks` on
# the request rounds the planned windows up to that many).
C2S_MAX_CACHED_MASKS = 32
C2S_MASK_CACHE_BUDGET_BYTES = 960_000_000

#: The base `MiniMaxH3Pipeline.__call__`'s default number of sigma points.
BASE_NUM_GRID_POINTS = 50


@dataclass
class MiniMaxH3C2SOutput(MiniMaxH3Output):
    """`MiniMaxH3Output` plus the C2S report. `video` is None when the request asked for no decode.

    `video_latents` is `(1, C, T, H, W)` float32, normalised, at the final stage's grid (before any `dct_up`);
    `audio_latents` is `(2, C, T_audio)` float32, normalised. Both None unless `return_latents`.
    """

    c2s: dict = field(default_factory=dict)
    video_latents: torch.Tensor | None = None
    audio_latents: torch.Tensor | None = None
    # With `dump_states`: one dict per kept state in order: `name`, `kind` ("first", "before", "after" or "at" a stage
    # change), `stage`, `forward`, `sigma`, `grid`, `video` (1, C, T, H, W); `audio` (2, C, T_audio) unless "after".
    states: list | None = None

    def save_states(self, directory: str | Path) -> list:
        """Write every kept state as `<name>_video.npy` (and `<name>_audio.npy`); returns one record per state."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        written = []
        for state in self.states or []:
            record = {key: state[key] for key in ("name", "kind", "stage", "forward", "sigma", "grid")}
            for part in ("video", "audio"):
                tensor = state.get(part)
                if tensor is None:
                    continue
                path = directory / f"{state['name']}_{part}.npy"
                array = tensor.detach().cpu().numpy()
                np.save(path, array)
                record[part] = {"file": str(path), "shape": list(array.shape), "dtype": str(array.dtype)}
            written.append(record)
        return written

    def save_latents(self, directory: str | Path) -> dict:
        """Write `video_latents.npy` and `audio_latents.npy`; returns their paths and shapes."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        written = {}
        for name, tensor in (("video", self.video_latents), ("audio", self.audio_latents)):
            if tensor is None:
                continue
            path = directory / f"{name}_latents.npy"
            array = tensor.detach().cpu().numpy()
            np.save(path, array)
            written[name] = {"file": str(path), "shape": list(array.shape), "dtype": str(array.dtype)}
        return written


@dataclass
class _StageRecord:
    """Time marks of one `_denoise` call."""

    index: int
    grid: tuple[int, int] | None
    seq_logical: int
    first_forward: int = 0
    video_sigmas: list[float] = field(default_factory=list)
    audio_sigmas: list[float] = field(default_factory=list)
    between: dict = field(default_factory=dict)
    t_start: float = 0.0
    t_end: float = 0.0
    before_marks: list[float] = field(default_factory=list)
    event_marks: list[float] = field(default_factory=list)
    cache_before: int = 0
    cache_after: int = 0
    seq_padded: int | None = None
    condition_rows: int = 0  # condition video rows (keyframe anchors, reference blocks) the call's layout held at this grid
    condition_audio_rows: int = 0  # condition audio rows (reference soundtracks and audio references; 0 for t2va, fl2va)
    failed: bool = False
    # One entry per forward when the request has attention windows: what was bound before that forward.
    attention: list[dict] = field(default_factory=list)
    # The VSA token grid this call ran with (a pipeline built with `vsa_config`), None = dense ring attention.
    vsa_grid: tuple[int, int, int] | None = None


class _C2SContext:
    """State of one request, held on the pipeline while its `__call__` runs."""

    def __init__(self, request: C2SRequest, prompt: str, seed: int) -> None:
        self.request = request
        self.prompt = prompt
        self.seed = seed
        self.canvas: tuple[int, int] | None = None  # stage-0 canvas the base __call__ must not snap
        self.full_canvas: tuple[int, int] | None = None  # the plain request's canvas (height, width)
        self.full_grid: tuple[int, int] | None = None
        self.grid: tuple[int, int] | None = None  # grid of the stage about to run
        # Keyframes (modes stages and c2s): the anchors in packed order, the EXIF-transposed RGB sources, the
        # keyframes prepared at the full canvas, their clean full-grid rows from the VAE encoder, and the anchors
        # of the stages once `_denoise_and_decode` has built them. All empty / None in mode off and for t2va.
        self.keyframe_anchors: tuple[str, ...] = ()
        self.keyframe_sources: list = []
        self.keyframes_full: list = []
        self.keyframe_rows_full: torch.Tensor | None = None
        self.keyframes: C2SKeyframeAnchors | None = None
        # References (mode c2s): the request's `MiniMaxH3Reference` list (non-empty = the reference path), the
        # prepared list the base call hands `encode_prompt` (its geometry resolved by the encode before
        # `_denoise_and_decode` runs), and the blocks of the stages once `_denoise_and_decode` has built them.
        self.references_in: list = []
        self.references: list = []
        self.reference_blocks: C2SReferenceBlocks | None = None
        self.num_latent_frames: int | None = None
        self.num_audio_latents: int | None = None
        self.base_video_sigmas: list[float] = []
        self.base_audio_sigmas: list[float] = []
        self.records: list[_StageRecord] = []
        self.current: _StageRecord | None = None
        self.pending: dict = {}
        self.video_latents: torch.Tensor | None = None
        self.audio_latents: torch.Tensor | None = None
        self.decode_mode: str | None = None
        self.decode_error: str | None = None
        self.audio_noise: str = "native"
        self.plan = None  # mode c2s: the C2SPlan, built before the base call (it decides the first grid)
        self.video_noise: str | None = None  # mode c2s: what the video noise really was
        self.noise_prep_s: float | None = None
        # Attention windows: one `(wt, wh, ww)` or None per forward of the request, or None = no window at all
        # (always None in mode off). `sparse_layout` is the mask layout of the `_denoise` call that is running.
        self.windows: list | None = None
        self.requested_windows: list | None = None  # before `max_masks` rounded them
        self.sparse_layout: C2SSparseLayout | None = None
        self.mask_cache_start: dict | None = None
        self.states: list = []  # `dump_states`: see MiniMaxH3C2SOutput.states
        self.start_info: dict | None = None  # `start`: what was loaded and where the request entered its schedule
        self.num_inference_steps: int | None = None  # sigma points the request runs (the class default if not given)
        self.t_call = 0.0
        self.t_done = 0.0

    @property
    def want_latents(self) -> bool:
        return self.request.return_latents or self.request.dump_dir is not None


class MiniMaxH3C2SMixin:
    """The C2S hooks, for a class list `(MiniMaxH3C2SMixin, <a MiniMaxH3 pipeline class>)`: `c2s=` requests
    (t2va in every mode; keyframes, fl2va, in modes `stages` and `c2s`; references, ref2va, in mode `c2s` on the
    classes with `c2s_references`). Mode `off` is the plain class's own path."""

    #: Whether a request in a C2S mode may run on a pipeline built with `vsa_config`: the full-grid stage then
    #: runs with the pipeline's VSA and every coarse stage dense (the Fast class; `vsa_coarse` on the request
    #: runs it on every stage); False refuses the request.
    c2s_vsa_full_grid = False
    #: Whether references (ref2va) may run in mode `c2s` on this class: the classes whose student serves the
    #: task (the base, HyperFlow, Flash, PDD); the Fast and Turbo classes take none.
    c2s_references = False

    def __init__(self, **kwargs) -> None:
        # Set before the base constructor: its warm-up already calls `self(...)`.
        self._c2s: _C2SContext | None = None
        self.last_c2s_report: dict | None = None
        self._c2s_mask_cache: C2SWindowMaskCache | None = None  # made by the first request with a window
        super().__init__(**kwargs)

    def _c2s_default_num_inference_steps(self) -> int:
        """Sigma points of a request that gives no `num_inference_steps`: what the plain class would run."""
        return BASE_NUM_GRID_POINTS

    # ------------------------------------------------------------------ the call

    @torch.no_grad()
    def __call__(self, prompt: str, *, c2s: C2SRequest | dict | None = None, **kwargs) -> MiniMaxH3Output:
        if self._warming or self._c2s is not None:
            # The base warm-up's forced generations (and anything nested) are plain base requests.
            if c2s is not None and C2SRequest.from_any(c2s).mode != "off":
                raise RuntimeError("a C2S request cannot run inside the warm-up or inside another request")
            return super().__call__(prompt, **kwargs)

        request = C2SRequest.from_any(c2s)
        ctx = _C2SContext(request, prompt, int(kwargs.get("seed", 0)))
        user_on_event = kwargs.get("on_event") or null_callback

        def on_event(event) -> None:
            if isinstance(event, DenoiseStep) and ctx.current is not None:
                ctx.current.event_marks.append(time.perf_counter())
            user_on_event(event)

        kwargs["on_event"] = on_event
        if request.mode != "off":
            references = kwargs.get("references")
            image, last_image = kwargs.get("image"), kwargs.get("last_image")
            if references is not None:
                # References (the base's ref2va): mode c2s only, on the classes whose student serves the task. The
                # base call runs the plain full-canvas request; `_denoise_and_decode` builds the stages from it.
                if request.mode != "c2s":
                    raise ValueError(
                        f"c2s mode {request.mode!r} serves t2va and fl2va only; references run in mode 'c2s' (or 'off')"
                    )
                if not self.c2s_references:
                    raise ValueError(
                        f"{type(self).__name__} takes no references in c2s mode {request.mode!r} (its student serves "
                        "t2va and fl2va only)"
                    )
                if image is not None or last_image is not None:
                    raise ValueError("references (ref2va) and image/last_image (fl2va) are different tasks")
                if request.start is not None:
                    raise ValueError(
                        "a 'start' state cannot go with references (the reference blocks come from the base call's rows)"
                    )
                ctx.references_in = list(references)
            elif image is not None or last_image is not None:
                if request.mode == "fixed_grid":
                    raise ValueError(
                        "c2s mode 'fixed_grid' serves t2va only: it runs the base call at the small canvas, which "
                        "would encode the keyframe there (modes 'stages' and 'c2s' take image and last_image)"
                    )
                if kwargs.get("aspect_ratio") is not None:
                    raise ValueError("aspect_ratio must not be set with a keyframe; the output follows the keyframe's shape")
                # The base's own setup (`MiniMaxH3Pipeline.__call__` step 1): one anchor per keyframe in packed
                # order, the sources EXIF-transposed and in RGB.
                ctx.keyframe_anchors = tuple(a for a, k in (("first", image), ("last", last_image)) if k is not None)
                ctx.keyframe_sources = [
                    ImageOps.exif_transpose(k).convert("RGB") for k in (image, last_image) if k is not None
                ]
            self._c2s_check_attention_backend(request.mode)
            # The class's own step count unless the request gives one (a student's grid, the base's 50).
            steps = kwargs.get("num_inference_steps")
            if steps is None:
                steps = self._c2s_default_num_inference_steps()
                kwargs["num_inference_steps"] = steps
            steps = int(steps)
            ctx.num_inference_steps = steps
            ratio = self.vae_config.spatial_compression_ratio
            height, width = kwargs.get("height"), kwargs.get("width")
            if (height is None) != (width is None):
                raise ValueError("pass both height and width, or neither")
            if height is not None:
                full_canvas = MiniMaxH3Pipeline._resolve_explicit_canvas(self, height, width)
            elif ctx.keyframe_sources:
                # The base's rule: the first keyframe's own size decides the canvas.
                full_canvas = resolve_canvas_size(*ctx.keyframe_sources[0].size)
            else:
                full_canvas = resolve_canvas_size(*(kwargs.get("aspect_ratio") or MINIMAX_H3_DEFAULT_ASPECT_RATIO))
            ctx.full_canvas = full_canvas
            ctx.full_grid = (full_canvas[0] // ratio, full_canvas[1] // ratio)
            # The keyframes at the full canvas, prepared as the base prepares them for that canvas (the first one
            # stretched, a later one cover-cropped): what the conditioner and the VAE encoder get, whatever canvas
            # the base call is given below (`encode_prompt` and `_encode_keyframes`).
            ctx.keyframes_full = [
                prepare_keyframe_image(k, full_canvas[0], full_canvas[1], stretch=(i == 0))
                for i, k in enumerate(ctx.keyframe_sources)
            ]
            if request.mode == "c2s":
                # The plan decides the first grid, so it is built here, on the sigmas the base call will build
                # again from the same arguments (`_denoise_and_decode` checks that they are the same values).
                num_frames = kwargs.get("num_frames", 124)
                if num_frames is None:
                    if not ctx.references_in:
                        raise ValueError("c2s mode 'c2s' needs num_frames")
                    # The base's rule: the one audio-bearing reference decides the generated length.
                    num_frames = resolve_num_frames(ctx.references_in, None, self.audio_sampling_rate)
                scheduler, _ = self._build_schedulers(steps)
                ctx.plan = build_c2s_plan(
                    request,
                    scheduler.sigmas,
                    video_latent_num_frames(align_num_frames(num_frames)),
                    ctx.full_grid,
                    (self.patch_size[1], self.patch_size[2]),
                    video_shift=scheduler.shift,
                )
                first_tokens = ctx.plan.stages[0].grid
                first = (first_tokens[1] * self.patch_size[1], first_tokens[2] * self.patch_size[2])
            else:
                first = request.first_grid
            if request.start is not None:
                # The base call builds the layout of the grid the start state is on (the noise it draws there
                # is replaced by the state in `_denoise_and_decode`).
                first = start_state_grid(
                    *request_stage_shape(
                        request,
                        ctx.plan,
                        steps - 1,
                        (self.patch_size[1], self.patch_size[2]),
                    ),
                    request.start.forward,
                )
            if first[0] > ctx.full_grid[0] or first[1] > ctx.full_grid[1]:
                raise ValueError(f"c2s grid {first} is larger than the request's full grid {ctx.full_grid}")
            if ctx.references_in:
                # The base call runs the plain FULL-canvas ref2va request (its reference preparation, encodes,
                # draws and layout are the baseline's); `_denoise_and_decode` moves the target noise to the first
                # stage's grid and builds every stage's layout itself. No canvas override (`ctx.canvas` stays None).
                ctx.canvas = None
            else:
                # The base __call__ derives everything (noise shape, layout) from the canvas, so the first stage's
                # grid goes in as its canvas; `_resolve_explicit_canvas` below keeps the base from snapping it.
                ctx.canvas = (first[0] * ratio, first[1] * ratio)
                kwargs.update(height=ctx.canvas[0], width=ctx.canvas[1], aspect_ratio=None)

        self._c2s = ctx
        ctx.t_call = time.perf_counter()
        try:
            output = super().__call__(prompt, **kwargs)
        finally:
            self._c2s = None
        ctx.t_done = time.perf_counter()

        report = self._c2s_report(ctx)
        self.last_c2s_report = report
        result = MiniMaxH3C2SOutput(
            video=output.video,
            audio=output.audio,
            sampling_rate=output.sampling_rate,
            num_frames=output.num_frames,
            fps=output.fps,
            video_format=output.video_format,
            c2s=report,
            video_latents=ctx.video_latents if ctx.want_latents else None,
            audio_latents=ctx.audio_latents if ctx.want_latents else None,
            states=ctx.states if request.dump_states else None,
        )
        if request.dump_dir is not None and _is_host_rank():
            report["latent_files"] = result.save_latents(request.dump_dir)
        return result

    def _c2s_check_attention_backend(self, mode: str) -> None:
        """Refuse a C2S mode on a pipeline whose attention backend would take the forward before a window mask:
        Sol-Attn always; VSA unless the class runs it on the full-grid stage (`c2s_vsa_full_grid`)."""
        if self.sol_config is not None:
            raise ValueError(
                f"c2s mode {mode!r} needs the dense ring attention: build the pipeline without sol_config "
                "(a bound pre-pass would take every forward before a window mask)"
            )
        if self.vsa_config is not None and not self.c2s_vsa_full_grid:
            raise ValueError(
                f"c2s mode {mode!r} on {type(self).__name__} needs the dense ring attention: build the pipeline "
                "without vsa_config (only the Fast class runs its VSA on the full-grid stage)"
            )

    def _resolve_explicit_canvas(self, height: int, width: int) -> tuple[int, int]:
        ctx = self._c2s
        if ctx is not None and ctx.canvas is not None:
            return ctx.canvas
        return super()._resolve_explicit_canvas(height, width)

    # ------------------------------------------------------------------ keyframes (modes stages and c2s), references (c2s)

    def encode_prompt(self, prompt: str, *, keyframes=(), references=()):
        """The base call hands over the keyframes it prepared at the first stage's canvas; the conditioner gets
        the ones prepared at the full canvas instead, so the text stream (one video-tagged vision block per
        keyframe, 1016 rows at 1344x768) is the plain request's. With references (the base's ref2va at the full
        canvas) the prepared list is kept on the context: `encode_references` fills its latent geometry in place
        right after, and `_denoise_and_decode` builds the stage layouts from it. Without `keyframes_full` or
        `references_in` (mode off, t2va, the warm-up): the base's own call, untouched."""
        ctx = self._c2s
        if ctx is not None and ctx.references_in and references:
            ctx.references = list(references)
        elif ctx is not None and ctx.keyframes_full and keyframes:
            if len(keyframes) != len(ctx.keyframes_full):
                raise RuntimeError(
                    f"the base call prepared {len(keyframes)} keyframes, the request holds {len(ctx.keyframes_full)}"
                )
            keyframes = ctx.keyframes_full
        return super().encode_prompt(prompt, keyframes=keyframes, references=references)

    def _encode_keyframes(self, vae, keyframes):
        """The VAE encode of the keyframes prepared at the full canvas: the plain request's clean full-grid rows
        (kept on the context for `_denoise_and_decode`). The base call gets back their DCT crop at the first stage's
        grid, so its own augmentation, layout and assertion go through unchanged; `_denoise_and_decode` drops that
        block and gives every stage the anchors it builds from the full-grid rows. Without `keyframes_full`: the
        base's own encode."""
        ctx = self._c2s
        if ctx is None or not ctx.keyframes_full:
            return super()._encode_keyframes(vae, keyframes)
        if len(keyframes) != len(ctx.keyframes_full):
            raise RuntimeError(
                f"the base call prepared {len(keyframes)} keyframes, the request holds {len(ctx.keyframes_full)}"
            )
        rows_full = super()._encode_keyframes(vae, ctx.keyframes_full)
        patch = self.patch_size
        count = len(ctx.keyframes_full)
        expected = count * keyframe_rows_per_frame(ctx.full_grid, (patch[1], patch[2]))
        if rows_full.shape[0] != expected:
            raise RuntimeError(
                f"the keyframe encode gave {rows_full.shape[0]} rows, {count} keyframe(s) at the full grid "
                f"{ctx.full_grid} make {expected}"
            )
        ctx.keyframe_rows_full = rows_full
        ratio = self.vae_config.spatial_compression_ratio
        first_grid = (ctx.canvas[0] // ratio, ctx.canvas[1] // ratio)
        return keyframe_anchor_rows(rows_full, count, ctx.full_grid, first_grid, self.vae_config.latent_channels, patch)

    # ------------------------------------------------------------------ time marks (every mode)

    def _before_step(self, transformer, step: int) -> None:
        ctx = self._c2s
        if ctx is not None and ctx.current is not None:
            if ctx.windows is not None and ctx.sparse_layout is not None:
                # Before the time mark: a mask's build and upload are not part of the forward's time.
                self._bind_step_window(ctx, transformer, step)
            ctx.current.before_marks.append(time.perf_counter())
        super()._before_step(transformer, step)

    # ------------------------------------------------------------------ attention windows (never in mode off)

    def _window_mask_cache(self) -> C2SWindowMaskCache:
        """The mask cache of this pipeline, made on first use; its entry count follows the mask size at the pipeline's
        capacity (`max_sequence_length`), so the resident masks stay inside `C2S_MASK_CACHE_BUDGET_BYTES` per chip."""
        if self._c2s_mask_cache is None:
            heads = self.transformer_config["num_attention_heads"] // self.tp_factor
            per_mask = mask_bytes_per_chip(self.max_sequence_length, self.sp_factor, heads)
            entries = mask_cache_entries(per_mask, C2S_MASK_CACHE_BUDGET_BYTES, C2S_MAX_CACHED_MASKS)
            self._c2s_mask_cache = C2SWindowMaskCache(self.mesh_device, self.sp_axis, max_entries=entries)
        return self._c2s_mask_cache

    def _request_windows(self, ctx: _C2SContext, stages: list[C2SPlannedStage]) -> list | None:
        """The window of every forward of the request (None = dense), or None when it has no window at all."""
        request = ctx.request
        forwards = sum(stage.num_forwards for stage in stages)
        windows = request_windows(request, ctx.plan, forwards)
        if windows is None:
            return None
        if self.vsa_config is not None:
            raise ValueError(
                "C2S attention windows cannot run on a pipeline built with vsa_config (one mask source per forward): "
                "leave eta and the attn_* keys out, or build the pipeline dense (MINIMAX_H3_VSA_SPARSITY=0)"
            )
        if not self.dynamic_length:
            raise ValueError("C2S attention windows need the dynamic-length denoise path")
        ctx.requested_windows = list(windows)
        if request.mode == "c2s" and request.eta is not None and request.max_masks is not None:
            patch_h, patch_w = self.patch_size[1], self.patch_size[2]
            for stage in stages:
                tokens = (ctx.num_latent_frames, stage.grid[0] // patch_h, stage.grid[1] // patch_w)
                span = slice(stage.first_forward, stage.first_forward + stage.num_forwards)
                windows[span] = quantise_windows(windows[span], tokens, request.max_masks)
        return windows

    def _sparse_layout(self, ctx: _C2SContext, layout) -> C2SSparseLayout:
        """The mask layout of the `_denoise` call about to run: its packed layout at the grid of `ctx.grid`."""
        patch_h, patch_w = self.patch_size[1], self.patch_size[2]
        return C2SSparseLayout.for_packed_sequence(
            layout,
            grid=(ctx.num_latent_frames, ctx.grid[0] // patch_h, ctx.grid[1] // patch_w),
            padded_rows=self._padded_length(int(layout.sequence_length)),
            sp_factor=self.sp_factor,
            max_sequence_length=self.max_sequence_length,
            heads=self.transformer_config["num_attention_heads"] // self.tp_factor,
        )

    def _bind_step_window(self, ctx: _C2SContext, transformer, step: int) -> None:
        """Bind the window of the forward about to run (a cached mask, a new one, or dense) and record it."""
        record = ctx.current
        forward = record.first_forward + step
        if forward >= len(ctx.windows):
            raise RuntimeError(f"forward {forward} has no window entry ({len(ctx.windows)} entries)")
        window = ctx.windows[forward]
        cache = self._window_mask_cache()
        t0 = time.perf_counter()
        skipped = None
        layout = ctx.sparse_layout
        tokens = (layout.h_tok, layout.w_tok)
        threshold = ctx.request.dense_above_for(tokens)
        if window is not None:
            if ctx.request.dense_grid(tokens):
                # Limits are given per grid and this grid has none: its forwards are dense, no mask is built.
                if normalise_window(window, layout.grid) is not None:
                    skipped = {
                        "window_not_used": list(window),
                        "window_kept_fraction": None,
                        "dense_reason": "grid not listed in attn_dense_above",
                    }
                window = None
            elif threshold is not None:
                kept = cache.kept_fraction(layout, window)
                if kept > threshold:
                    # The sparse op would be slower than the dense one here.
                    skipped = {
                        "window_not_used": list(window),
                        "window_kept_fraction": round(kept, 6),
                        "dense_reason": f"kept above {threshold:g}",
                    }
                    window = None
        routing = bind_window(transformer, layout, window, cache=cache, force_sparse=ctx.request.attn_force_sparse)
        bind_s = time.perf_counter() - t0
        entry = {"forward": forward, "sparse_op": routing is not None, **routing_record(routing), **(skipped or {})}
        if routing is not None:
            hit = bool(cache.last_hit)
            entry["mask_cache_hit"] = hit
            entry["mask_build_s"] = 0.0 if hit else round(routing["build_s"], 4)
            entry["mask_upload_s"] = 0.0 if hit else round(routing["upload_s"], 4)
        entry["bind_s"] = round(bind_s, 4)
        record.attention.append(entry)

    def _denoise(
        self, transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, **kwargs
    ):
        ctx = self._c2s
        if ctx is None:
            return super()._denoise(
                transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, **kwargs
            )
        pending, ctx.pending = ctx.pending, {}
        vsa_grid = kwargs.get("vsa_grid")
        record = _StageRecord(
            index=len(ctx.records),
            grid=ctx.grid,
            seq_logical=int(layout.sequence_length),
            first_forward=int(pending.get("first_forward", 0)),
            video_sigmas=[float(s) for s in scheduler.sigmas],
            audio_sigmas=[float(s) for s in audio_scheduler.sigmas],
            between=pending.get("between", {}),
            cache_before=self.mesh_device.num_program_cache_entries(),
            vsa_grid=None if vsa_grid is None else tuple(int(v) for v in vsa_grid),
        )
        ctx.records.append(record)
        ctx.current = record
        record.t_start = time.perf_counter()
        windowed = ctx.windows is not None
        if windowed:
            ctx.sparse_layout = self._sparse_layout(ctx, layout)
        try:
            result = super()._denoise(
                transformer, layout, prompt_embeds, video_rows, audio_rows, scheduler, audio_scheduler, **kwargs
            )
        except BaseException:
            record.t_end = time.perf_counter()
            record.failed = True
            ctx.current = None
            raise
        finally:
            if windowed:
                # Whatever the last forward bound, the model leaves this call dense.
                transformer.set_static_block_routing(None)
                ctx.sparse_layout = None
        record.t_end = time.perf_counter()
        ctx.current = None
        record.cache_after = self.mesh_device.num_program_cache_entries()
        record.seq_padded = int(self.last_seq_len.padded) if self.last_seq_len is not None else None
        record.condition_rows = int(layout.num_condition_video_rows)
        record.condition_audio_rows = int(layout.num_condition_audio_rows)
        return result

    # ------------------------------------------------------------------ latent capture (every mode)

    def _decode_video(self, vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows):
        ctx = self._c2s
        if ctx is not None and ctx.want_latents and ctx.video_latents is None:
            ctx.video_latents = unpatchify_video_tokens(
                rows[num_condition_video_rows:].clone(),
                num_latent_frames,
                latent_height,
                latent_width,
                self.vae_config.latent_channels,
                self.patch_size,
            )
        return super()._decode_video(
            vae, rows, num_latent_frames, latent_height, latent_width, num_condition_video_rows
        )

    def _decode_audio(self, audio_decoder, rows, num_audio_latents, num_condition_audio_rows=0):
        ctx = self._c2s
        if ctx is not None and ctx.want_latents and ctx.audio_latents is None:
            ctx.audio_latents = unpack_audio_tokens(rows[num_condition_audio_rows:].clone(), num_audio_latents)
        return super()._decode_audio(audio_decoder, rows, num_audio_latents, num_condition_audio_rows)

    # ------------------------------------------------------------------ fixed grid and stages

    def _baseline_noise(
        self, ctx: _C2SContext, num_latent_frames: int, num_audio_latents: int
    ) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """`(condition_noise, video_rows, audio_rows)` exactly as the full-grid request draws them at this seed:
        the same function, one generator, in the base's order: the keyframe condition noise first (one full-grid
        frame per keyframe; None without keyframes), then the video, then the audio."""
        generator = torch.Generator().manual_seed(ctx.seed)
        return draw_request_latents(
            generator,
            condition_latent_shapes=((1, ctx.full_grid[0], ctx.full_grid[1]),) * len(ctx.keyframe_anchors),
            latent_channels=self.vae_config.latent_channels,
            num_latent_frames=num_latent_frames,
            latent_height=ctx.full_grid[0],
            latent_width=ctx.full_grid[1],
            num_audio_latents=num_audio_latents,
            audio_latent_channels=self.audio_config["latent_channels"],
            patch_size=self.patch_size,
        )

    def _keep_state(
        self, ctx: _C2SContext, kind: str, stage, grid, sigma, video_latents, audio_rows, num_audio_latents
    ) -> None:
        """`dump_states`: remember one state (see `MiniMaxH3C2SOutput.states`). `video_latents` is kept by
        reference (nothing in the loop writes into it); the audio rows are copied."""
        part = getattr(stage, "part", "")
        prefix = "first" if kind == "first" else f"stage{stage.index:02d}{'_' + part if part else ''}_{kind}"
        ctx.states.append(
            {
                "name": prefix,
                "kind": kind,
                "stage": stage.index,
                "forward": stage.first_forward,
                "sigma": None if sigma is None else float(sigma),
                "grid": [int(grid[0]), int(grid[1])],
                "video": video_latents.to(torch.float32),
                "audio": None if audio_rows is None else unpack_audio_tokens(audio_rows.clone(), num_audio_latents),
            }
        )

    def _load_start_state(
        self, ctx: _C2SContext, video_rows, audio_rows, grid, num_latent_frames: int, num_audio_latents: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(video_rows, audio_rows)` of the request's `start` state, in place of the draws given. The files hold
        normalised latents in the layout of the pipeline's own dumps."""
        start = ctx.request.start
        video = torch.from_numpy(np.load(start.video, allow_pickle=False)).to(torch.float32)
        expected = (1, self.vae_config.latent_channels, num_latent_frames, grid[0], grid[1])
        if tuple(video.shape) != expected:
            raise ValueError(f"start video state {start.video} has shape {tuple(video.shape)}, expected {expected}")
        new_video_rows = patchify_video_latents(video, self.patch_size)
        if tuple(new_video_rows.shape) != tuple(video_rows.shape):
            raise RuntimeError(
                f"start video rows {tuple(new_video_rows.shape)} != the drawn rows {tuple(video_rows.shape)}"
            )
        ctx.start_info = {**ctx.request.start_settings(), "video_shape": list(video.shape), "audio": start.audio}
        if start.audio is None:
            return new_video_rows, audio_rows
        audio = torch.from_numpy(np.load(start.audio, allow_pickle=False)).to(torch.float32)
        expected_audio = (audio_rows.shape[0] // num_audio_latents, audio_rows.shape[1], num_audio_latents)
        if tuple(audio.shape) != expected_audio:
            raise ValueError(
                f"start audio state {start.audio} has shape {tuple(audio.shape)}, expected {expected_audio}"
            )
        new_audio_rows = audio_rows_from_latents(audio)
        if tuple(new_audio_rows.shape) != tuple(audio_rows.shape):
            raise ValueError(
                f"start audio state {start.audio} has shape {tuple(audio.shape)} = rows {tuple(new_audio_rows.shape)}, "
                f"the request's audio rows are {tuple(audio_rows.shape)}"
            )
        ctx.start_info["audio_shape"] = list(audio.shape)
        return new_video_rows, new_audio_rows

    def _c2s_stage_vsa_grid(self, ctx: _C2SContext, grid: tuple[int, int]) -> tuple[int, int, int] | None:
        """The VSA token grid of a stage on `grid`: the pipeline's VSA runs on the full-grid stage only (what the
        base `_denoise_and_decode` passes for a whole request), every smaller grid is dense, unless the request
        says `vsa_coarse` (then every stage takes it on its own grid; with references the regions come from the
        stage's `condition_spec`). None without VSA."""
        if self.vsa_config is None:
            return None
        if tuple(grid) != tuple(ctx.full_grid) and not ctx.request.vsa_coarse:
            return None
        p_t, p_h, p_w = self.patch_size
        return (ctx.num_latent_frames // p_t, grid[0] // p_h, grid[1] // p_w)

    def _reference_blocks(
        self, ctx: _C2SContext, layout, video_rows, condition_spec, grid, channels: int, patch
    ) -> C2SReferenceBlocks:
        """The reference blocks of the request from the base call's plain full-grid ref2va request: the prepared
        list `encode_prompt` captured (its geometry resolved by `encode_references`), the augmented reference video
        rows the base call packed in front of the target, checked against the layout's counts and `condition_spec`
        (the base's spec at the full grid must be the blocks' own)."""
        if not ctx.references:
            raise RuntimeError("the references of the request were not captured (`encode_prompt` did not run with them)")
        if tuple(grid) != tuple(ctx.full_grid):
            raise RuntimeError(f"the base call built grid {grid}; with references it must build the full grid {ctx.full_grid}")
        if condition_spec is None:
            raise RuntimeError("the base call gave no condition_spec for its ref2va request")
        num_cond = int(layout.num_condition_video_rows)
        blocks = C2SReferenceBlocks(
            tuple(ctx.references), video_rows[:num_cond].clone(), ctx.full_grid, channels, patch, pool=ctx.request.ref_pool
        )
        if blocks.num_rows(grid) != num_cond or blocks.num_audio_rows != int(layout.num_condition_audio_rows):
            raise RuntimeError(
                f"the reference blocks make {blocks.num_rows(grid)} video / {blocks.num_audio_rows} audio condition rows "
                f"at the full grid, the base call's layout has {num_cond} / {int(layout.num_condition_audio_rows)}"
            )
        if list(blocks.spec_at(grid)) != list(condition_spec):
            raise RuntimeError("the reference blocks' condition_spec at the full grid is not the base call's")
        ctx.reference_blocks = blocks
        return blocks

    def _denoise_and_decode(
        self,
        *,
        layout,
        prompt_embeds,
        video_rows,
        audio_rows,
        scheduler,
        audio_scheduler,
        num_inference_steps,
        num_latent_frames,
        latent_height,
        latent_width,
        num_audio_latents,
        on_event,
        condition_spec=None,
    ) -> MiniMaxH3Output:
        ctx = self._c2s
        if ctx is not None:
            ctx.grid = (latent_height, latent_width)
            ctx.num_latent_frames = num_latent_frames
            ctx.num_audio_latents = num_audio_latents
            ctx.base_video_sigmas = [float(s) for s in scheduler.sigmas]
            ctx.base_audio_sigmas = [float(s) for s in audio_scheduler.sigmas]
        if ctx is None or ctx.request.mode == "off":
            if ctx is not None:
                ctx.full_grid = (latent_height, latent_width)
                ctx.decode_mode = "full"
                ctx.audio_noise = "baseline"  # the base draw at the full grid is the baseline's
            return super()._denoise_and_decode(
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

        request = ctx.request
        patch = self.patch_size
        channels = self.vae_config.latent_channels
        grid = (latent_height, latent_width)
        num_cond = int(layout.num_condition_video_rows)
        num_cond_audio = int(layout.num_condition_audio_rows)
        baseline: tuple | None = None  # the full-grid request's draws at this seed, made once when something needs them

        def baseline_draw() -> tuple:
            nonlocal baseline
            if baseline is None:
                baseline = self._baseline_noise(ctx, num_latent_frames, num_audio_latents)
            return baseline

        # The condition blocks the stages carry, one interface for both kinds (`layout_at`, `spec_at`, `rows_at`,
        # `num_rows` per stage grid, `num_audio_rows`): the keyframe anchors of an fl2va request
        # (`C2SKeyframeAnchors`) or the reference blocks of a ref2va request (`C2SReferenceBlocks`); None for
        # t2va. The base call packed its condition block in front of the target rows at the grid it built; that
        # block is dropped here and `video_rows` is the target from now on. The audio rows keep the base call's
        # `[condition audio | target audio]` shape through every stage (`cond_audio` rows in front; the base
        # `_denoise` writes only the target audio and checks the condition rows came back unchanged).
        blocks = None
        cond_audio = 0
        if ctx.references_in:
            # References: the base call ran the plain full-grid request; its augmented reference rows, its
            # prepared list (geometry resolved) and its spec make the blocks, re-taken per stage grid.
            blocks = self._reference_blocks(ctx, layout, video_rows, condition_spec, grid, channels, patch)
            cond_audio = blocks.num_audio_rows
            video_rows = video_rows[num_cond:]
        elif condition_spec is not None or num_cond_audio:
            raise ValueError(
                f"c2s mode {request.mode!r}: the layout has reference conditioning rows but the request gave no references"
            )
        else:
            # Keyframes: the base call packed its anchor block at this grid in front of the target rows. The stages
            # carry instead the anchors re-taken at every grid from the rows of the plain full-grid request.
            if bool(num_cond) != bool(ctx.keyframe_anchors):
                raise RuntimeError(f"the layout has {num_cond} condition rows, the request has anchors {ctx.keyframe_anchors}")
            if ctx.keyframe_anchors:
                expected = len(ctx.keyframe_anchors) * keyframe_rows_per_frame(grid, (patch[1], patch[2]))
                if num_cond != expected:
                    raise RuntimeError(f"expected {expected} keyframe anchor rows at grid {grid}, the layout has {num_cond}")
                if ctx.keyframe_rows_full is None:
                    raise RuntimeError("the keyframes were not encoded at the full grid (`_encode_keyframes` did not run)")
                if grid == ctx.full_grid:
                    # The base call's own rows: encoded at the full grid, augmented with its condition noise.
                    rows_full = video_rows[:num_cond].clone()
                else:
                    # The rows the full-grid request carries: the full-canvas encode, augmented once with that
                    # request's condition noise (the first draw at this seed), by the base's own operator.
                    rows_full = scheduler.scale_noise(
                        ctx.keyframe_rows_full, MINIMAX_H3_KEYFRAME_NOISE_AUG, baseline_draw()[0]
                    )
                blocks = C2SKeyframeAnchors(ctx.keyframe_anchors, rows_full, ctx.full_grid, channels, patch)
                ctx.keyframes = blocks
                video_rows = video_rows[num_cond:]
        # The text tags of the base call's layout: every stage layout is built with them.
        text_token_tags = layout.token_tags[layout.text_indices]

        def stage_layout(stage_grid: tuple[int, int]):
            """The packed layout of a stage on `stage_grid`: t2va from `build_packed_sequence`; with condition blocks
            from the blocks object (fl2va: the anchors with their full-grid times; ref2va: `build_ref2va_packed_sequence`
            with the prepared list at that grid's geometry, pooled or not per `ref_pool`)."""
            if blocks is None:
                return build_packed_sequence(
                    text_token_tags, num_latent_frames, stage_grid[0], stage_grid[1], num_audio_latents, patch
                )
            return blocks.layout_at(stage_grid, text_token_tags, num_latent_frames, num_audio_latents)

        coupled_expand = None
        fresh_expand = make_fresh_expand()
        if request.mode == "c2s":
            plan = ctx.plan
            if [float(s) for s in scheduler.sigmas] != list(plan.sigmas) or plan.full_grid[0] != num_latent_frames:
                raise RuntimeError("the C2S plan was built on another schedule or frame count than the base call's")
            t_noise = time.perf_counter()
            first_grid = (plan.stages[0].grid[1] * patch[1], plan.stages[0].grid[2] * patch[2])

            def coupled_from(full_video_rows: torch.Tensor, crop_grid: tuple[int, int]) -> torch.Tensor:
                """The noise on `crop_grid` as the coupled crop of the full-grid draw; sets the coupled expansion
                (the whole field, so every later stage expands from it)."""
                nonlocal coupled_expand
                full_noise = unpatchify_video_tokens(full_video_rows, num_latent_frames, *ctx.full_grid, channels, patch)
                noise_field = coupled_noise_field(full_noise)
                if request.handover_channel is not None:
                    # Clean-part hand-over: gains per channel and frequency on `x - sigma * Z`, the noise untouched.
                    coupled_expand = make_coupled_expand_clean(
                        noise_field, request.handover_channel, restart_sigma=request.handover_restart_sigma
                    )
                else:
                    coupled_expand = make_coupled_expand(noise_field, gains, ctx.seed)
                return patchify_video_latents(coupled_initial_noise(noise_field, crop_grid), patch)

            if ctx.references_in:
                # The base call built the full grid: its target draw is the baseline's video noise and its audio rows
                # the baseline's audio (reference audio rows in front). The stages start at the plan's first grid
                # (a `start` state is refused with references, so the crop is always the first stage's).
                if first_grid == grid:
                    ctx.video_noise = "baseline (the base draw at the full grid)"
                else:
                    gains = request.handover_gains()
                    if request.noise == "coupled":
                        video_rows = coupled_from(video_rows, first_grid)
                        ctx.video_noise = "coupled (DCT of the base call's full-grid draw)"
                    else:
                        # What the base would draw at the first grid: the reference condition noise first, at the
                        # plain request's shapes, then the video at that grid (the audio draw stays the base call's).
                        _, video_rows, _ = draw_request_latents(
                            torch.Generator().manual_seed(ctx.seed),
                            condition_latent_shapes=reference_condition_shapes(blocks.prepared),
                            latent_channels=channels,
                            num_latent_frames=num_latent_frames,
                            latent_height=first_grid[0],
                            latent_width=first_grid[1],
                            num_audio_latents=num_audio_latents,
                            audio_latent_channels=self.audio_config["latent_channels"],
                            patch_size=patch,
                        )
                        fresh_expand = make_fresh_expand(gains, ctx.seed)
                        ctx.video_noise = "fresh (first grid: seed after the condition draws; expansion into stage k: seed + 10000 * k)"
                    # From here on the request is on the first stage's grid, with that stage's layout.
                    grid = first_grid
                    layout = stage_layout(grid)
            elif grid == ctx.full_grid:
                # One full-grid stage: the base draw is the baseline's noise, video and audio. Nothing to do.
                ctx.video_noise = "baseline (the base draw at the full grid)"
            else:
                _, full_video_rows, audio_rows = baseline_draw()
                # The hand-over gains of the request (None = SPEED's expansion as it is); the spectra file is read here.
                gains = request.handover_gains()
                if request.noise == "coupled":
                    # Cropped to the grid the base call built: the first stage's grid, or with a `start` state the
                    # grid that state is on (`__call__`); `_load_start_state` replaces the crop by the state, so it
                    # must have the state's shape (the plan's first grid would not, once the start is past stage 0).
                    video_rows = coupled_from(full_video_rows, grid)
                    ctx.video_noise = "coupled (DCT of the baseline's full-grid noise)"
                else:
                    # `video_rows` already is a draw at the first grid from torch.Generator().manual_seed(seed).
                    fresh_expand = make_fresh_expand(gains, ctx.seed)
                    ctx.video_noise = "fresh (first grid: seed; expansion into stage k: seed + 10000 * k)"
            ctx.noise_prep_s = round(time.perf_counter() - t_noise, 4)
            stages: list[C2SPlannedStage] = plan_c2s_stages(
                plan,
                audio_scheduler.sigmas,
                coupled_expand if coupled_expand is not None else fresh_expand,
                (patch[1], patch[2]),
            )
        else:
            stages = plan_stages(request, scheduler.sigmas, audio_scheduler.sigmas)
        if request.mode == "c2s":
            ctx.audio_noise = "baseline"  # set above, with the video noise
        elif request.audio_noise == "baseline" and grid != ctx.full_grid:
            audio_rows = baseline_draw()[2]
            ctx.audio_noise = "baseline"
        else:
            # At the full grid the base draw already is the baseline's.
            ctx.audio_noise = "baseline" if grid == ctx.full_grid else "native"

        # `stages` is the whole request; `run_stages` is what runs (all of it unless the request has a `start`).
        # A `start` state replaces the draws made above (video and, when it brings one, audio).
        run_stages = stages
        start_sigma = None
        if request.start is not None:
            run_stages, start_grid, start_sigma = enter_stages_at(stages, request.start.forward)
            if start_grid != grid:
                raise RuntimeError(f"the base call built grid {grid}, the start state is on {start_grid}")
            if abs(start_sigma - request.start.sigma) > 1e-6:
                raise ValueError(
                    f"'start' says the state is at sigma {request.start.sigma}, but forward {request.start.forward} "
                    f"of this request starts from sigma {start_sigma}"
                )
            video_rows, audio_rows = self._load_start_state(
                ctx, video_rows, audio_rows, grid, num_latent_frames, num_audio_latents
            )
            ctx.start_info.update(
                {"grid": list(grid), "sigma_schedule": start_sigma, "stages_run": [stage.index for stage in run_stages]}
            )
        elif stages[0].grid != grid:
            raise RuntimeError(f"the base call built grid {grid}, the first stage wants {stages[0].grid}")
        for stage in stages:
            if stage.grid[0] > ctx.full_grid[0] or stage.grid[1] > ctx.full_grid[1]:
                raise ValueError(f"stage {stage.index} grid {stage.grid} is larger than the full grid {ctx.full_grid}")
        if request.mode == "c2s" and request.handover_catchup > 0.0 and coupled_expand is not None:
            # Every stage that starts with an expansion is cut after its first forward; the catch-up runs there.
            run_stages = split_for_catchup(
                run_stages,
                coupled_expand,
                make_catchup(coupled_expand, request.handover_catchup, band=request.handover_catchup_band),
                grid,
            )
        # Resolved before any device work, so a plan with a missing re-grid fails at once: one entry per stage that
        # runs, from the grid before it (for the first stage: the grid the request starts on, see `start`).
        previous_grids = [grid] + [stage.grid for stage in run_stages[:-1]]
        regrids = [
            resolve_regrid(stage.regrid, previous, stage.grid) if (position > 0 or stage.grid != previous) else None
            for position, (previous, stage) in enumerate(zip(previous_grids, run_stages))
        ]
        ctx.windows = self._request_windows(ctx, stages)
        if ctx.windows is not None:
            ctx.mask_cache_start = self._window_mask_cache().size()

        transformer = self._prepare_transformer()
        if self.dynamic_length and self.resident_kv_gather_pair:
            self._bind_kv_gather_pair(transformer)
        dram_probe.report("after transformer load, before denoise")

        # The schedule's first sigma: 1.0 for the base grid; a student's ladder may start just below it (FastH3's
        # 0.999 raw), where the base call still runs its first forward on the plain noise draw.
        first_sigma = float(scheduler.sigmas[0])
        if request.dump_states:
            self._keep_state(
                ctx,
                "first",
                run_stages[0],
                grid,
                first_sigma if start_sigma is None else start_sigma,
                unpatchify_video_tokens(video_rows.clone(), num_latent_frames, *grid, channels, patch),
                audio_rows[cond_audio:],
                num_audio_latents,
            )

        with self._track_cache_misses(on_event, "denoising"):
            t_previous = time.perf_counter()
            last_sigma = start_sigma
            # The sigma the latents are at: the schedule's first sigma (pure noise) before the first forward, then the
            # last sigma of the stage that ran, or what a re-grid that re-times them returned. Every stage has to
            # start exactly there.
            state_sigma = first_sigma if start_sigma is None else float(start_sigma)
            for position, stage in enumerate(run_stages):
                between: dict = {}
                regrid = regrids[position]
                if position > 0 or regrid is not None:
                    dump_s = 0.0
                    if request.dump_states and regrid is None:
                        # A stage change without a re-grid (the same grid goes on): keep the state once.
                        t_dump = time.perf_counter()
                        self._keep_state(
                            ctx,
                            "at",
                            stage,
                            grid,
                            last_sigma,
                            unpatchify_video_tokens(video_rows.clone(), num_latent_frames, *grid, channels, patch),
                            audio_rows[cond_audio:],
                            num_audio_latents,
                        )
                        dump_s = time.perf_counter() - t_dump
                    t0 = time.perf_counter()
                    if regrid is not None:
                        latents = unpatchify_video_tokens(video_rows, num_latent_frames, *grid, channels, patch)
                        if request.dump_states:
                            self._keep_state(
                                ctx, "before", stage, grid, last_sigma, latents, audio_rows[cond_audio:], num_audio_latents
                            )
                        result = regrid(
                            latents,
                            src_grid=grid,
                            dst_grid=stage.grid,
                            sigma_from=last_sigma,
                            sigma_to=float(stage.video_sigmas[0]),
                            generator=torch.Generator().manual_seed(ctx.seed + 10000 * stage.index),
                            stage_index=stage.index,
                        )
                        if isinstance(result, tuple):
                            # (latents, sigma the latents are now at): the stage must start exactly there, unless
                            # the plan does not re-time (then the model is told the stage's scheduled sigma and
                            # the latents sit at the aligned one the plan recorded).
                            latents, regrid_sigma = result
                            between["regrid_sigma"] = float(regrid_sigma)
                            expected = float(stage.video_sigmas[0]) if stage.retimed else float(stage.aligned_sigma)
                            if abs(float(regrid_sigma) - expected) > 1e-6:
                                raise ValueError(
                                    f"stage {stage.index}: the re-grid left the latents at sigma "
                                    f"{float(regrid_sigma)}, but the stage expects {expected} "
                                    f"({'its sigma list starts there' if stage.retimed else 'the aligned sigma of its plan'})"
                                )
                            if stage.retimed:
                                state_sigma = float(regrid_sigma)
                            else:
                                state_sigma = float(stage.video_sigmas[0])
                                between["model_sigma"] = state_sigma
                            between["retimed"] = stage.retimed
                        else:
                            latents = result
                        expected = (1, channels, num_latent_frames, *stage.grid)
                        if tuple(latents.shape) != expected:
                            raise ValueError(
                                f"stage {stage.index}: the re-grid returned {tuple(latents.shape)}, expected {expected}"
                            )
                        latents = latents.to(torch.float32)
                        video_rows = patchify_video_latents(latents, patch)
                        if request.dump_states:
                            self._keep_state(
                                ctx,
                                "after",
                                stage,
                                stage.grid,
                                float(stage.video_sigmas[0]),
                                latents,
                                None,
                                num_audio_latents,
                            )
                        gain_info = getattr(regrid, "last_gain", None)
                        if gain_info:
                            between["gain"] = dict(gain_info)
                        catchup_info = getattr(regrid, "last_catchup", None)
                        if catchup_info:
                            between["catchup"] = dict(catchup_info)
                    t1 = time.perf_counter()
                    if stage.grid != grid:
                        # The stage's layout at its grid, with its condition blocks (none for t2va): keyframe anchors
                        # whose row count follows the grid and whose time stays the text length / the last frame;
                        # reference blocks at the grid's pooled geometry (or the plain one with ref_pool none).
                        layout = stage_layout(stage.grid)
                    t2 = time.perf_counter()
                    if position > 0:
                        # The first stage that runs still has the base call's transformer.
                        transformer = self._prepare_transformer()
                        if self.dynamic_length and self.resident_kv_gather_pair:
                            self._bind_kv_gather_pair(transformer)
                    t3 = time.perf_counter()
                    between.update(
                        {
                            "regrid_s": round(t1 - t0, 4),
                            "layout_s": round(t2 - t1, 4),
                            "prepare_s": round(t3 - t2, 4),
                            "regrid": None if regrid is None else getattr(regrid, "__name__", str(regrid)),
                            "from_grid": list(grid),
                            "to_grid": list(stage.grid),
                            "sigma_from": last_sigma,
                            "sigma_to": float(stage.video_sigmas[0]),
                            "plan_stage": stage.index,
                        }
                    )
                    if request.dump_states:
                        between["dump_s"] = round(dump_s, 4)
                    grid = stage.grid
                between["since_previous_s"] = round(time.perf_counter() - t_previous, 4)
                stage_sigma = float(stage.video_sigmas[0])
                if abs(state_sigma - stage_sigma) > 1e-6:
                    # A stage list with a gap or an overlap would otherwise run the model at the wrong noise level.
                    raise ValueError(
                        f"stage {stage.index}: the latents are at sigma {state_sigma}, but the stage's sigma list "
                        f"starts at {stage_sigma} (a stage starts where the one before it ended, or where its "
                        "re-grid put the latents)"
                    )
                ctx.grid = grid
                # VSA (a pipeline built with it) on the full-grid stage only; a coarse stage runs dense, with the
                # pre-pass a previous call bound taken off the model first (the base never clears it).
                vsa_grid = self._c2s_stage_vsa_grid(ctx, grid)
                if self.vsa_config is not None and vsa_grid is None:
                    transformer.set_vsa_prepass(None)
                ctx.pending = {"first_forward": stage.first_forward, "between": between}
                # `_denoise` frees the prompt embeddings it is given after the text refiner: every stage but the
                # last gets a device copy, so the embeddings are encoded once per request.
                last = position == len(run_stages) - 1
                # With condition blocks the call's rows are `[blocks at this grid | target]`, as the base packs an
                # fl2va or ref2va request; the blocks come from the plain request's full-grid rows (pooled per grid
                # for references with ref_pool stage), never from the state a re-grid produced. The call's
                # `condition_spec` is the blocks' at this grid (None for keyframes: the base derives one block from
                # the layout). The base `_denoise` checks the condition rows came back unchanged.
                stage_rows = video_rows if blocks is None else torch.cat([blocks.rows_at(grid), video_rows])
                stage_rows, audio_rows = self._denoise(
                    transformer,
                    layout,
                    prompt_embeds if last else ttnn.clone(prompt_embeds),
                    stage_rows,
                    audio_rows,
                    make_stage_scheduler(MiniMaxH3Scheduler, self.video_shift, stage.video_sigmas),
                    make_stage_scheduler(MiniMaxH3Scheduler, self.audio_shift, stage.audio_sigmas),
                    condition_spec=None if blocks is None else blocks.spec_at(grid),
                    on_event=on_event,
                    vsa_grid=vsa_grid,
                )
                video_rows = stage_rows if blocks is None else stage_rows[blocks.num_rows(grid) :]
                t_previous = time.perf_counter()
                last_sigma = state_sigma = float(stage.video_sigmas[-1])

        if ctx.want_latents:
            ctx.video_latents = unpatchify_video_tokens(video_rows.clone(), num_latent_frames, *grid, channels, patch)
            ctx.audio_latents = unpack_audio_tokens(audio_rows[cond_audio:].clone(), num_audio_latents)

        video = None
        audio = None
        if request.decode == "none":
            ctx.decode_mode = "none"
        else:
            at_full = grid == ctx.full_grid
            # Decoded as the base decodes an fl2va / ref2va request: the final grid's condition block in front,
            # dropped by its count (`_decode_video` decodes the target rows only); the audio decode drops the
            # reference audio rows by their count.
            decode_rows = video_rows if blocks is None else torch.cat([blocks.rows_at(grid), video_rows])
            decode_cond = 0 if blocks is None else blocks.num_rows(grid)
            if at_full or request.decode in ("auto", "native"):
                try:
                    with self._track_cache_misses(on_event, "vae"):
                        video = self._decode_video(
                            self._vae, decode_rows, num_latent_frames, grid[0], grid[1], decode_cond
                        )
                    ctx.decode_mode = "full" if at_full else "native"
                # The VAE refuses a canvas its tile plan cannot cover with an AssertionError (its decode asserts).
                except Exception as error:  # noqa: BLE001 - any failure of the untried canvas means "fall back"
                    if at_full or request.decode == "native":
                        raise
                    ctx.decode_error = f"{type(error).__name__}: {error}\n{traceback.format_exc()}"[-4000:]
                    logger.warning(
                        f"C2S: VAE decode at the {grid[0]}x{grid[1]} latent canvas failed "
                        f"({type(error).__name__}); decoding a DCT-upsampled copy at full size instead"
                    )
            if video is None:
                latents = unpatchify_video_tokens(video_rows, num_latent_frames, *grid, channels, patch)
                upsampled = dct_resize_latents(latents, *ctx.full_grid)
                rows_up = patchify_video_latents(upsampled, patch)
                with self._track_cache_misses(on_event, "vae"):
                    video = self._decode_video(
                        self._vae, rows_up, num_latent_frames, ctx.full_grid[0], ctx.full_grid[1], 0
                    )
                ctx.decode_mode = "dct_up"
            with self._track_cache_misses(on_event, "audio"):
                audio = self._decode_audio(self._prepare_audio_decoder(), audio_rows, num_audio_latents, cond_audio)
        dram_probe.report("end of request (after audio decode)")

        self._log(f"program cache misses: {self.last_program_cache_misses}")
        yuv = self.vae_output_type == "yuv420"
        if video is None:
            num_frames = 0
        else:
            num_frames = video.shape[0] if yuv else video.shape[2]
        return MiniMaxH3Output(
            video=video,
            audio=audio,
            sampling_rate=self.audio_sampling_rate,
            num_frames=num_frames,
            video_format="yuv420" if yuv else "rgb_float",
        )

    # ------------------------------------------------------------------ the report

    def _c2s_report(self, ctx: _C2SContext) -> dict:
        """Per-forward wall times and one record per `_denoise` call.

        A forward's time runs from the loop's `_before_step` to its `DenoiseStep` event: the forward, both
        solver updates, the next step's timestep upload and the device sync. `step_delta_s` is the base e2e
        test's measure, the gap between consecutive `DenoiseStep` events inside a stage."""
        stages = []
        all_forwards: list[float] = []
        for record in ctx.records:
            count = min(len(record.before_marks), len(record.event_marks))
            forwards = [record.event_marks[i] - record.before_marks[i] for i in range(count)]
            deltas = [record.event_marks[i + 1] - record.event_marks[i] for i in range(len(record.event_marks) - 1)]
            all_forwards.extend(forwards)
            padded = record.seq_padded
            rows = None if padded is None else padded // self.sp_factor
            stages.append(
                {
                    "index": record.index,
                    "grid": list(record.grid) if record.grid else None,
                    "tokens": [record.grid[0] // self.patch_size[1], record.grid[1] // self.patch_size[2]]
                    if record.grid
                    else None,
                    "seq_logical": record.seq_logical,
                    "seq_padded": padded,
                    "rows_per_chip": rows,
                    "length_class": None if rows is None else length_class(rows).name,
                    "first_forward": record.first_forward,
                    "forwards": count,
                    "video_sigma_first": record.video_sigmas[0] if record.video_sigmas else None,
                    "video_sigma_last": record.video_sigmas[-1] if record.video_sigmas else None,
                    "video_sigmas": record.video_sigmas,
                    "audio_sigmas": record.audio_sigmas,
                    "between": record.between,
                    "stage_s": round(record.t_end - record.t_start, 4),
                    "preamble_s": round(record.before_marks[0] - record.t_start, 4) if count else None,
                    "loop_s": round(record.event_marks[count - 1] - record.before_marks[0], 4) if count else None,
                    "tail_s": round(record.t_end - record.event_marks[count - 1], 4) if count else None,
                    "forward_s": [round(v, 4) for v in forwards],
                    "step_delta_s": [round(v, 4) for v in deltas],
                    "program_cache_misses": record.cache_after - record.cache_before,
                    "condition_rows": record.condition_rows,
                    "condition_audio_rows": record.condition_audio_rows,
                    "failed": record.failed,
                    "attention": record.attention,
                    # "vsa": the pipeline's video sparse attention on this call's grid; "dense": the ring attention
                    # (a window mask, when bound, is in `attention`).
                    "attention_backend": "vsa" if record.vsa_grid is not None else "dense",
                    "vsa_grid": None if record.vsa_grid is None else list(record.vsa_grid),
                }
            )
        summary = summarize_times(all_forwards)
        # One entry per grid change: its cost between the last forward on the old grid and the first on the new one
        # (re-grid on the host, new layout, transformer prepared again, the next `_denoise` call's preamble).
        transitions = []
        for stage in stages:
            between = stage["between"]
            if "regrid_s" not in between:  # the first stage that runs, unless a `start` state is re-gridded into it
                continue
            parts = [between.get("regrid_s"), between.get("layout_s"), between.get("prepare_s"), stage["preamble_s"]]
            transitions.append(
                {
                    "into_stage": stage["index"],
                    "plan_stage": between.get("plan_stage"),
                    "from_grid": between.get("from_grid"),
                    "to_grid": between.get("to_grid"),
                    "regrid": between.get("regrid"),
                    "sigma_scheduled": between.get("sigma_from"),
                    # The sigma the first forward on the new grid is told, and the one the re-grid left the latents at
                    # (the same value when re-timed, the default; `retimed` False = the request's `retime: false`).
                    "sigma_model": between.get("model_sigma", between.get("regrid_sigma", between.get("sigma_to"))),
                    "sigma_state": between.get("regrid_sigma"),
                    "retimed": between.get("retimed"),
                    "regrid_s": between.get("regrid_s"),
                    "layout_s": between.get("layout_s"),
                    "prepare_s": between.get("prepare_s"),
                    "preamble_s": stage["preamble_s"],
                    "total_s": round(sum(v for v in parts if v is not None), 4),
                    "since_previous_s": between.get("since_previous_s"),
                    "gain": between.get("gain"),
                    "catchup": between.get("catchup"),
                }
            )
        c2s_plan = None
        if ctx.plan is not None:
            patch_hw = (self.patch_size[1], self.patch_size[2])
            c2s_plan = {
                "settings": ctx.request.c2s_settings(),
                "video_noise": ctx.video_noise,
                "noise_prep_s": ctx.noise_prep_s,
                "full_tokens": list(ctx.plan.full_grid),
                "forwards": plan_table(ctx.plan, patch_hw),
                "stages": [
                    {
                        "index": stage.index,
                        "tokens": [stage.grid[1], stage.grid[2]],
                        "grid": [stage.grid[1] * patch_hw[0], stage.grid[2] * patch_hw[1]],
                        "first": stage.first,
                        "count": stage.count,
                        "ratio": stage.ratio,
                        "entry_sigma": stage.entry_sigma,
                        "aligned_sigma": stage.aligned_sigma,
                        "sigmas": list(stage.sigmas),
                    }
                    for stage in ctx.plan.stages
                ],
            }
        attention = None
        if ctx.windows is not None:
            entries = [entry for record in ctx.records for entry in record.attention]
            cache_now = self._window_mask_cache().size()
            start = ctx.mask_cache_start or {}
            as_lists = lambda windows: [None if w is None else list(w) for w in windows]
            attention = {
                "source": ctx.request.attention_source,
                "force_sparse": ctx.request.attn_force_sparse,
                "dense_above": ctx.request.dense_above_setting,
                # Forwards whose window was not used: its mask would keep more than the limit / the grid has no limit.
                "dense_by_threshold": sum(1 for entry in entries if entry.get("window_kept_fraction") is not None),
                "dense_by_grid": sum(
                    1 for entry in entries if "window_not_used" in entry and entry.get("window_kept_fraction") is None
                ),
                "windows": as_lists(ctx.windows),
                "requested_windows": None if ctx.requested_windows == ctx.windows else as_lists(ctx.requested_windows),
                "forwards": len(entries),
                "sparse_forwards": sum(1 for entry in entries if entry["sparse_op"]),
                "kept_fraction": [entry["kept_fraction"] for entry in entries],
                "distinct_masks": len(
                    {
                        (record.index, tuple(e["window"]))
                        for record in ctx.records
                        for e in record.attention
                        if e["sparse_op"]
                    }
                ),
                "forward_sparse_op": [entry["sparse_op"] for entry in entries],
                "mask_cache_hits": cache_now["hits"] - start.get("hits", 0),
                "mask_cache_misses": cache_now["misses"] - start.get("misses", 0),
                "mask_build_s": round(cache_now["build_s"] - start.get("build_s", 0.0), 4),
                "mask_upload_s": round(cache_now["upload_s"] - start.get("upload_s", 0.0), 4),
                "bind_s": round(sum(entry["bind_s"] for entry in entries), 4),
                "mask_cache": cache_now,
                # The allocator's view of device 0 after the request (None when it cannot be read).
                "dram_device0": dram_summary(self.mesh_device),
            }
        return {
            "mode": ctx.request.mode,
            "pipeline_class": type(self).__name__,
            "num_inference_steps": ctx.num_inference_steps,
            "retime": ctx.request.retime if ctx.request.mode == "c2s" else None,
            "decode": ctx.request.decode,
            "decode_mode": ctx.decode_mode,
            "decode_error": ctx.decode_error,
            "audio_noise": ctx.audio_noise,
            "seed": ctx.seed,
            "full_grid": list(ctx.full_grid) if ctx.full_grid else None,
            "final_grid": list(ctx.grid) if ctx.grid else None,
            # Keyframes carried by the stages (modes stages and c2s with image / last_image); None otherwise, and
            # in mode off (where the base's own fl2va path runs).
            "keyframes": None
            if ctx.keyframes is None
            else {**ctx.keyframes.describe([record.grid for record in ctx.records]), "canvas": list(ctx.full_canvas)},
            # References carried by the stages (mode c2s with references); None otherwise, and in mode off (where
            # the base's own ref2va path runs). The pooling switch and the VSA switch as the request gave them.
            "references": None
            if ctx.reference_blocks is None
            else {**ctx.reference_blocks.describe([record.grid for record in ctx.records]), "canvas": list(ctx.full_canvas)},
            "ref_pool": ctx.request.ref_pool if ctx.request.mode != "off" else None,
            "vsa_coarse": ctx.request.vsa_coarse if ctx.request.mode != "off" else None,
            "num_latent_frames": ctx.num_latent_frames,
            "num_audio_latents": ctx.num_audio_latents,
            "base_video_sigmas": ctx.base_video_sigmas,
            "base_audio_sigmas": ctx.base_audio_sigmas,
            "stages": stages,
            "transitions": transitions,
            "c2s_plan": c2s_plan,
            "start": ctx.start_info,
            "states": [
                {key: state[key] for key in ("name", "kind", "stage", "forward", "sigma", "grid")}
                for state in ctx.states
            ]
            if ctx.request.dump_states
            else None,
            "attention": attention,
            "forward_s": [round(v, 4) for v in all_forwards],
            "forward_summary": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()},
            "call_s": round(ctx.t_done - ctx.t_call, 4),
            "program_cache_misses": dict(self.last_program_cache_misses),
        }


# ---------------------------------------------------------------------- the classes: one per pipeline it runs on


class MiniMaxH3C2SPipeline(MiniMaxH3C2SMixin, MiniMaxH3Pipeline):
    """`MiniMaxH3Pipeline` (the base model, 50 sigma points) plus `c2s=` requests; references in mode `c2s`."""

    c2s_references = True


def _turbo_default_num_grid_points(pipeline: MiniMaxH3TurboPipeline) -> int:
    """What `MiniMaxH3TurboPipeline.__call__` fills in for `num_inference_steps=None`."""
    return LIGHTX2V_NUM_GRID_POINTS if pipeline.hyperflow is None else pipeline.hyperflow.num_grid_points


class MiniMaxH3C2STurboPipeline(MiniMaxH3C2SMixin, MiniMaxH3TurboPipeline):
    """`MiniMaxH3TurboPipeline` (a lightx2v adapter: 5 sigma points, or a HyperFlow file's own grid) plus
    `c2s=` requests."""

    def _c2s_default_num_inference_steps(self) -> int:
        return _turbo_default_num_grid_points(self)


class MiniMaxH3C2SHyperFlowPipeline(MiniMaxH3C2SMixin, MiniMaxH3HyperFlowPipeline):
    """`MiniMaxH3HyperFlowPipeline` (the adapter's fixed grid, two-time conditioning; the endpoints `r` come per
    stage from the stage's sigma slice) plus `c2s=` requests; references in mode `c2s` (the adapter's header lists
    ref2va; the pipeline is built with `task="ref2va"`)."""

    c2s_references = True

    def _c2s_default_num_inference_steps(self) -> int:
        return _turbo_default_num_grid_points(self)


class MiniMaxH3C2SFastPipeline(MiniMaxH3C2SMixin, MiniMaxH3FastPipeline):
    """`MiniMaxH3FastPipeline` (FastH3: 5 sigma points, VSA unless `MINIMAX_H3_VSA_SPARSITY=0`) plus `c2s=`
    requests. With VSA the coarse stages run dense and the full-grid stage with the student's VSA; windows are
    refused. Built dense, it takes windows like the base."""

    c2s_vsa_full_grid = True

    def _c2s_default_num_inference_steps(self) -> int:
        return FASTH3_NUM_GRID_POINTS


class MiniMaxH3C2SFlashPipeline(MiniMaxH3C2SMixin, MiniMaxH3FlashPipeline):
    """`MiniMaxH3FlashPipeline` (HyperFlow H3 Flash: its own pruned checkpoint per task, the 7-point grid =
    `FLASH_DEFAULT_FORWARDS` forwards, the fused `(t, r)` time embedding made on the host) plus `c2s=` requests.

    Per stage the base loop asks `_step_endpoints` on the stage's sigma slice (`r = 1 - the next sigma`), as with
    HyperFlow: the slices share their boundaries with the grid, so every endpoint stays on it; the first forward
    after an expansion runs at the aligned sigma (`retime`, the default) or at its own grid time (`retime: false`).
    A request with another step count is refused by the class's `_build_schedulers`, as on the plain class. Clean
    plan at delta 0.002: 12x21 x2, 16x28 x1, 24x42 x3 (the scout's 2/1/3). References in mode `c2s` (the
    `ref2va_bf16` partition; the pipeline is built with `task="ref2va"`)."""

    c2s_references = True

    def _c2s_default_num_inference_steps(self) -> int:
        return FLASH_DEFAULT_FORWARDS + 1


class MiniMaxH3C2SPDDPipeline(MiniMaxH3C2SMixin, MiniMaxH3PDDPipeline):
    """`MiniMaxH3PDDPipeline` (a FastVideo PDD ref2va student, e.g. FastH3 Omni PDD-8: the export's forwards + 1
    sigma points on its node grid, one fused head block per forward swapped in by `_before_step`, VSA from its
    contract, `transformer_ref`) plus `c2s=` requests; references in mode `c2s` (the class serves ref2va only).

    Two of the plain class's per-call habits become per-request here. The head block of a forward is the forward's
    own: `_pdd_step_index` adds the running `_denoise` call's first forward to the loop index, so a later stage's
    first `_before_step` does not restart at block 0. The pre-scale of the target rows by the first node sigmas
    (`_pdd_prescale`) runs on the first stage only: every later stage's rows already sit at their stage's sigma (the
    expansion fills the new coefficients with sigma x noise). Mode off is the plain class: offset 0 and the pre-scale
    on its one call. VSA runs on the full-grid stage only unless the request says `vsa_coarse` (the coarse stages
    then take it on their own grid, with the regions of the stage's `condition_spec`); window masks are refused (a
    VSA pipeline). Plan at delta 0.002 with uniform head blocks: 12x21 x4, 16x28 x1, 24x42 x3 (the node sigmas
    start at 0.999, the fixed point of the export's rational shift; `build_plan` takes it)."""

    c2s_vsa_full_grid = True
    c2s_references = True

    def _c2s_default_num_inference_steps(self) -> int:
        return self.pdd.num_forwards + 1

    def _pdd_step_index(self, step: int) -> int:
        """The forward's index over the whole request: the running call's first forward plus the loop index (0 in
        mode off and in the warm-up, where the request is one call)."""
        ctx = self._c2s
        if ctx is None or ctx.current is None:
            return int(step)
        return int(ctx.current.first_forward) + int(step)

    def _pdd_prescale(self, scheduler: MiniMaxH3Scheduler, audio_scheduler: MiniMaxH3Scheduler) -> tuple[float, float]:
        """The first node sigmas on the call that holds forward 0 (the plain class's call, the first stage), 1.0 after."""
        ctx = self._c2s
        if ctx is None or ctx.current is None or int(ctx.current.first_forward) == 0:
            return super()._pdd_prescale(scheduler, audio_scheduler)
        return 1.0, 1.0


__all__ = [
    "BASE_NUM_GRID_POINTS",
    "MiniMaxH3C2SFastPipeline",
    "MiniMaxH3C2SFlashPipeline",
    "MiniMaxH3C2SHyperFlowPipeline",
    "MiniMaxH3C2SMixin",
    "MiniMaxH3C2SOutput",
    "MiniMaxH3C2SPDDPipeline",
    "MiniMaxH3C2SPipeline",
    "MiniMaxH3C2STurboPipeline",
]
