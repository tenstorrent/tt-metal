# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import hashlib
import itertools
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from PIL import Image, ImageOps

import ttnn

from ...encoders.qwen3vl.loader_flux3_klein import build_flux3_klein_text_encoder
from ...models.transformers.flux3_klein.transformer_flux3_klein import (
    IN_CHANNELS,
    TILE,
    Flux3KleinCheckpoint,
    Flux3KleinSequenceLayout,
    Flux3KleinTransformer,
    Flux3KleinTransformerState,
    timestep_inputs,
)
from ...models.vae.vae_flux3_klein import WARMUP_REFERENCE_SIZES, Flux3KleinVae
from ...parallel.config import DiTGParallelConfigNoCFG, EncoderParallelConfig, ParallelFactor
from ...parallel.manager import CCLManager
from ...utils import tensor
from ...utils.dbcache import DBCacheConfig
from ...utils.dbcache_runner import DBCache
from ...utils.tracing import Tracer
from ..events import PipelineEventCallback, SectionTimer, event_section, null_callback
from ..pipeline_api import PipelineAPIMixin, fabric_params, with_device_overrides
from .dbcache_flux3_klein import Flux3KleinCachedBranch, dbcache_diff_mask
from .packing import (
    DOWNSAMPLING_RATIO,
    MAX_TEXT_LENGTH,
    TEXT_BUCKETS,
    TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH,
    image_ids,
    latent_shape,
    pad_rows,
    reference_ids,
    text_bucket,
)
from .policy import (
    FLUX3_KLEIN_DEFAULT_SIZE,
    FLUX3_KLEIN_MAX_REFERENCES,
    FLUX3_KLEIN_MULTI_REFERENCE_MAX_PIXELS,
    FLUX3_KLEIN_REFERENCE_MAX_PIXELS,
    FLUX3_KLEIN_REFERENCE_MAX_SIDE,
    FLUX3_KLEIN_REFERENCE_MIN_SIDE,
    FLUX3_KLEIN_SERVING_SIZES,
)
from .prompt_encoder import Flux3KleinPromptEncoder
from .scheduler import GUIDANCE, STEPS, Flux3KleinScheduler
from .upsampler_flux3_klein import Flux3KleinSharedUpsampler, reserve_upsampler_ranges
from .weights_flux3_klein import resolve_weights_dir

if TYPE_CHECKING:
    from collections.abc import Sequence

SIZES = tuple(side for side, _ in FLUX3_KLEIN_SERVING_SIZES)
DEFAULT_SIZE = FLUX3_KLEIN_DEFAULT_SIZE[0]
MAX_REFERENCES = FLUX3_KLEIN_MAX_REFERENCES
SINGLE_REFERENCE_MAX_PIXELS = FLUX3_KLEIN_REFERENCE_MAX_PIXELS
REFERENCE_MIN_SIDE, REFERENCE_MAX_SIDE = FLUX3_KLEIN_REFERENCE_MIN_SIDE, FLUX3_KLEIN_REFERENCE_MAX_SIDE
REFERENCE_TOKEN_BUCKETS = (4096, SINGLE_REFERENCE_MAX_PIXELS // DOWNSAMPLING_RATIO**2)
MULTI_REFERENCE_MAX_PIXELS = FLUX3_KLEIN_MULTI_REFERENCE_MAX_PIXELS
MULTI_REFERENCE_TOKEN_BUCKETS = tuple(
    n * MULTI_REFERENCE_MAX_PIXELS // DOWNSAMPLING_RATIO**2 for n in (1, 2, 4, MAX_REFERENCES)
)
WARMUP_PROMPT = "warmup"
TRACE_REGION_BYTES = 1 << 30
_FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE = {(4, 2): 4096, (2, 2): 2048}

_PRESETS: dict[tuple[int, ...], dict] = {
    (4, 8): dict(sp_axis=1, tp_axis=0, topology=None, num_links=2),
    (4, 2): dict(sp_axis=0, tp_axis=1, topology=None, num_links=2),
    (2, 2): dict(sp_axis=0, tp_axis=1, topology=ttnn.Topology.Linear, num_links=2),
}


def _preset(mesh_shape: tuple[int, ...]) -> dict:
    if tuple(mesh_shape) not in _PRESETS:
        raise ValueError(f"Flux3KleinPipeline has no preset for a {tuple(mesh_shape)} mesh")
    return _PRESETS[tuple(mesh_shape)]


@dataclass(frozen=True)
class Flux3KleinRequest:
    prompt: str
    model: str = "distilled"
    width: int = DEFAULT_SIZE
    height: int = DEFAULT_SIZE
    seed: int | None = None
    steps: int | None = None
    guidance: float | None = None
    images: tuple = ()
    cache: DBCacheConfig | None = None


@dataclass
class Flux3KleinResult:
    image: Image.Image
    prompt: str
    timings: dict[str, float]


def reference_canvas(width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
    scale = min(1.0, math.sqrt(SINGLE_REFERENCE_MAX_PIXELS / (width * height)), REFERENCE_MAX_SIDE / max(width, height))
    while True:
        fit = (max(1, round(width * scale)), max(1, round(height * scale)))
        canvas = tuple(
            min(REFERENCE_MAX_SIDE, max(REFERENCE_MIN_SIDE, ttnn.core.roundup(v, DOWNSAMPLING_RATIO))) for v in fit
        )
        if canvas[0] * canvas[1] <= SINGLE_REFERENCE_MAX_PIXELS:
            return fit, canvas
        scale *= 0.995


def prepare_reference(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    fit, (w, h) = reference_canvas(image.width, image.height)
    if fit != image.size:
        image = image.resize(fit, Image.Resampling.LANCZOS)
    if (w, h) == image.size:
        return image
    left, top = (w - image.width) // 2, (h - image.height) // 2
    padding = ((top, h - image.height - top), (left, w - image.width - left), (0, 0))
    mode = "reflect" if min(image.size) > DOWNSAMPLING_RATIO else "symmetric"
    return Image.fromarray(np.pad(np.asarray(image), padding, mode=mode))


def prepare_multi_reference(image: Image.Image) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    if width * height > MULTI_REFERENCE_MAX_PIXELS:
        scale = math.sqrt(MULTI_REFERENCE_MAX_PIXELS / (width * height))
        width, height = int(width * scale), int(height * scale)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    w, h = width // DOWNSAMPLING_RATIO * DOWNSAMPLING_RATIO, height // DOWNSAMPLING_RATIO * DOWNSAMPLING_RATIO
    left, top = (width - w) // 2, (height - h) // 2
    return image.crop((left, top, left + w, top + h))


def reference_bucket(tokens: int, buckets: tuple[int, ...] = REFERENCE_TOKEN_BUCKETS) -> int:
    if tokens > buckets[-1]:
        raise ValueError(f"{tokens} reference tokens exceed {buckets[-1]}")
    return next(b for b in buckets if tokens <= b)


def combine_cfg(conditional: ttnn.Tensor, unconditional: ttnn.Tensor, guidance: ttnn.Tensor) -> ttnn.Tensor:
    c32 = ttnn.typecast(conditional, ttnn.float32)
    u32 = ttnn.typecast(unconditional, ttnn.float32)
    d = ttnn.typecast(ttnn.typecast(ttnn.subtract(c32, u32), ttnn.bfloat16), ttnn.float32)
    ttnn.deallocate(c32)
    m = ttnn.typecast(ttnn.typecast(ttnn.multiply(d, guidance), ttnn.bfloat16), ttnn.float32)
    ttnn.deallocate(d)
    v = ttnn.typecast(ttnn.add(u32, m), ttnn.bfloat16)
    ttnn.deallocate(u32)
    ttnn.deallocate(m)
    return v


def euler_update(x: ttnn.Tensor, velocity: ttnn.Tensor, dt: ttnn.Tensor, mask: ttnn.Tensor) -> ttnn.Tensor:
    v32 = ttnn.typecast(velocity, ttnn.float32)
    p = ttnn.typecast(ttnn.typecast(ttnn.multiply(v32, dt), ttnn.bfloat16), ttnn.float32)
    ttnn.deallocate(v32)
    delta = ttnn.multiply(p, mask)
    ttnn.deallocate(p)
    x_new = ttnn.add(x, delta)
    ttnn.deallocate(delta)
    return x_new


class Flux3KleinPipeline(PipelineAPIMixin):
    @classmethod
    def get_pipeline_config(cls, mesh_shape: tuple[int, ...], **overrides) -> dict:
        return {**_preset(mesh_shape), **overrides}

    @classmethod
    def get_device_params(cls, mesh_shape: tuple[int, ...], **overrides) -> dict:
        topology = _preset(mesh_shape)["topology"] or ttnn.Topology.Ring
        router = ttnn.FabricRouterConfig()
        router.max_packet_payload_size_bytes = 8192
        params = {"l1_small_size": 65536, "fabric_router_config": router, **fabric_params(mesh_shape, topology)}
        return with_device_overrides(params, overrides)

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        pipeline_config: dict | None = None,
        models: tuple[str, ...] = ("distilled",),
        **kwargs,
    ) -> Flux3KleinPipeline:
        if pipeline_config is None:
            pipeline_config = cls.get_pipeline_config(mesh_device.shape)
        snapshots = {model: resolve_weights_dir(model) for model in models}
        return cls(mesh_device, snapshots=snapshots, **pipeline_config, **kwargs)

    def __init__(
        self,
        mesh_device: ttnn.MeshDevice,
        *,
        snapshots: dict[str, Path],
        sp_axis: int = 1,
        tp_axis: int = 0,
        topology: ttnn.Topology | None = None,
        num_links: int = 2,
        upsample: bool = False,
        free_other_sizes: bool = False,
    ) -> None:
        checkpoints = {model: Flux3KleinCheckpoint(model, snapshot) for model, snapshot in snapshots.items()}
        shared = next(iter(snapshots.values()))
        self._upsampler_ranges = reserve_upsampler_ranges(mesh_device) if upsample else None
        self._device = mesh_device
        self._sp_axis = sp_axis
        mesh_shape = tuple(mesh_device.shape)

        encoder_ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        self._ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        vae_ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        encoder_parallel = EncoderParallelConfig(
            tensor_parallel=ParallelFactor(factor=mesh_shape[tp_axis], mesh_axis=tp_axis)
        )
        parallel = DiTGParallelConfigNoCFG(
            tensor_parallel=ParallelFactor(factor=mesh_shape[tp_axis], mesh_axis=tp_axis),
            sequence_parallel=ParallelFactor(factor=mesh_shape[sp_axis], mesh_axis=sp_axis),
        )

        self._text_encoder = build_flux3_klein_text_encoder(
            shared,
            mesh_device=mesh_device,
            parallel_config=encoder_parallel,
            ccl_manager=encoder_ccl,
            is_fsdp=False,
        )
        self._prompt_encoder = Flux3KleinPromptEncoder(encoder=self._text_encoder, snapshot=shared, device=mesh_device)
        self._transformers: dict[str, Flux3KleinTransformer] = {
            model: checkpoint.build(ccl_manager=self._ccl, parallel_config=parallel)
            for model, checkpoint in checkpoints.items()
        }
        self._vae = Flux3KleinVae(
            shared,
            device=mesh_device,
            ccl_manager=vae_ccl,
            dit_ccl_manager=self._ccl,
            dit_sp_axis=sp_axis,
            sizes=SIZES,
            h_axis=sp_axis,
            w_axis=tp_axis,
        )
        self._states: dict[tuple, tuple[tuple, Flux3KleinTransformerState, Tracer]] = {}
        self._ccl_managers = (encoder_ccl, self._ccl, vae_ccl)
        self._ccl_buffer_users: dict[tuple, set] = {}
        self._last_request_shape = None
        self._free_ccl_buffers_from_side = _FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE.get(mesh_shape)
        self._free_other_sizes = free_other_sizes
        self._empty_prompt_text = None
        if "base" in snapshots:
            null_rows = ttnn.core.roundup(self._prompt_encoder.tokenize("")[2], mesh_shape[sp_axis] * TILE)
            self._empty_prompt_text = self._prompt_encoder.encode("", null_rows)

        self._upsampler = Flux3KleinSharedUpsampler(mesh_device) if upsample else None
        self._latents_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flux3_klein_latents")

    def __call__(
        self,
        *,
        prompts: Sequence[str],
        negative_prompts: Sequence[str] | None = None,
        num_inference_steps: int | None = None,
        seed: int | None = None,
        traced: bool = False,
        on_event: PipelineEventCallback | None = None,
        model: str = "distilled",
        width: int = DEFAULT_SIZE,
        height: int = DEFAULT_SIZE,
        references: Sequence[Image.Image | str | Path] = (),
        guidance: float | None = None,
        cache: DBCacheConfig | None = None,
        text_rows: int | None = None,
    ) -> list[Image.Image]:
        on_event = on_event or null_callback
        if len(prompts) != 1:
            raise ValueError("Flux3KleinPipeline takes one prompt")
        if negative_prompts is not None:
            raise ValueError("Flux3KleinPipeline takes no negative prompt")
        if model not in self._transformers:
            raise ValueError(f"model {model!r} is not loaded ({tuple(self._transformers)})")
        if height != width or width not in SIZES:
            raise ValueError(f"{width}x{height} is not one of the served sizes {SIZES} (square)")
        if len(references) > MAX_REFERENCES:
            raise ValueError(f"at most {MAX_REFERENCES} reference images")
        if model == "distilled" and guidance not in (None, 1.0):
            raise ValueError("the distilled model takes no guidance")

        transformer = self._transformers[model]
        sp = transformer.sp_factor
        h, w = latent_shape(height, width)
        image_rows = h * w
        guidance = None if model == "distilled" else GUIDANCE[model] if guidance is None else guidance
        references = [r if isinstance(r, Image.Image) else Image.open(r) for r in references]
        traced = traced and guidance is None and not references and cache is None
        self.release_traces()

        with event_section(on_event, "total"):
            with event_section(on_event, "upsample"):
                prompt = prompts[0]
                if self._upsampler is not None:
                    prompt = self._upsampler(prompt, references[0] if references else None)
            if seed is None:
                seed = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 2**32
            latents = self._latents_executor.submit(self._random_latents, seed, image_rows, sp)

            prepare = prepare_multi_reference if len(references) > 1 else prepare_reference
            references = [prepare(r) for r in references]
            reference_rows = sum((r.width // DOWNSAMPLING_RATIO) * (r.height // DOWNSAMPLING_RATIO) for r in references)
            buckets = MULTI_REFERENCE_TOKEN_BUCKETS if len(references) > 1 else REFERENCE_TOKEN_BUCKETS
            reference_length = reference_bucket(reference_rows, buckets) if references else 0

            with event_section(on_event, "encode"):
                buckets = TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH.get((width, reference_length), TEXT_BUCKETS)
                text_rows = text_rows or text_bucket(self._prompt_encoder.tokenize(prompt, MAX_TEXT_LENGTH)[2], buckets)
                last = self._last_request_shape
                switched = self._free_other_sizes and last is not None and last[1] != width
                if self._free_ccl_buffers_from_side or self._free_other_sizes:
                    self._free_unused_ccl_buffers(
                        (model, width, reference_length, text_rows),
                        free_others=width >= (self._free_ccl_buffers_from_side or math.inf),
                        free_other_sizes=switched,
                    )
                if switched:
                    for key in [k for k in self._states if k[2] != width]:
                        self._states.pop(key)[1].deallocate()
                text = self._prompt_encoder.encode(prompt, text_rows)

            if width == max(SIZES):
                for key in [k for k in self._states if k[2] != width or k[4] != reference_length]:
                    self._states.pop(key)[1].deallocate()

            with event_section(on_event, "encode_reference"):
                position_ids = {"image": image_ids(h, w)}
                reference_embedded = None
                if references:
                    position_ids["image_cond"] = torch.cat(
                        [reference_ids(*latent_shape(r.height, r.width), i) for i, r in enumerate(references)]
                    )
                    rows = torch.cat([self._vae.encode(r) for r in references])
                    tokens = tensor.from_torch(
                        pad_rows(rows.to(torch.bfloat16), reference_length)[None],
                        device=self._device,
                        dtype=ttnn.bfloat16,
                        mesh_axes=[None, self._sp_axis, None],
                    )
                    reference_embedded = transformer.embed_image_cond(tokens)
                    ttnn.deallocate(tokens)

            with event_section(on_event, "denoise"):
                branches = []
                for sample, (text_tokens, text_ids, attended_text_length) in enumerate(
                    [text] if guidance is None else [text, self._empty_prompt_text]
                ):
                    lengths = {"image": image_rows, "image_cond": reference_length, "text": text_tokens.shape[-2]}
                    layout = Flux3KleinSequenceLayout(sp, lengths, attended_text_length, reference_rows)
                    key = (model, sample, width, lengths["text"], reference_length)
                    shapes = tuple(r.size for r in references)
                    if key in self._states and self._states[key][0] == shapes:
                        _, state, tracer = self._states[key]
                        state.layout = layout
                        transformer.write_logical_n(state, sample=sample)
                    else:
                        if key in self._states:
                            self._states.pop(key)[1].deallocate()
                        state = transformer.prepare_state(layout, {**position_ids, "text": text_ids}, sample=sample)
                        tracer = Tracer(
                            functools.partial(self._traced_step, transformer, state),
                            device=self._device,
                            prep_run=False,
                        )
                        self._states[key] = (shapes, state, tracer)
                    tokens = ttnn.mesh_partition(text_tokens, dim=1, cluster_axis=self._sp_axis)
                    branches.append((state, tracer, transformer.embed_text(tokens)))
                    ttnn.deallocate(tokens)
                ttnn.deallocate(text[0])

                mask = torch.zeros(1, ttnn.core.roundup(image_rows, sp * TILE), IN_CHANNELS["image"])
                mask[:, :image_rows] = 1.0
                mask = tensor.from_torch(
                    mask, device=self._device, dtype=ttnn.float32, mesh_axes=[None, self._sp_axis, None]
                )
                guidance_tt = None if guidance is None else self._scalar(torch.tensor([[guidance]]))
                dbcache, diff_masks = None, []
                if cache is not None:
                    dbcache = DBCache(
                        [
                            Flux3KleinCachedBranch(
                                transformer, state=state, text_embedded=embedded, image_cond_embedded=reference_embedded
                            )
                            for state, _, embedded in branches
                        ],
                        cache,
                        devices=[self._device] * len(branches),
                        name="flux3_klein",
                    )
                    diff_masks = [
                        dbcache_diff_mask(state.layout, self._device, self._sp_axis) for state, _, _ in branches
                    ]

                scheduler = Flux3KleinScheduler(num_inference_steps or STEPS[model])
                x = ttnn.to_device(latents.result(), self._device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                for i in range(len(scheduler)):
                    step = scheduler.step(i)
                    replay = traced and i > 0
                    t_embed, t_next_embed = (
                        None if t is None else self._scalar(t, on_host=replay)
                        for t in timestep_inputs(
                            step.embedding_t, step.embedding_t_next if transformer.embeds_next_timestep else None
                        )
                    )
                    if dbcache is not None:
                        image_tokens = ttnn.typecast(x, ttnn.bfloat16)
                        for branch, diff_mask in enumerate(diff_masks):
                            dbcache.start(
                                branch,
                                traced=False,
                                diff_mask=diff_mask,
                                image_tokens=image_tokens,
                                t_embed=t_embed,
                                t_next_embed=t_next_embed,
                            )
                        velocities = dbcache.finish()
                        ttnn.deallocate(image_tokens)
                    else:
                        velocities = []
                        for _, tracer, embedded in branches:
                            velocities.append(
                                tracer(
                                    x=x,
                                    text_embedded=embedded,
                                    image_cond_embedded=reference_embedded,
                                    t_embed=t_embed,
                                    t_next_embed=t_next_embed,
                                    traced=replay,
                                )
                            )
                    if replay:
                        x = branches[0][1].inputs["x"]

                    velocity = velocities[0] if guidance is None else combine_cfg(*velocities, guidance_tt)
                    dt = self._scalar(torch.full((1, 1), step.dt))
                    x_next = euler_update(x, velocity, dt, mask)
                    if guidance is not None:
                        ttnn.deallocate(velocity)
                    for t in (dt,) if replay else (x, *velocities, t_embed, t_next_embed, dt):
                        if t is not None:
                            ttnn.deallocate(t)
                    x = x_next
                ttnn.synchronize_device(self._device)

                for _, _, embedded in branches:
                    ttnn.deallocate(embedded)
                for t in (mask, reference_embedded, guidance_tt, *diff_masks):
                    if t is not None:
                        ttnn.deallocate(t)

            with event_section(on_event, "decode"):
                image = self._decode_latents(x, width)
        image.info["prompt"] = prompt
        return [image]

    def generate(self, request: Flux3KleinRequest) -> Flux3KleinResult:
        timer = SectionTimer(self._device)
        (image,) = self(
            prompts=[request.prompt],
            num_inference_steps=request.steps,
            seed=request.seed,
            on_event=timer,
            model=request.model,
            width=request.width,
            height=request.height,
            references=request.images,
            guidance=request.guidance,
            cache=request.cache,
        )
        return Flux3KleinResult(image=image, prompt=image.info["prompt"], timings=timer.durations)

    def warmup(self, sizes: tuple[int, ...] = SIZES) -> None:
        for size in WARMUP_REFERENCE_SIZES:
            self._vae.encode(Image.new("RGB", size))
        multi = [b for b in MULTI_REFERENCE_TOKEN_BUCKETS if b not in REFERENCE_TOKEN_BUCKETS]
        for model, size, bucket in itertools.product(self._transformers, sizes, (0, *REFERENCE_TOKEN_BUCKETS, *multi)):
            if bucket in REFERENCE_TOKEN_BUCKETS:
                count, tokens = 1, bucket
            else:
                count, tokens = bucket // MULTI_REFERENCE_TOKEN_BUCKETS[0], MULTI_REFERENCE_TOKEN_BUCKETS[0]
            side = math.isqrt(tokens) * DOWNSAMPLING_RATIO
            for text_rows in TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH.get((size, bucket), TEXT_BUCKETS):
                self(
                    prompts=[WARMUP_PROMPT],
                    num_inference_steps=2,
                    seed=0,
                    model=model,
                    width=size,
                    height=size,
                    references=[Image.new("RGB", (side, side))] * count,
                    text_rows=text_rows,
                )

    def close(self) -> None:
        self.release_traces()
        self._latents_executor.shutdown(wait=True)
        if self._upsampler is not None:
            self._upsampler.close()
            for t in self._upsampler_ranges:
                ttnn.deallocate(t)
        self._prompt_encoder.close()
        for module in (*self._transformers.values(), self._text_encoder):
            module.deallocate_weights()
        self._vae.deallocate_weights()
        for _, state, _ in self._states.values():
            state.deallocate()
        if self._empty_prompt_text is not None:
            ttnn.deallocate(self._empty_prompt_text[0])

    def _free_unused_ccl_buffers(self, layout: tuple, free_others: bool, free_other_sizes: bool = False) -> None:
        self._credit_ccl_pairs(layout)
        stale = self._stale_ccl_pairs(layout, other_layouts=free_others, other_sizes=free_other_sizes)
        if stale:
            ttnn.synchronize_device(self._device)
        for index, key in stale:
            self._ccl_managers[index].free_ping_pong_buffers([key])

    def _credit_ccl_pairs(self, layout: tuple) -> None:
        for index, ccl in enumerate(self._ccl_managers):
            for key in ccl.take_used_ping_pong_keys():
                self._ccl_buffer_users.setdefault((index, key), set()).add(self._last_request_shape)
        self._last_request_shape = layout

    def _stale_ccl_pairs(self, layout: tuple, *, other_layouts: bool, other_sizes: bool) -> list[tuple]:
        if not other_layouts and not other_sizes:
            return []
        live = [ccl.ping_pong_keys() for ccl in self._ccl_managers]
        return [
            (index, key)
            for (index, key), users in self._ccl_buffer_users.items()
            if key in live[index]
            and (
                (other_layouts and _used_only_by_other_layouts_of_size(users, layout))
                or (other_sizes and _used_only_by_other_sizes(users, layout))
            )
        ]

    def _random_latents(self, seed: int, rows: int, sp: int) -> ttnn.Tensor:
        noise = torch.randn((rows, IN_CHANNELS["image"]), generator=torch.Generator().manual_seed(seed))
        noise = pad_rows(noise.to(torch.bfloat16).float(), ttnn.core.roundup(rows, sp * TILE))
        return tensor.from_torch(
            noise[None], device=self._device, dtype=ttnn.float32, mesh_axes=[None, self._sp_axis, None], on_host=True
        )

    def _scalar(self, value: torch.Tensor, on_host: bool = False) -> ttnn.Tensor:
        return tensor.from_torch(
            value, device=self._device, dtype=ttnn.float32, mesh_axes=[None, None], on_host=on_host
        )

    def _traced_step(
        self, transformer, state, *, x, text_embedded, image_cond_embedded, t_embed, t_next_embed
    ) -> ttnn.Tensor:
        image_tokens = ttnn.typecast(x, ttnn.bfloat16)
        velocity = transformer(
            state=state,
            text_embedded=text_embedded,
            image_cond_embedded=image_cond_embedded,
            image_tokens=image_tokens,
            t_embed=t_embed,
            t_next_embed=t_next_embed,
        )
        ttnn.deallocate(image_tokens)
        return velocity

    def _decode_latents(self, latents: ttnn.Tensor, size: int) -> Image.Image:
        decoded = self._vae.decode(latents, size=size)
        ttnn.deallocate(latents)
        n, h, w, c = (int(d) for d in decoded.shape)
        x = ttnn.reshape(ttnn.to_layout(decoded, ttnn.ROW_MAJOR_LAYOUT), (n, h, w * c))
        ttnn.deallocate(decoded)
        x = ttnn.multiply(ttnn.add(ttnn.typecast(x, ttnn.float32), 1.0), 127.5)
        x = ttnn.typecast(ttnn.floor(ttnn.clamp(x, min=0.0, max=255.0)), ttnn.uint8)
        rows = tensor.to_torch(x, mesh_axes=[None, self._vae.h_axis, self._vae.w_axis])
        ttnn.deallocate(x)
        return Image.fromarray(rows[0].reshape(size, size, 3).numpy())


def _used_only_by_other_layouts_of_size(users: set, layout: tuple) -> bool:
    return layout not in users and all(user is None or user[1] == layout[1] for user in users)


def _used_only_by_other_sizes(users: set, layout: tuple) -> bool:
    return all(user is None or user[1] != layout[1] for user in users)
