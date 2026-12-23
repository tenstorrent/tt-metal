# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import hashlib
import itertools
import math
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from loguru import logger
from PIL import Image, ImageOps

import ttnn

from ...encoders.qwen3vl.loader_flux3_klein import build_flux3_klein_text_encoder
from ...models.transformers.flux3_klein.transformer_flux3_klein import (
    EARLY_DEPTH,
    IN_CHANNELS,
    SINGLE_DEPTH,
    TILE,
    Flux3KleinSequenceLayout,
    Flux3KleinTransformer,
    Flux3KleinTransformerState,
    timestep_inputs,
)
from ...models.vae.vae_flux3_klein import WARMUP_REFERENCE_SIZES, Flux3KleinVae
from ...parallel.config import DiTGParallelConfigNoCFG, EncoderParallelConfig, ParallelFactor
from ...parallel.manager import CCLManager
from ...utils import cache, tensor
from ...utils.dbcache import DBCacheConfig
from ...utils.dbcache_runner import DBCache
from ...utils.tracing import Tracer
from ..events import PipelineEventCallback, event_section, null_callback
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

SIZES = tuple(side for side, _ in FLUX3_KLEIN_SERVING_SIZES)
DEFAULT_SIZE = FLUX3_KLEIN_DEFAULT_SIZE[0]
MAX_REFERENCES = FLUX3_KLEIN_MAX_REFERENCES
SINGLE_REFERENCE_MAX_PIXELS = FLUX3_KLEIN_REFERENCE_MAX_PIXELS
REFERENCE_MIN_SIDE, REFERENCE_MAX_SIDE = FLUX3_KLEIN_REFERENCE_MIN_SIDE, FLUX3_KLEIN_REFERENCE_MAX_SIDE
REFERENCE_TOKEN_BUCKETS = (4096, SINGLE_REFERENCE_MAX_PIXELS // DOWNSAMPLING_RATIO**2)
MULTI_REFERENCE_MAX_PIXELS = FLUX3_KLEIN_MULTI_REFERENCE_MAX_PIXELS
# Several references: 1, 2, 4 or all 10 references of 1 MP each fill a bucket.
MULTI_REFERENCE_TOKEN_BUCKETS = tuple(
    n * MULTI_REFERENCE_MAX_PIXELS // DOWNSAMPLING_RATIO**2 for n in (1, 2, 4, MAX_REFERENCES)
)
WARMUP_PROMPT = "warmup"
# Per-layout device state outlives a request. These rules free it:
# - Transformer states hold the RoPE tables and the modulation and row-gather indices. They are large, and at 4096
#   they are slow to build on the host. They are kept in an LRU of TRANSFORMER_STATE_CACHE_SIZE. At the largest size,
#   every other layout's state is freed first, because the reference encoder and the denoise need that DRAM.
# - Step traces (`trace`) are kept one per transformer state, in an LRU of TRACE_CACHE_SIZE. All of them are released
#   before anything long-lived is allocated, because a replay writes where its capture found free memory.
# - CCL ping-pong pairs are kept per shape. On the meshes in _FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE, the pairs that
#   only other layouts of the size used are freed. `free_other_sizes` also frees the pairs and states of other sizes.
TRANSFORMER_STATE_CACHE_SIZE = 8
# The number of denoise-step traces a pipeline keeps for traced requests, and the trace region a mesh opens with.
TRACE_CACHE_SIZE = 8
TRACE_REGION_BYTES = 1 << 30
# The size from which a mesh's pipeline frees the CCL pairs of other layouts, because the pairs of every layout no
# longer fit in DRAM together. Smaller sizes and other meshes keep all pairs.
_FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE = {(4, 2): 4096, (2, 2): 2048}

# The constructor's parallel settings per mesh shape: SP8 x TP4, DP4's (4, 2) group and DP8's (2, 2) group. A None
# topology lets each axis pick Ring where the fabric wraps it.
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
    seed: int
    timings: dict[str, float]
    cached_steps: int = 0


@dataclass(eq=False)
class _Prepared:
    request: Flux3KleinRequest
    references: list[Image.Image]
    ref_bucket: int
    prompt: str
    seed: int
    latent_job: Future
    text_rows: int
    tokens: tuple[torch.Tensor, torch.Tensor, int]
    timings: dict[str, float]


def make_noise(seed: int, h: int, w: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    noise = torch.randn((h * w, IN_CHANNELS["image"]), generator=generator)
    return noise.to(torch.bfloat16).float()


def caption_seed(caption: str) -> int:
    return int(hashlib.sha256(caption.encode()).hexdigest(), 16) % 2**32


def reference_canvas(width: int, height: int) -> tuple[tuple[int, int], tuple[int, int]]:
    """(fitted size, canvas) of a single reference as BFL's pipeline.reference_canvas: scaled down to fit 4 MP and a
    4096 side, the canvas the fitted size rounded up to 16 (sides 64-4096) and at most 4 MP."""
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
    """BFL's single reference (pipeline.prepare_reference): RGB, fitted by reference_canvas, reflect-padded to its
    canvas, centred. The output size is the request's own, so the padding box is not needed."""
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
    """Prepares a reference as BFL's pipeline.prepare_multi_reference does.

    The image is converted to RGB, scaled to fit under 1 MP with its sides floored, and centre-cropped to the 16 px
    grid.
    """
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


# combine_cfg and euler_update compute in fp32 and round to bf16 where the reference computes in bf16.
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


def image_to_uint8(image: ttnn.Tensor) -> ttnn.Tensor:
    """The reference's ((x + 1) * 127.5).clamp().to(uint8) on device, as one [1, H, W * 3] row per image row."""
    n, h, w, c = (int(d) for d in image.shape)
    x = ttnn.to_layout(image, ttnn.ROW_MAJOR_LAYOUT)
    x = ttnn.reshape(x, (n, h, w * c))
    x = ttnn.typecast(x, ttnn.float32)
    x = ttnn.add(x, 1.0)
    x = ttnn.multiply(x, 127.5)
    x = ttnn.clamp(x, min=0.0, max=255.0)
    x = ttnn.floor(x)
    return ttnn.typecast(x, ttnn.uint8)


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
        cls, *, mesh_device: ttnn.MeshDevice, pipeline_config: dict | None = None, **kwargs
    ) -> Flux3KleinPipeline:
        if pipeline_config is None:
            pipeline_config = cls.get_pipeline_config(mesh_device.shape)
        return cls.create(mesh_device, **pipeline_config, **kwargs)

    def run_single_prompt(
        self,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        num_inference_steps: int,
        seed: int = 0,
        on_event: PipelineEventCallback | None = None,
    ) -> list[Image.Image]:
        if negative_prompt is not None:
            raise ValueError("Flux3KleinPipeline takes no negative prompt")
        with event_section(on_event or null_callback, "total"):
            result = self.generate(Flux3KleinRequest(prompt, seed=seed, steps=num_inference_steps))
        return [result.image]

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
        trace: bool = False,
    ) -> None:
        """Builds the pipeline on ``mesh_device``.

        ``upsample`` rewrites every prompt with the prompt upsampler before it is encoded. The upsampler shares the
        first chip of ``mesh_device``, which must be opened with upsampler_flux3_klein.SHARED_MESH_PARAMS. It is off
        by default, and prompts are then encoded as given.

        ``free_other_sizes`` frees the CCL pairs and transformer states that only other sizes used whenever a request
        changes size. They are rebuilt on their next request. This lets a (4, 2) group hold one size's working set
        instead of every size's.

        ``trace`` replays a traced denoise step for text-only distilled requests. It is off by default, and every
        request then runs eager.
        """
        self._upsampler_ranges = reserve_upsampler_ranges(mesh_device) if upsample else None
        self._device = mesh_device
        self._sp_axis = sp_axis
        mesh_shape = tuple(mesh_device.shape)
        shared = next(iter(snapshots.values()))

        encoder_parallel = EncoderParallelConfig(
            tensor_parallel=ParallelFactor(factor=mesh_shape[tp_axis], mesh_axis=tp_axis)
        )
        encoder_ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        encoder = build_flux3_klein_text_encoder(
            shared,
            mesh_device=mesh_device,
            parallel_config=encoder_parallel,
            ccl_manager=encoder_ccl,
            # keep the TP shard resident instead of all-gathering every weight per prompt
            is_fsdp=False,
        )
        self._text_encoder = encoder
        self._prompt_encoder = Flux3KleinPromptEncoder(encoder=encoder, snapshot=shared, device=mesh_device)

        self._ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
        parallel = DiTGParallelConfigNoCFG(
            tensor_parallel=ParallelFactor(factor=mesh_shape[tp_axis], mesh_axis=tp_axis),
            sequence_parallel=ParallelFactor(factor=mesh_shape[sp_axis], mesh_axis=sp_axis),
        )
        self._transformers: dict[str, Flux3KleinTransformer] = {}
        for model, snapshot in snapshots.items():
            transformer = Flux3KleinTransformer(
                embeds_next_timestep=model == "distilled",
                device=mesh_device,
                ccl_manager=self._ccl,
                parallel_config=parallel,
                fuse_qkv_mlp_in=self._ccl.get_topology(tp_axis) == ttnn.Topology.Ring,
            )
            cache.load_model(
                transformer,
                model_name=f"flux3_klein_{model}_{cache.checkpoint_id(Path(snapshot) / 'model.safetensors')}",
                subfolder=f"transformer_D{EARLY_DEPTH}_S{SINGLE_DEPTH}"
                + ("_flowmap" if transformer.embeds_next_timestep else ""),
                parallel_config=parallel,
                mesh_shape=mesh_shape,
                mesh_device=mesh_device,
                get_torch_state_dict=lambda snapshot=snapshot: _load_dit_state(snapshot),
            )
            self._transformers[model] = transformer

        vae_ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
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
        self._empty_prompt_text = None
        if "base" in snapshots:
            null_rows = ttnn.core.roundup(self._prompt_encoder.tokenize("")[2], mesh_shape[sp_axis] * TILE)
            self._empty_prompt_text = self._prompt_encoder.encode("", null_rows)
        self._transformer_states: OrderedDict[tuple, Flux3KleinTransformerState] = OrderedDict()
        self._ccl_managers = (encoder_ccl, self._ccl, vae_ccl)
        self._ccl_buffer_users: dict[tuple, set] = {}
        self._last_request_shape = None
        self._free_ccl_buffers_from_side = _FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE.get(tuple(mesh_device.shape))
        self._free_other_sizes = free_other_sizes
        self._mask_cache: dict[tuple[int, int], ttnn.Tensor] = {}
        self._upsampler = Flux3KleinSharedUpsampler(mesh_device) if upsample else None
        # With `trace`, a distilled request with no references and no cache replays one traced denoise step per step:
        # the DiT pass and the Euler update. There is one trace per transformer state. The prompt encoder and the VAE
        # still run eager, and the mesh must have a trace region of TRACE_REGION_BYTES.
        self._trace = trace
        self._tracers: OrderedDict[int, Tracer] = OrderedDict()
        # builds each request's noise and latent host tensor while this thread dispatches the text encoder
        self._latents_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="flux3_klein_prestep")

    @classmethod
    def create(
        cls,
        mesh_device: ttnn.MeshDevice,
        *,
        models: tuple[str, ...] = ("distilled",),
        snapshots: dict[str, Path] | None = None,
        **kwargs,
    ):
        """`snapshots` maps each model to its weights dir. When given, it replaces `models`."""
        if snapshots is None:
            snapshots = {model: resolve_weights_dir(model) for model in models}
        return cls(mesh_device, snapshots=snapshots, **kwargs)

    def warmup(self, sizes: tuple[int, ...] = SIZES) -> None:
        """Compile every program of the served shapes: each size without a reference and with one per reference token
        bucket (a square reference that fills the bucket), at each text bucket of that layout (a long prompt reaches the
        larger ones), two steps each (every step runs the same programs), and the VAE encoder on WARMUP_REFERENCE_SIZES,
        whose programs serve every reference shape. A reference of any other shape runs its bucket's DiT programs. The
        multi-reference buckets the single reference lacks run with 1 MP square references."""
        multi = [b for b in MULTI_REFERENCE_TOKEN_BUCKETS if b not in REFERENCE_TOKEN_BUCKETS]
        for size in WARMUP_REFERENCE_SIZES:
            self._vae.encode(Image.new("RGB", size))
        buckets = (None, *REFERENCE_TOKEN_BUCKETS, *multi)
        for model, size, bucket in itertools.product(self._transformers, sizes, buckets):
            request = Flux3KleinRequest(
                WARMUP_PROMPT, model=model, width=size, height=size, seed=0, images=_warmup_references(bucket), steps=2
            )
            for text_rows in TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH.get((size, bucket or 0), TEXT_BUCKETS):
                self._generate(request, text_rows)

    def validate_request(self, request: Flux3KleinRequest) -> None:
        if request.model not in self._transformers:
            raise ValueError(f"model {request.model!r} is not loaded ({tuple(self._transformers)})")
        if request.height != request.width or request.width not in SIZES:
            raise ValueError(f"{request.width}x{request.height} is not one of the served sizes {SIZES} (square)")
        if len(request.images) > MAX_REFERENCES:
            raise ValueError(f"at most {MAX_REFERENCES} reference images")
        if request.model == "distilled" and request.guidance not in (None, 1.0):
            raise ValueError("the distilled model takes no guidance")

    def _text_rows(self, prompt: str, size: int, ref_bucket: int) -> int:
        buckets = TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH.get((size, ref_bucket), TEXT_BUCKETS)
        return text_bucket(self._prompt_encoder.tokenize(prompt, MAX_TEXT_LENGTH)[2], buckets)

    def generate(self, request: Flux3KleinRequest) -> Flux3KleinResult:
        return self._generate(request, None)

    def _generate(self, request: Flux3KleinRequest, text_rows: int | None) -> Flux3KleinResult:
        return self._result(*self._run(self._prepare(request, text_rows)))

    def _prepare(self, request: Flux3KleinRequest, text_rows: int | None) -> _Prepared:
        """The host-only part of a request: its references, prompt tokens and noise (the noise on the pre-step
        thread)."""
        self.validate_request(request)
        size = request.width
        images = [r if isinstance(r, Image.Image) else Image.open(r) for r in request.images]
        reference = images[0] if images else None
        if len(images) > 1:
            references = [prepare_multi_reference(r) for r in images]
        else:
            references = [prepare_reference(r) for r in images]
        ref_tokens = sum((c.width // DOWNSAMPLING_RATIO) * (c.height // DOWNSAMPLING_RATIO) for c in references)
        buckets = MULTI_REFERENCE_TOKEN_BUCKETS if len(references) > 1 else REFERENCE_TOKEN_BUCKETS
        ref_bucket = reference_bucket(ref_tokens, buckets) if references else 0
        timings = {}

        t0 = time.time()
        prompt = request.prompt if self._upsampler is None else self._upsampler(request.prompt, reference)
        timings["upsample"] = time.time() - t0
        seed = caption_seed(prompt) if request.seed is None else request.seed
        # The noise and the latent's host tensor are built on a helper thread while this thread dispatches the text
        # encoder; the device copy stays on this thread
        sp = self._transformers[request.model].sp_factor
        latent_job = self._latents_executor.submit(self._prepare_latent_host, seed, *latent_shape(size, size), sp)

        t0 = time.time()
        text_rows = text_rows or self._text_rows(prompt, size, ref_bucket)
        tokens = self._prompt_encoder.tokenize(prompt, text_rows)
        timings["encode"] = time.time() - t0
        return _Prepared(request, references, ref_bucket, prompt, seed, latent_job, text_rows, tokens, timings)

    def _run(self, prepared: _Prepared) -> tuple[_Prepared, torch.Tensor, int]:
        """The device part of a prepared request: its image as `[size, size * 3]` uint8 rows on the host."""
        return self._decode(prepared, *self._encode_and_denoise(prepared))

    def _release_traces(self) -> None:
        """Frees every step trace. Called before anything long-lived is allocated (a transformer state, a mask, the
        eager path's buffers): a replay writes its intermediates where they were free at capture, so a buffer allocated
        after a capture can be overwritten by that trace's replays."""
        if self._tracers:
            ttnn.synchronize_device(self._device)
        for tracer in self._tracers.values():
            tracer.release_trace()
        self._tracers.clear()

    def _step_tracer(self, transformer: Flux3KleinTransformer, state, mask: ttnn.Tensor) -> Tracer:
        """The step trace of `state` (keyed by identity: a new or evicted state releases every trace first)."""
        tracer = self._tracers.get(id(state))
        if tracer is None:
            if len(self._tracers) >= TRACE_CACHE_SIZE:
                ttnn.synchronize_device(self._device)
                self._tracers.popitem(last=False)[1].release_trace()
            # the prep run (one eager step) compiles the programs and allocates the CCL pairs a capture cannot
            step = functools.partial(_denoise_step, transformer, state, mask)
            tracer = self._tracers[id(state)] = Tracer(step, device=self._device)
        else:
            self._tracers.move_to_end(id(state))
        return tracer

    def _free_for_eager_request(self, model: str, size: int, ref_bucket: int, text_rows: int) -> None:
        """Before an eager request: the step traces go (the eager path may allocate long-lived buffers, transformer
        states and CCL pairs, a replay would overwrite), and so do other layouts' CCL pairs and transformer states
        where the mesh frees them. A traced request frees nothing: its traces hold what they captured."""
        self._release_traces()
        switched = (
            self._free_other_sizes and self._last_request_shape is not None and self._last_request_shape[1] != size
        )
        if self._free_ccl_buffers_from_side or self._free_other_sizes:
            self._free_unused_ccl_buffers(
                (model, size, ref_bucket, text_rows),
                free_others=size >= (self._free_ccl_buffers_from_side or math.inf),
                free_other_sizes=switched,
            )
        if switched:
            self._free_other_transformer_states(math.prod(latent_shape(size, size)))

    def _encode_and_denoise(self, prepared: _Prepared) -> tuple[ttnn.Tensor, int]:
        """A prepared request's denoised latent state and its cached steps."""
        request, references, ref_bucket, timings = (
            prepared.request,
            prepared.references,
            prepared.ref_bucket,
            prepared.timings,
        )
        size = request.width
        steps = request.steps or STEPS[request.model]
        guidance = GUIDANCE[request.model] if request.guidance is None else request.guidance
        guidance = None if request.model == "distilled" else guidance
        h, w = latent_shape(size, size)
        traced = self._trace and request.model == "distilled" and not (references or request.cache or self._upsampler)

        t0 = time.time()
        if not traced:
            self._free_for_eager_request(request.model, size, ref_bucket, prepared.text_rows)
        elif not self._prompt_encoder.rope_cached(prepared.tokens[1]):
            # The encoder keeps this prompt's RoPE on device, where a replay may write.
            self._release_traces()
        text = self._prompt_encoder.encode(prepared.prompt, prepared.text_rows, tokens=prepared.tokens)
        timings["encode"] += time.time() - t0

        try:
            t0 = time.time()
            image_cond = None
            # The reference encoder and the denoise need the DRAM of other layouts' states.
            if size == max(SIZES):
                self._free_other_transformer_states(math.prod(latent_shape(size, size)), ref_bucket)
            if references:
                tokens, ids = [], []
                for index, canvas in enumerate(references):
                    tokens.append(self._vae.encode(canvas))
                    ids.append(reference_ids(*latent_shape(canvas.height, canvas.width), index))
                image_cond = (torch.cat(tokens), torch.cat(ids))
            timings["encode_reference"] = time.time() - t0

            t0 = time.time()
            noise, x_host = prepared.latent_job.result()
            state, cached_steps = self._denoise(
                request.model,
                noise,
                image_ids(h, w),
                text,
                image_cond,
                ref_bucket,
                steps,
                guidance,
                request.cache,
                x_host=x_host,
                traced=traced,
            )
        finally:
            ttnn.deallocate(text[0])
        timings["denoise"] = time.time() - t0
        return state, cached_steps

    def _decode(
        self, prepared: _Prepared, state: ttnn.Tensor, cached_steps: int
    ) -> tuple[_Prepared, torch.Tensor, int]:
        """The image of a denoised request as `[size, size * 3]` uint8 rows on the host; frees the state."""
        try:
            t0 = time.time()
            decoded = self._vae.decode(state, size=prepared.request.width)
            ttnn.synchronize_device(self._device)
            prepared.timings["decode"] = time.time() - t0

            t0 = time.time()
            u8 = image_to_uint8(decoded)
            rows = tensor.to_torch(u8, mesh_axes=[None, self._vae.h_axis, self._vae.w_axis])
            ttnn.deallocate(u8)
            ttnn.deallocate(decoded)
        finally:
            ttnn.deallocate(state)
        prepared.timings["to_host"] = time.time() - t0
        return prepared, rows[0], cached_steps

    def _result(self, prepared: _Prepared, rows: torch.Tensor, cached_steps: int) -> Flux3KleinResult:
        request, timings, size = prepared.request, prepared.timings, prepared.request.width
        t0 = time.time()
        image = Image.fromarray(rows.reshape(size, size, 3).numpy())
        timings["to_host"] += time.time() - t0
        logger.info(f"FLUX 3 Klein {request.model} {size}x{size} refs {len(request.images)}: {timings}")
        return Flux3KleinResult(
            image=image, prompt=prepared.prompt, seed=prepared.seed, timings=timings, cached_steps=cached_steps
        )

    def _free_unused_ccl_buffers(self, layout: tuple, free_others: bool, free_other_sizes: bool = False) -> None:
        """Credits the CCL ping-pong pairs (keyed by shape, never evicted) the previous request used to it, then frees
        the pairs `_stale_ccl_pairs` names: a (4, 2) group cannot hold every 4096 layout's pairs."""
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
        """The allocated pairs to free before `layout`, as _free_other_transformer_states does for transformer states.
        With `other_layouts`: the pairs only other layouts of its size have used (a pair the layouts share stays once
        each has used it). With `other_sizes`: every pair no layout of its size used; otherwise those stay (freed, they
        would be re-created mid-render on that size's next request)."""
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

    def _prepare_latent_host(self, seed: int, h: int, w: int, sp: int) -> tuple[torch.Tensor, ttnn.Tensor]:
        """The noise and its padded, SP-sharded fp32 host tensor (no device access)."""
        noise = make_noise(seed, h, w)
        rows_padded = ttnn.core.roundup(noise.shape[0], sp * TILE)
        x_host = tensor.from_torch(
            pad_rows(noise, rows_padded)[None],
            device=self._device,
            dtype=ttnn.float32,
            mesh_axes=[None, self._sp_axis, None],
            on_host=True,
        )
        return noise, x_host

    def _free_other_transformer_states(self, image_rows: int, reference_length: int | None = None) -> None:
        """Frees the cached transformer states of every other layout (another size, or another reference length when
        `reference_length` is set): at the largest size, the reference encoder and the denoise need their DRAM (a TP2
        group holds twice the DiT weights)."""
        stale = [
            key
            for key in self._transformer_states
            if dict(key.lengths)["image"] != image_rows
            or reference_length is not None
            and dict(key.lengths)["image_cond"] != reference_length
        ]
        if stale:
            self._release_traces()
        for key in stale:
            self._transformer_states.pop(key).deallocate()

    def _shard_tokens(self, rows: torch.Tensor | ttnn.Tensor, sp_factor: int) -> ttnn.Tensor:
        if isinstance(rows, ttnn.Tensor):
            if rows.shape[-2] % (sp_factor * TILE):
                raise ValueError(f"{rows.shape[-2]} device rows are not a multiple of {sp_factor} tiles")
            return ttnn.mesh_partition(rows, dim=1, cluster_axis=self._sp_axis)
        rows = pad_rows(rows.to(torch.bfloat16), ttnn.core.roundup(rows.shape[0], sp_factor * TILE))
        return tensor.from_torch(
            rows[None], device=self._device, dtype=ttnn.bfloat16, mesh_axes=[None, self._sp_axis, None]
        )

    def _scalar(self, value: torch.Tensor, on_host: bool = False) -> ttnn.Tensor:
        return tensor.from_torch(
            value, device=self._device, dtype=ttnn.float32, mesh_axes=[None, None], on_host=on_host
        )

    def _step_scalars(
        self, transformer: Flux3KleinTransformer, step, on_host: bool = False
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor]:
        """A scheduler step's scalars: the timestep embedding input, the flow map's next one, and dt."""
        t_embed, t_next_embed = timestep_inputs(
            step.embedding_t, step.embedding_t_next if transformer.embeds_next_timestep else None
        )
        return (
            self._scalar(t_embed, on_host),
            self._scalar(t_next_embed, on_host) if t_next_embed is not None else None,
            self._scalar(torch.full((1, 1), step.dt), on_host),
        )

    def _transformer_state(
        self, key: tuple, transformer: Flux3KleinTransformer, layout, position_ids: dict, sample: int
    ):
        """Returns the cached transformer state under `key`, or builds a new one.

        The traces are released before a new state is built, because a replay would overwrite it. The cache keeps the
        TRANSFORMER_STATE_CACHE_SIZE most recent states.
        """
        state = self._transformer_states.get(key)
        if state is None:
            self._release_traces()
            state = self._transformer_states[key] = transformer.prepare_state(layout, position_ids, sample=sample)
            if len(self._transformer_states) > TRANSFORMER_STATE_CACHE_SIZE:
                self._transformer_states.popitem(last=False)[1].deallocate()
        else:
            self._transformer_states.move_to_end(key)
            transformer.write_logical_n(state, sample=sample)
        return state

    def _image_mask(self, rows: int, sp: int) -> ttnn.Tensor:
        """1.0 on the image's rows and 0.0 on its SP padding, cached per row count (a new one releases the traces)."""
        rows_padded = ttnn.core.roundup(rows, sp * TILE)
        mask = self._mask_cache.get((rows, rows_padded))
        if mask is None:
            self._release_traces()
            m = torch.zeros(1, rows_padded, IN_CHANNELS["image"])
            m[:, :rows] = 1.0
            mask = self._mask_cache[(rows, rows_padded)] = tensor.from_torch(
                m, device=self._device, dtype=ttnn.float32, mesh_axes=[None, self._sp_axis, None]
            )
        return mask

    @staticmethod
    def _velocity(
        transformer, branches, reference_embedded, step_inputs, dbcache, diff_masks, guidance_tt
    ) -> ttnn.Tensor:
        """One step's velocity: each sample's DiT pass (through the DBCache when one is set), combined by CFG when
        `guidance_tt` is set. Frees the step's image tokens."""
        if dbcache is not None:
            for branch, diff_mask in enumerate(diff_masks):
                dbcache.start(branch, traced=False, diff_mask=diff_mask, **step_inputs)
            velocities = dbcache.finish()
        else:
            velocities = [
                transformer(state=state, text_embedded=embedded, image_cond_embedded=reference_embedded, **step_inputs)
                for state, embedded in branches
            ]
        ttnn.deallocate(step_inputs["image_tokens"])
        if guidance_tt is None:
            (velocity,) = velocities
            return velocity
        velocity = combine_cfg(*velocities, guidance_tt)
        for v in velocities:
            ttnn.deallocate(v)
        return velocity

    def _denoise(
        self,
        model: str,
        noise: torch.Tensor,
        ids: torch.Tensor,
        text: tuple[torch.Tensor, torch.Tensor, int],
        image_cond: tuple[torch.Tensor, torch.Tensor] | None,
        reference_length: int,
        steps: int,
        guidance: float | None,
        cache_config: DBCacheConfig | None,
        x_host: ttnn.Tensor,
        traced: bool = False,
    ) -> tuple[ttnn.Tensor, int]:
        transformer = self._transformers[model]
        sp = transformer.sp_factor
        attended_reference_length = 0 if image_cond is None else image_cond[0].shape[0]
        reference_embedded = None
        if image_cond is not None:
            tokens = self._shard_tokens(pad_rows(image_cond[0], reference_length), sp)
            reference_embedded = transformer.embed_image_cond(tokens)
            ttnn.deallocate(tokens)

        def prepare_branch(branch: int, text_tokens: ttnn.Tensor, text_ids: torch.Tensor, attended_text_length: int):
            lengths = {"image": noise.shape[0], "image_cond": reference_length, "text": text_tokens.shape[-2]}
            layout = Flux3KleinSequenceLayout(sp, lengths, attended_text_length, attended_reference_length)
            position_ids = {"image": ids, "text": text_ids}
            if image_cond is not None:
                position_ids["image_cond"] = image_cond[1]
            tokens = self._shard_tokens(text_tokens, sp)
            embedded = transformer.embed_text(tokens)
            ttnn.deallocate(tokens)
            key = _transformer_state_key(model, branch, sp, lengths, attended_text_length, position_ids)
            return self._transformer_state(key, transformer, layout, position_ids, sample=branch), embedded

        branches = [prepare_branch(0, *text)]
        if guidance is not None:
            branches.append(prepare_branch(1, *self._empty_prompt_text))
        mask = self._image_mask(noise.shape[0], sp)
        # A traced request is distilled, so it has one branch and no CFG.
        if traced:
            return self._denoise_traced(transformer, *branches[0], mask, steps, x_host), 0
        x = ttnn.to_device(x_host, self._device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        guidance_tt = self._scalar(torch.tensor([[guidance]])) if guidance is not None else None
        dbcache, diff_masks = None, []
        if cache_config:
            models = [
                Flux3KleinCachedBranch(
                    transformer, state=state, text_embedded=embedded, image_cond_embedded=reference_embedded
                )
                for state, embedded in branches
            ]
            dbcache = DBCache(models, cache_config, devices=[self._device] * len(models), name="flux3_klein")
            diff_masks = [dbcache_diff_mask(state.layout, self._device, self._sp_axis) for state, _ in branches]

        scheduler = Flux3KleinScheduler(steps)
        for index in range(len(scheduler)):
            t_embed, t_next_embed, dt = self._step_scalars(transformer, scheduler.step(index))

            step_inputs = {
                "image_tokens": ttnn.typecast(x, ttnn.bfloat16),
                "t_embed": t_embed,
                "t_next_embed": t_next_embed,
            }
            velocity = self._velocity(
                transformer, branches, reference_embedded, step_inputs, dbcache, diff_masks, guidance_tt
            )
            x_new = euler_update(x, velocity, dt, mask)
            for t in (x, velocity, t_embed, t_next_embed, dt):
                if t is not None:
                    ttnn.deallocate(t)
            x = x_new
        ttnn.synchronize_device(self._device)

        cached_steps = len(dbcache.cached_steps) if dbcache is not None else 0
        for _, embedded in branches:
            ttnn.deallocate(embedded)
        for t in (reference_embedded, guidance_tt, *diff_masks):
            if t is not None:
                ttnn.deallocate(t)
        return x, cached_steps

    def _denoise_traced(self, transformer, state, embedded, mask, steps: int, x_host: ttnn.Tensor) -> ttnn.Tensor:
        """The distilled no-reference denoise loop as replays of the state's step trace. A capture keeps the tensors it
        was given as its inputs (`embedded` among them); a later request copies its text into that slot once, since a
        replay can overwrite a tensor allocated after the capture."""
        tracer = self._step_tracer(transformer, state, mask)
        slot = tracer.inputs.get("text_embedded") if tracer.trace_captured else None
        if slot is not None:
            ttnn.copy(embedded, slot)
            ttnn.deallocate(embedded)
            embedded = slot
        scheduler = Flux3KleinScheduler(steps)
        x = x_host
        for index in range(len(scheduler)):
            t_embed, t_next_embed, dt = self._step_scalars(transformer, scheduler.step(index), on_host=True)
            x = tracer(x=x, text_embedded=embedded, t_embed=t_embed, t_next_embed=t_next_embed, dt=dt)
        # the trace owns its output, and the decode frees the state it is given
        return ttnn.clone(x)

    def close(self) -> None:
        if getattr(self, "_latents_executor", None) is not None:
            self._latents_executor.shutdown(wait=True)
            self._latents_executor = None
        if self._upsampler is not None:
            self._upsampler.close()
            for t in self._upsampler_ranges:
                ttnn.deallocate(t)
        self.clear_constant_caches()
        self._prompt_encoder.close()
        for module in (*self._transformers.values(), self._text_encoder):
            module.deallocate_weights()
        self._vae.deallocate_weights()
        if self._empty_prompt_text is not None:
            ttnn.deallocate(self._empty_prompt_text[0])

    def clear_constant_caches(self) -> None:
        self._release_traces()
        for state in self._transformer_states.values():
            state.deallocate()
        for mask in self._mask_cache.values():
            ttnn.deallocate(mask)
        self._transformer_states.clear()
        self._mask_cache.clear()


def _warmup_references(bucket: int | None) -> tuple[Image.Image, ...]:
    """Square references that fill `bucket`: one for a single-reference bucket, 1 MP ones for a multi-reference one."""
    if bucket is None:
        return ()
    if bucket in REFERENCE_TOKEN_BUCKETS:
        count, tokens = 1, bucket
    else:
        count, tokens = bucket // MULTI_REFERENCE_TOKEN_BUCKETS[0], MULTI_REFERENCE_TOKEN_BUCKETS[0]
    side = math.isqrt(tokens) * DOWNSAMPLING_RATIO
    return (Image.new("RGB", (side, side)),) * count


def _denoise_step(transformer, state, mask: ttnn.Tensor, *, x, text_embedded, t_embed, t_next_embed, dt) -> ttnn.Tensor:
    """One distilled no-reference denoise step: the DiT's velocity and the Euler update (the traced step)."""
    image_tokens = ttnn.typecast(x, ttnn.bfloat16)
    velocity = transformer(
        state=state,
        text_embedded=text_embedded,
        image_cond_embedded=None,
        image_tokens=image_tokens,
        t_embed=t_embed,
        t_next_embed=t_next_embed,
    )
    ttnn.deallocate(image_tokens)
    x_new = euler_update(x, velocity, dt, mask)
    ttnn.deallocate(velocity)
    return x_new


class _TransformerStateKey(NamedTuple):
    """The transformer-state cache key: one sample's layout and token ids."""

    model: str
    sample: int
    sp_factor: int
    lengths: tuple[tuple[str, int], ...]
    attended_text_length: int
    ids_digest: tuple


def _used_only_by_other_layouts_of_size(users: set, layout: tuple) -> bool:
    return layout not in users and all(user is None or user[1] == layout[1] for user in users)


def _used_only_by_other_sizes(users: set, layout: tuple) -> bool:
    return all(user is None or user[1] != layout[1] for user in users)


def _transformer_state_key(
    model: str, index: int, sp: int, lengths: dict[str, int], attended_text_length: int, ids: dict
) -> _TransformerStateKey:
    return _TransformerStateKey(
        model, index, sp, tuple(sorted(lengths.items())), attended_text_length, _ids_digest(ids)
    )


def _ids_digest(ids: dict[str, torch.Tensor]) -> tuple:
    """A key for a request's token ids (shape + content), so a cached transformer state is reused only for identical
    ids."""
    return tuple(
        (name, tuple(t.shape), hashlib.sha1(t.contiguous().numpy().tobytes()).hexdigest())
        for name, t in sorted(ids.items())
    )


def _load_dit_state(snapshot: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    state = load_file(str(Path(snapshot) / "model.safetensors"))
    return {k: v.to(torch.bfloat16) if v.is_floating_point() else v for k, v in state.items()}
