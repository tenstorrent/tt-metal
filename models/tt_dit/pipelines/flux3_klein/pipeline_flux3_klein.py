# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import math
import queue
import threading
import time
from collections import OrderedDict, deque
from collections.abc import Callable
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
    Flux3KleinTransformerState,
    Flux3KleinSequenceLayout,
    Flux3KleinTransformer,
    timestep_inputs,
)
from ...models.vae.vae_flux3_klein import WARMUP_REFERENCE_SIZES, Flux3KleinVae
from ...parallel.config import DiTGParallelConfigNoCFG, EncoderParallelConfig, ParallelFactor
from ...parallel.manager import CCLManager, CCLOp
from ...utils import cache, tensor
from ...utils.dbcache import DBCacheConfig
from ...utils.dbcache_runner import DBCache
from ...utils.tracing import Tracer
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
    text_ids,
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
# Transformer states (RoPE tables, modulation / row-gather indices) kept on device: each is large and host-built at
# 4096.
TRANSFORMER_STATE_CACHE_SIZE = 8
# Traced requests (`trace`): image traces kept per pipeline (each holds its text layout's transformer state), and the
# trace region a group mesh opens with for them
TRACE_CACHE_SIZE = 8
TRACE_REGION_BYTES = 1 << 30
# Meshes whose pipelines free other layouts' CCL pairs (_free_unused_ccl_buffers), from this size on: DP4's (4, 2)
# groups at 4096, DP8's (2, 2) groups from 2048 (its 2048 warm-up ran out of DRAM on them); smaller sizes and other
# meshes keep them.
_FREE_CCL_BUFFERS_FROM_SIDE_BY_MESH_SHAPE = {(4, 2): 4096, (2, 2): 2048}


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
    rope: tuple[torch.Tensor, torch.Tensor] | None = None
    text: tuple[ttnn.Tensor, torch.Tensor, int] | None = None


def dit_ccl_manager(mesh_device, *, num_links: int, topology: ttnn.Topology | None, tp_axis: int) -> CCLManager:
    """The transformer's CCLManager. A Linear request on a 2-chip TP axis (DP8's (2, 2) groups) runs every CCL as a
    line, but proj_out's reduce-scatter as the fused 2-device Ring; any other request or TP axis keeps the manager's
    own topology."""
    ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)
    if topology == ttnn.Topology.Linear and tuple(mesh_device.shape)[tp_axis] == 2:
        ccl.set_topology(CCLOp.REDUCE_SCATTER, ttnn.Topology.Ring, tp_axis)
    return ccl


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
    """BFL's reference of a multi-reference edit (pipeline.prepare_multi_reference): RGB, fitted under 1 MP (sides
    floored), centre-cropped to the 16 px grid."""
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


class Flux3KleinPipeline:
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
        text_batch: int = 1,
        trace: bool = False,
    ) -> None:
        """``text_batch`` 1 (default) encodes each prompt alone; > 1 lets `serve` encode up to that many queued prompts
        at once, one per sequence-parallel row. With ``upsample`` (default off: prompts encoded as given), the prompt
        upsampler shares the first chip of ``mesh_device``, which must be opened with
        upsampler_flux3_klein.SHARED_MESH_PARAMS, and every prompt is rewritten before it is encoded. With
        ``free_other_sizes``, a request of another size than the last one frees the CCL pairs and transformer states
        only other sizes used (rebuilt on their next request), so a DP4 group holds one size's working set, not every
        size's. ``trace`` (default off: all eager) runs a text-only distilled request as one replayed trace, others
        eager, and sets ``text_batch`` to 1."""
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
        self._prompt_encoder = Flux3KleinPromptEncoder(encoder, shared, mesh_device)

        self._ccl = dit_ccl_manager(mesh_device, num_links=num_links, topology=topology, tp_axis=tp_axis)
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
            w_axis=tp_axis,
            h_axis=sp_axis,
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
        if not 0 < text_batch <= mesh_shape[sp_axis]:
            raise ValueError(f"text_batch {text_batch} must be 1 to the {mesh_shape[sp_axis]} sequence-parallel rows")
        self._text_batch = text_batch
        # `trace` (off: every request eager): a text-only distilled request (no reference, no cache) runs as ONE
        # replayed trace (prompt encoder, every denoise step, VAE decode and uint8), one per text layout, so the host
        # issues a handful of commands per image instead of ~10k ops. The mesh must have a trace region
        # (TRACE_REGION_BYTES). Batched text encodes are eager-only: with `trace` they are off, so nothing allocated
        # between replays outlives a request. Other requests run eager.
        self._trace = trace
        self._traces: OrderedDict[tuple, tuple[Tracer, Flux3KleinTransformerState]] = OrderedDict()
        self._trace_scalars: dict[tuple[str, int], list] = {}
        if trace:
            self._text_batch = 1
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
        """`snapshots` (model -> weights dir), when given, replace `models`: a caller that already resolved them."""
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
        for model in self._transformers:
            for size in sizes:
                for bucket in (None, *REFERENCE_TOKEN_BUCKETS, *multi):
                    images = ()
                    if bucket in multi:
                        n = bucket // MULTI_REFERENCE_TOKEN_BUCKETS[0]
                        side = math.isqrt(MULTI_REFERENCE_TOKEN_BUCKETS[0]) * DOWNSAMPLING_RATIO
                        images = (Image.new("RGB", (side, side)),) * n
                    elif bucket is not None:
                        side = math.isqrt(bucket) * DOWNSAMPLING_RATIO
                        images = (Image.new("RGB", (side, side)),)
                    request = Flux3KleinRequest(
                        WARMUP_PROMPT, model=model, width=size, height=size, seed=0, images=images, steps=2
                    )
                    for text_rows in TEXT_BUCKETS_BY_SIDE_AND_REFERENCE_LENGTH.get((size, bucket or 0), TEXT_BUCKETS):
                        self._generate(request, text_rows)
        if self._text_batch > 1:
            tokens = self._prompt_encoder.tokenize(WARMUP_PROMPT, TEXT_BUCKETS[0])
            rope = self._prompt_encoder.rope_rows(tokens[1])
            batch = self._text_batch
            for text in self._prompt_encoder.encode_rows(
                [tokens] * batch, [rope] * batch, self._sp_axis, self._ccl_managers[0]
            ):
                ttnn.deallocate(text[0])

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

    def serve(self, receive: Callable[[], Flux3KleinRequest | None], emit: Callable[[object], None]) -> None:
        """Answers requests in order until `receive` returns None; `emit` gets each result or exception. Requests are
        received and prepared (references, tokens, noise) on a helper thread while one runs, and each image is built and
        emitted on another, so the device does not wait for the host between queued requests. With `text_batch` > 1 the
        prepared requests of the shortest text bucket below the largest size are encoded up to that many at once, one
        per sequence-parallel row; every other request, and all at 1, alone."""
        if self._upsampler is not None:
            raise ValueError("serve needs the upsampler off: it runs on this pipeline's device")
        prepared: queue.SimpleQueue = queue.SimpleQueue()
        failed = []

        def receive_all() -> None:
            try:
                while (request := receive()) is not None:
                    try:
                        prepared.put(self._prepare(request, None))
                    except Exception as e:  # noqa: BLE001
                        prepared.put(e)
            except BaseException as e:  # noqa: BLE001
                failed.append(e)  # a request that does not arrive ends the loop, as in generate's loop
            prepared.put(None)

        def answer(run: tuple) -> None:
            try:
                result = self._result(*run)
            except Exception as e:  # noqa: BLE001
                result = e
            emit(result)

        ready, done = deque(), False

        # a daemon: if this loop raises, the caller closes the connection while the receiver may still wait on it
        threading.Thread(target=receive_all, name="flux3_klein_ahead", daemon=True).start()
        with ThreadPoolExecutor(1, thread_name_prefix="flux3_klein_emit") as out:
            while ready or not done:
                if not ready:
                    while not done and (not ready or len(ready) < self._text_batch):
                        try:
                            item = prepared.get(block=not ready)
                        except queue.Empty:
                            break
                        done = item is None
                        if not done:
                            ready.append(item)
                    ready = self._encode_rows(ready)
                    continue
                item = ready.popleft()
                if isinstance(item, Exception):
                    out.submit(emit, item)
                    continue
                try:
                    out.submit(answer, self._run(item))
                except Exception as e:  # noqa: BLE001
                    out.submit(emit, e)
        if failed:
            raise failed[0]

    def _encode_rows(self, items: deque) -> deque:
        """Encodes the batchable prompts among `items` together (`Flux3KleinPromptEncoder.encode_rows`); a failed batch
        becomes each of its requests' answer."""
        batch = [p for p in items if isinstance(p, _Prepared) and p.rope is not None]
        if len(batch) < 2:
            return items
        t0 = time.time()
        try:
            texts = self._prompt_encoder.encode_rows(
                [p.tokens for p in batch], [p.rope for p in batch], self._sp_axis, self._ccl_managers[0]
            )
        except Exception as e:  # noqa: BLE001
            return deque(e if any(p is b for b in batch) else p for p in items)
        share = (time.time() - t0) / len(batch)
        for p, text in zip(batch, texts):
            p.text = text
            p.timings["encode"] += share
        return items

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
        batched = self._text_batch > 1 and text_rows == TEXT_BUCKETS[0] and size != max(SIZES)
        rope = self._prompt_encoder.rope_rows(tokens[1]) if batched else None
        timings["encode"] = time.time() - t0
        return _Prepared(request, references, ref_bucket, prompt, seed, latent_job, text_rows, tokens, timings, rope)

    def _run(self, prepared: _Prepared) -> tuple[_Prepared, torch.Tensor, int]:
        """The device part of a prepared request: its image as `[size, size * 3]` uint8 rows on the host."""
        if self._traceable(prepared):
            return self._run_traced(prepared)
        # the eager path may allocate long-lived buffers (transformer states, CCL pairs) a replay would overwrite
        self._release_traces()
        return self._decode(prepared, *self._encode_and_denoise(prepared))

    def _traceable(self, prepared: _Prepared) -> bool:
        request = prepared.request
        return (
            self._trace
            and request.model == "distilled"
            and not prepared.references
            and not request.cache
            and request.guidance in (None, 1.0)
            and self._upsampler is None
        )

    def _release_traces(self) -> None:
        """Frees every image trace. Called before anything long-lived is allocated (a transformer state, a mask,
        scalars, the eager path's buffers): a replay writes its intermediates where they were free at capture, so a
        buffer allocated after a capture can be overwritten by that trace's replays."""
        if self._traces:
            ttnn.synchronize_device(self._device)
        for tracer, _ in self._traces.values():
            tracer.release_trace()
        self._traces.clear()

    def _run_traced(self, prepared: _Prepared) -> tuple[_Prepared, torch.Tensor, int]:
        request, timings = prepared.request, prepared.timings
        size, model = request.width, request.model
        steps = request.steps or STEPS[model]
        transformer = self._transformers[model]
        sp, device = transformer.sp_factor, self._device
        h, w = latent_shape(size, size)
        input_ids, attention_mask, valid = prepared.tokens
        length = int(input_ids.shape[-1])

        t0 = time.time()
        if self._free_ccl_buffers_from_side or self._free_other_sizes:
            # frees nothing. A new text layout's pairs are allocated during its capture, after the transformer state
            # miss below has released every earlier trace; a layout whose transformer state an eager request built
            # already has its pairs
            self._free_unused_ccl_buffers((model, size, 0, prepared.text_rows), free_others=False)
        lengths = {"image": h * w, "image_cond": 0, "text": length}
        position_ids = {"image": image_ids(h, w), "text": text_ids(length)}
        key = _transformer_state_key(model, 0, sp, lengths, valid, position_ids)
        state = self._transformer_state(
            key, transformer, Flux3KleinSequenceLayout(sp, lengths, valid, 0), position_ids, sample=0
        )
        mask = self._image_mask(h * w, sp)
        scalars = self._trace_scalars.get((model, steps))
        if scalars is None:
            self._release_traces()
            scheduler = Flux3KleinScheduler(steps)
            scalars = [self._step_scalars(transformer, scheduler.step(index)) for index in range(len(scheduler))]
            self._trace_scalars[(model, steps)] = scalars
        # each step's modulation rows for this transformer state, computed once: the trace then holds no modulation work
        modulation = state.modulation_by_schedule.get(steps)
        if modulation is None:
            self._release_traces()
            modulation = state.modulation_by_schedule[steps] = [
                transformer.step_modulation(t_embed, t_next_embed, state) for t_embed, t_next_embed, _ in scalars
            ]

        trace_key = (key, size, steps)
        entry = self._traces.get(trace_key)
        if entry is not None and self._transformer_states.get(key) is not entry[1]:
            entry[0].release_trace()
            del self._traces[trace_key]
            entry = None
        if entry is None:
            if len(self._traces) >= TRACE_CACHE_SIZE:
                ttnn.synchronize_device(device)
                self._traces.popitem(last=False)[1][0].release_trace()
            encoder, vae = self._prompt_encoder._encoder, self._vae

            def image(ids, text_mask, cos, sin, x):
                taps = encoder.forward(ids, attention_mask=text_mask, pos_embeds=(cos, sin))
                tokens = ttnn.concat(taps, dim=-1)
                for t in taps:
                    ttnn.deallocate(t)
                part = self._shard_tokens(tokens, sp)
                ttnn.deallocate(tokens)
                embedded = transformer.embed_text(part)
                ttnn.deallocate(part)
                for index, ((t_embed, t_next_embed, dt), modulation_for_step) in enumerate(zip(scalars, modulation)):
                    image_tokens = ttnn.typecast(x, ttnn.bfloat16)
                    velocity = transformer(
                        state=state,
                        text_embedded=embedded,
                        image_cond_embedded=None,
                        image_tokens=image_tokens,
                        t_embed=t_embed,
                        t_next_embed=t_next_embed,
                        modulation=modulation_for_step,
                    )
                    ttnn.deallocate(image_tokens)
                    x_new = euler_update(x, velocity, dt, mask)
                    ttnn.deallocate(velocity)
                    if index:
                        ttnn.deallocate(x)
                    x = x_new
                ttnn.deallocate(embedded)
                decoded = vae.decode(x, size=size)
                ttnn.deallocate(x)
                u8 = image_to_uint8(decoded)
                ttnn.deallocate(decoded)
                return u8

            entry = self._traces[trace_key] = (Tracer(image, device=device), state)
        else:
            self._traces.move_to_end(trace_key)

        def host(x: torch.Tensor, **kwargs) -> ttnn.Tensor:
            return tensor.from_torch(x, device=device, mesh_axes=[None] * x.dim(), on_host=True, **kwargs)

        cos, sin = self._prompt_encoder.rope_rows(attention_mask)
        inputs = (
            host(input_ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT),
            host(attention_mask.bool()),
            host(cos),
            host(sin),
            prepared.latent_job.result()[1],
        )
        timings["encode"] += time.time() - t0
        t0 = time.time()
        u8 = entry[0](*inputs, traced=True)
        rows = tensor.to_torch(u8, mesh_axes=[None, self._vae.h_axis, self._vae.w_axis])
        timings["denoise"], timings["encode_reference"], timings["decode"] = time.time() - t0, 0.0, 0.0
        timings["to_host"] = 0.0
        return prepared, rows[0], 0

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

        t0 = time.time()
        switched = (
            self._free_other_sizes and self._last_request_shape is not None and self._last_request_shape[1] != size
        )
        if self._free_ccl_buffers_from_side or self._free_other_sizes:
            self._free_unused_ccl_buffers(
                (request.model, size, ref_bucket, prepared.text_rows),
                free_others=size >= (self._free_ccl_buffers_from_side or math.inf),
                free_other_sizes=switched,
            )
        if switched:
            self._free_other_transformer_states(math.prod(latent_shape(size, size)))
        text = prepared.text or self._prompt_encoder.encode(prepared.prompt, prepared.text_rows, tokens=prepared.tokens)
        timings["encode"] += time.time() - t0

        try:
            t0 = time.time()
            image_cond = None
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
        """Credits the CCL ping-pong pairs (keyed by shape, never evicted) the previous request used to its layout and,
        with `free_others`, frees the allocated pairs only other layouts of its size have used, as
        _free_other_transformer_states does for transformer states: a DP4 group warmed on every 4096 layout otherwise
        runs out of DRAM on them. Pairs of a shape the layouts share stay once each has used them; pairs another size
        used stay too (freed, they would be re-created mid-render on its next request), unless `free_other_sizes` frees
        every pair no layout of this size used."""
        for index, ccl in enumerate(self._ccl_managers):
            for key in ccl.take_used_ping_pong_keys():
                self._ccl_buffer_users.setdefault((index, key), set()).add(self._last_request_shape)
        self._last_request_shape = layout
        if not free_others and not free_other_sizes:
            return
        live = [ccl.ping_pong_keys() for ccl in self._ccl_managers]
        stale = [
            (i, key)
            for (i, key), users in self._ccl_buffer_users.items()
            if key in live[i]
            and (
                (free_others and layout not in users and all(user is None or user[1] == layout[1] for user in users))
                or (free_other_sizes and all(user is None or user[1] != layout[1] for user in users))
            )
        ]
        if stale:
            ttnn.synchronize_device(self._device)
        for index, key in stale:
            self._ccl_managers[index].free_ping_pong_buffers([key])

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
        """Frees the cached transformer states of every other layout (every other size without `cond_rows`): at the
        largest size, the reference encoder and the denoise need their DRAM (a TP2 group holds twice the DiT weights).
        """
        self._release_traces()
        for key in list(self._transformer_states):
            lengths = dict(key.lengths)
            if (
                lengths["image"] != image_rows
                or reference_length is not None
                and lengths["image_cond"] != reference_length
            ):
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

    def _scalar(self, value: torch.Tensor) -> ttnn.Tensor:
        return tensor.from_torch(value, device=self._device, dtype=ttnn.float32, mesh_axes=[None, None])

    def _step_scalars(
        self, transformer: Flux3KleinTransformer, step
    ) -> tuple[ttnn.Tensor, ttnn.Tensor | None, ttnn.Tensor]:
        """A scheduler step's device scalars: the timestep embedding input, the flow map's next one, and dt."""
        t_embed, t_next_embed = timestep_inputs(
            step.embedding_t, step.embedding_t_next if transformer.embeds_next_timestep else None
        )
        return (
            self._scalar(t_embed),
            self._scalar(t_next_embed) if t_next_embed is not None else None,
            self._scalar(torch.full((1, 1), step.dt)),
        )

    def _transformer_state(
        self, key: tuple, transformer: Flux3KleinTransformer, layout, position_ids: dict, sample: int
    ):
        """The cached transformer state under `key`, else a new one (the image traces are released first: a replay would
        overwrite it); the transformer state cache keeps the TRANSFORMER_STATE_CACHE_SIZE most recent."""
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
        x = ttnn.to_device(x_host, self._device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        mask = self._image_mask(noise.shape[0], sp)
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
        for scalars in self._trace_scalars.values():
            for t in (t for triple in scalars for t in triple if t is not None):
                ttnn.deallocate(t)
        self._trace_scalars.clear()
        for state in self._transformer_states.values():
            state.deallocate()
        for mask in self._mask_cache.values():
            ttnn.deallocate(mask)
        self._transformer_states.clear()
        self._mask_cache.clear()


class _TransformerStateKey(NamedTuple):
    """The transformer-state cache key: one sample's layout and token ids."""

    model: str
    sample: int
    sp_factor: int
    lengths: tuple[tuple[str, int], ...]
    attended_text_length: int
    ids_digest: tuple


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
