# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, TypeVar

import diffusers
import numpy as np
import torch
import tqdm
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.pipelines.events import PipelineEventCallback, SectionEnd, SectionStart, event_section, null_callback

from ...blocks.attention_opt import total_sequence_length_tensor
from ...models.transformers.transformer_flux2 import Flux2Transformer, puts_prompt_first
from ...models.vae.vae import flat_to_row_major
from ...models.vae.vae_flux2 import Flux2VaeDecoder, Flux2VaeEncoder
from ...parallel.config import DiTGParallelConfigNoCFG, EncoderParallelConfig, Flux2VaeParallelConfig, ParallelFactor
from ...parallel.manager import CCLManager
from ...utils import cache, tensor
from ...utils.padding import PaddingConfig
from ...utils.tensor import fast_device_to_host, float_to_uint8, from_torch
from ...utils.tracing import StateTensor, Tracer
from ..pipeline_api import PipelineAPIMixin
from .prompt_encoder import PromptEncoder

if TYPE_CHECKING:
    from collections.abc import Sequence


_T = TypeVar("_T")

# The image sizes (width, height) traced calls accept by default: the square
# sizes the inference server offers. Untraced calls take other sizes too (see
# `Flux2Pipeline.__init__`).
_DEFAULT_RESOLUTIONS = ((1024, 1024), (2048, 2048))

# Untraced, `__call__` takes sizes whose sides are multiples of _SIDE_MULTIPLE
# pixels (one token) and at least _MIN_SIDE, up to the pipeline's `max_pixels`,
# where the tokens split over the SP devices.
_SIDE_MULTIPLE = 16
_MIN_SIDE = 256

# The prompt's token count, padded to it whatever the prompt.
_PROMPT_SEQUENCE_LENGTH = 512

# The transformer widths (attention heads times head size) whose linear layers
# have measured row-independent matmul configs in utils/matmul.py. Only FLUX.2
# klein 4B and its base model have this width, 3072. FLUX.2-dev (6144) has no
# measured configs, so it keeps the 1D kernel and the configs chosen per row
# count (see `Flux2Transformer`).
_ROW_INDEPENDENT_MATMUL_WIDTHS = (3072,)

# The parallel layout per mesh shape: the DiT's SP and TP axes, the text encoder's TP axis, the VAE's
# row (H) and column (W) axes, and the CCL links and topology. The VAE splits
# the image only, not the channels, since a channel split adds a reduce-scatter
# and all-gathers whose programs compile at every new image size. Rows go on the
# longer mesh axis.
_PRESETS_WH: dict[tuple[int, ...], dict] = {
    (1, 8): {
        "sp_axis": 0,
        "tp_axis": 1,
        "encoder_tp_axis": 1,
        "vae_h_axis": 1,
        "vae_w_axis": 0,
        "num_links": 1,
        "topology": ttnn.Topology.Linear,
    },
    # SP4/TP2 denoised Klein 1% faster than SP2/TP4 at 1024². H4xW2 decoded
    # faster than H2xW4 (0.56 s against 0.78); a channel split TP2 + H4 was
    # faster still (0.47 s).
    (2, 4): {
        "sp_axis": 1,
        "tp_axis": 0,
        "encoder_tp_axis": 1,
        "vae_h_axis": 1,
        "vae_w_axis": 0,
        "num_links": 1,
        "topology": ttnn.Topology.Linear,
    },
}

_PRESETS_BH: dict[tuple[int, ...], dict] = {
    (2, 2): {
        "sp_axis": 0,
        "tp_axis": 1,
        "encoder_tp_axis": 1,
        "vae_h_axis": 0,
        "vae_w_axis": 1,
        "num_links": 2,
        "topology": ttnn.Topology.Linear,
    },
    (2, 4): {
        "sp_axis": 0,
        "tp_axis": 1,
        "encoder_tp_axis": 1,
        "vae_h_axis": 1,
        "vae_w_axis": 0,
        "num_links": 2,
        "topology": ttnn.Topology.Linear,
    },
    (4, 8): {
        "sp_axis": 0,
        "tp_axis": 1,
        "encoder_tp_axis": 1,
        "vae_h_axis": 1,
        "vae_w_axis": 0,
        "num_links": 2,
        "topology": ttnn.Topology.Linear,
    },
}


class Flux2TransformerState:
    def __init__(self) -> None:
        self._tt_embedded_prompt = StateTensor()
        self._tt_guidance = StateTensor()
        self._tt_prompt_rope_cos = StateTensor()
        self._tt_prompt_rope_sin = StateTensor()
        self._tt_timestep = StateTensor()
        self._tt_sigma_difference = StateTensor()

    def __getattr__(self, name: str) -> ttnn.Tensor | None:
        return object.__getattribute__(self, f"_{name}").data


class _DenoiseState:
    """This is the denoising state of one image size, with or without a
    reference image. It holds the token sequence (latents, reference tokens and
    padding, see `_token_rows`), the mask of its latent rows, their RoPE and the
    trace."""

    def __init__(self, *, step_tracer: Tracer) -> None:
        self.step_tracer = step_tracer
        self.latents = StateTensor()
        self.latent_mask = StateTensor()
        self.rope_cos = StateTensor()
        self.rope_sin = StateTensor()
        self.combined_rope_cos = StateTensor()
        self.combined_rope_sin = StateTensor()


class Flux2Pipeline(PipelineAPIMixin):
    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        checkpoint_name: str = "black-forest-labs/FLUX.2-dev",
        parallel_config: DiTGParallelConfigNoCFG,
        encoder_parallel_config: EncoderParallelConfig,
        vae_parallel: Flux2VaeParallelConfig,
        topology: ttnn.Topology,
        num_links: int,
        height: int = 1024,
        width: int = 1024,
        resolutions: Sequence[tuple[int, int]] = _DEFAULT_RESOLUTIONS,
        max_pixels: int | None = None,
        is_fsdp: bool = False,
        dynamic_load: bool = False,
        trace_warmup: bool = False,
        vae_use_conv3d: bool = False,
        shard_prompt: bool = True,
    ) -> None:
        """Build the pipeline.

        Untraced, ``__call__`` takes a size (width, height) whose sides are
        multiples of 16 pixels and at least 256, with at most ``max_pixels``
        pixels, by default those of the largest of ``resolutions``, and whose
        tokens, with those of a reference image, leave every SP device some
        (`_token_rows`). On four SP devices that rules out text-to-image sizes
        of 257 to 288 tokens, such as 256x272. Traced, it
        takes the sizes of ``resolutions``. ``width`` and ``height`` give the
        default size. The default size is warmed up here, and with
        ``trace_warmup`` every size of ``resolutions``, untraced and traced.
        """
        self._resolutions = tuple(resolutions)
        self._max_pixels = max_pixels if max_pixels is not None else max(w * h for w, h in self._resolutions)
        if (width, height) not in self._resolutions:
            msg = f"the default size {width}x{height} is not one of the resolutions {self._resolutions}"
            raise ValueError(msg)

        self._mesh_device = mesh_device
        self._parallel_config = parallel_config
        self._encoder_parallel_config = encoder_parallel_config
        self._shard_prompt = shard_prompt

        self._vae_parallel = vae_parallel
        self._vae_use_conv3d = vae_use_conv3d

        self._height = height
        self._width = width
        self.is_fsdp = is_fsdp
        self.dynamic_load = dynamic_load

        # The denoising states by image size and whether there is a reference image, and the VAE
        # traces by image size. A pipeline without trace warmup keeps them only
        # for traced calls.
        self._trace_warmup = trace_warmup
        self._denoise_states: dict[tuple[int, int, bool], _DenoiseState] = {}
        self._vae_decoder_tracers: dict[tuple[int, int], Tracer] = {}
        self._vae_encoder_tracers: dict[tuple[int, int], Tracer] = {}

        logger.info(f"Parallel config: {parallel_config}")
        logger.info(f"Encoder parallel config: {encoder_parallel_config}")
        logger.info(f"VAE parallel: {vae_parallel}")

        self._ccl_manager = CCLManager(self._mesh_device, num_links=num_links, topology=topology)

        logger.info("loading models...")

        self.checkpoint_name = checkpoint_name

        self._torch_transformer = diffusers.Flux2Transformer2DModel.from_pretrained(
            checkpoint_name,
            subfolder="transformer",
            torch_dtype=torch.bfloat16,  # bfloat16 is the native datatype of the model
        )
        self._torch_transformer.eval()

        self._torch_vae = AutoencoderKLFlux2.from_pretrained(checkpoint_name, subfolder="vae")
        assert isinstance(self._torch_vae, AutoencoderKLFlux2)

        self._scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(checkpoint_name, subfolder="scheduler")

        logger.info("creating TT-NN transformer...")

        transformer_config = self._torch_transformer.config
        head_dim = transformer_config.attention_head_dim
        num_heads = transformer_config.num_attention_heads
        self._guidance_embeds = transformer_config.guidance_embeds
        self._num_channels_latents = 32
        self._patch_size = 2
        self._vae_scale_factor = 8
        for w, h in self._resolutions:
            for edit in (False,) if dynamic_load else (False, True):
                self._check_size(width=w, height=h, edit=edit)

        if num_heads % parallel_config.tensor_parallel.factor != 0:
            padding_config = PaddingConfig.from_tensor_parallel_factor(
                num_heads,
                head_dim,
                parallel_config.tensor_parallel.factor,
            )
        else:
            padding_config = None

        self.transformer = Flux2Transformer(
            in_channels=transformer_config.in_channels,
            num_layers=transformer_config.num_layers,
            num_single_layers=transformer_config.num_single_layers,
            attention_head_dim=head_dim,
            num_attention_heads=num_heads,
            joint_attention_dim=transformer_config.joint_attention_dim,
            out_channels=self._torch_transformer.out_channels,
            device=mesh_device,
            ccl_manager=self._ccl_manager,
            parallel_config=parallel_config,
            padding_config=padding_config,
            is_fsdp=self.is_fsdp,
            shard_prompt=self._shard_prompt,
            guidance_embeds=self._guidance_embeds,
            row_capacity=self._transformer_row_capacity(),
            row_independent_matmul_config=num_heads * head_dim in _ROW_INDEPENDENT_MATMUL_WIDTHS,
        )

        self._pos_embed = self._torch_transformer.pos_embed

        self._image_processor = VaeImageProcessor()

        logger.info("creating TT-NN text encoder...")
        self._encoder_ccl_manager = CCLManager(self._mesh_device, num_links=num_links, topology=topology)
        self._prompt_encoder = PromptEncoder(
            checkpoint_name=checkpoint_name,
            use_torch_encoder=False,
            device=self._mesh_device,
            parallel_config=self._encoder_parallel_config,
            ccl_manager=self._encoder_ccl_manager,
        )

        logger.info("creating TT-NN VAE decoder...")
        self._vae_ccl_manager = CCLManager(self._mesh_device, num_links=num_links, topology=ttnn.Topology.Linear)
        self._vae_decoder = Flux2VaeDecoder(
            out_channels=3,
            block_out_channels=[128, 256, 512, 512],
            layers_per_block=2,
            z_channels=32,
            device=self._mesh_device,
            parallel_config=self._vae_parallel,
            ccl_manager=self._vae_ccl_manager,
            use_conv3d=self._vae_use_conv3d,
        )
        # Warm the SDPA for every size up to the pixel budget, which on a 2x4
        # mesh pushes the attention past one Q chunk per core
        # (VaeAttention.warm_sdpa).
        self._vae_decoder.warm_sdpa((height, width) for width, height in self._largest_sizes())

        # Editing is not supported with dynamic loading, which would have to evict the encoder too.
        if self.dynamic_load:
            self._vae_encoder = None
        else:
            logger.info("creating TT-NN VAE encoder...")
            self._vae_encoder = Flux2VaeEncoder(
                in_channels=3,
                block_out_channels=[128, 256, 512, 512],
                layers_per_block=2,
                z_channels=32,
                device=self._mesh_device,
                parallel_config=self._vae_parallel,
                ccl_manager=self._vae_ccl_manager,
            )
            # The reference images are encoded at most at one megapixel
            # (_reference_size).
            self._vae_encoder.warm_sdpa(
                (h, w)
                for w, h in (
                    self._reference_size(width=width, height=height) for width, height in self._largest_sizes()
                )
            )
            cache.load_model(
                tt_model=self._vae_encoder,
                get_torch_state_dict=self._torch_vae.state_dict,
                model_name=os.path.basename(self.checkpoint_name),
                subfolder="vae_encoder",
                parallel_config=self._vae_parallel,
                mesh_shape=tuple(self._mesh_device.shape),
                mesh_device=self._mesh_device,
            )
        self._latents_bn_mean = self._torch_vae.bn.running_mean.float()
        self._latents_bn_std = torch.sqrt(
            self._torch_vae.bn.running_var.float() + self._torch_vae.config.batch_norm_eps
        )

        encoder = self._prompt_encoder.encoder
        dynamic = self.dynamic_load
        self.residency.register(
            self.transformer,
            {
                "get_torch_state_dict": self._torch_transformer.state_dict,
                "model_name": os.path.basename(self.checkpoint_name),
                "subfolder": Flux2Transformer.WEIGHT_CACHE_SUBFOLDER,
                "parallel_config": self._parallel_config,
                "mesh_shape": tuple(self._mesh_device.shape),
                "mesh_device": self._mesh_device,
                "is_fsdp": self.is_fsdp,
            },
            evicts=[encoder, self._vae_decoder] if dynamic else [],
        )
        self.residency.register(encoder, self._prompt_encoder.spec, evicts=[self.transformer] if dynamic else [])
        self.residency.register(
            self._vae_decoder,
            {
                "get_torch_state_dict": self._torch_vae.state_dict,
                "model_name": os.path.basename(self.checkpoint_name),
                "subfolder": "vae",
                "parallel_config": self._vae_parallel,
                "mesh_shape": tuple(self._mesh_device.shape),
                "mesh_device": self._mesh_device,
            },
            evicts=[self.transformer] if dynamic else [],
        )

        # Load in reverse order of use so the first-used model (encoder) stays loaded before __call__.
        self._prepare_vae()
        self._prepare_transformer()
        self._prepare_prompt_encoder()

        self.ts = Flux2TransformerState()

        sp_axis = self._parallel_config.sequence_parallel.mesh_axis
        text_ids = _prepare_ids(text_sequence_length=_PROMPT_SEQUENCE_LENGTH)
        prompt_rope_cos, prompt_rope_sin = self._pos_embed.forward(text_ids)
        # Store rope tensors pre-shaped as (1, 1, seq, head_dim) so attention blocks never
        # need to reshape per-call (2800 ops per inference). SP sharding is on dim 2 (seq).
        # When sharding the prompt across SP, the prompt rope must be sharded the same way (on the
        # sequence dim) so per-rank tokens get their matching rope positions before the attention
        # gathers q/k/v back to full length.
        prompt_rope_mesh_axes = [None, None, sp_axis, None] if self._shard_prompt else None
        self.ts._tt_prompt_rope_cos.update(
            prompt_rope_cos.unsqueeze(0).unsqueeze(0), False, mesh_axes=prompt_rope_mesh_axes, device=self._mesh_device
        )
        self.ts._tt_prompt_rope_sin.update(
            prompt_rope_sin.unsqueeze(0).unsqueeze(0), False, mesh_axes=prompt_rope_mesh_axes, device=self._mesh_device
        )

        # Untraced, a size needs no warmup of its own, so warming the default
        # size is enough. With trace warmup every size runs untraced before the
        # first capture, since each size is captured on its own and the buffers
        # its first run allocates and keeps, such as its denoising state, would
        # otherwise be allocated after an earlier trace was captured, and that
        # trace's replay would overwrite them.
        edits = (False, True) if self._vae_encoder is not None else (False,)
        warm_sizes = self._resolutions if trace_warmup else ((self._width, self._height),)
        for width, height in warm_sizes:
            for edit in edits:
                self.warmup(width=width, height=height, edit=edit, warmup_info="e2e warmup")
        if trace_warmup:
            for width, height in self._resolutions:
                for edit in edits:
                    self.warmup(width=width, height=height, edit=edit, traced=True, warmup_info="trace warmup")
                    # TODO: INVESTIGATE. For some reason, the VAE time still incures some overhead without this extra trace
                    self.warmup(
                        width=width,
                        height=height,
                        edit=edit,
                        traced=True,
                        warmup_info="steady state trace warmup for VAE",
                    )

    @property
    def resolutions(self) -> tuple[tuple[int, int], ...]:
        """Return the image sizes (width, height) that traced calls accept."""
        return self._resolutions

    @property
    def max_pixels(self) -> int:
        """Return the largest number of pixels an image may have in an untraced
        call."""
        return self._max_pixels

    def _check_size(self, *, width: int, height: int, edit: bool) -> None:
        if width % _SIDE_MULTIPLE or height % _SIDE_MULTIPLE:
            msg = f"{width}x{height}: the sides must be multiples of {_SIDE_MULTIPLE} pixels"
            raise ValueError(msg)
        if min(width, height) < _MIN_SIDE:
            msg = f"{width}x{height}: the sides must be at least {_MIN_SIDE} pixels"
            raise ValueError(msg)
        if width * height > self._max_pixels:
            msg = f"{width}x{height}: more than the {self._max_pixels} pixels the pipeline was built for"
            raise ValueError(msg)
        token = self._vae_scale_factor * self._patch_size
        tokens = (width // token) * (height // token)
        if edit:
            reference_width, reference_height = self._reference_size(width=width, height=height)
            tokens += (reference_width // token) * (reference_height // token)
        try:
            self._token_rows(tokens)
        except ValueError as e:
            msg = f"{width}x{height}{' with a reference image' if edit else ''}: {e}"
            raise ValueError(msg) from None

    def _largest_sizes(self) -> list[tuple[int, int]]:
        """Return, for each width that `__call__` accepts, the size (width,
        height) with the most pixels, together with the resolutions. The token
        buffers and the warm-ups are sized for these sizes. Every size is at
        most one of these on both sides."""
        sizes = list(self._resolutions)
        for width in range(_MIN_SIDE, self._max_pixels // _MIN_SIDE + 1, _SIDE_MULTIPLE):
            height = self._max_pixels // width // _SIDE_MULTIPLE * _SIDE_MULTIPLE
            if height >= _MIN_SIDE:
                sizes.append((width, height))
        return sizes

    def warmup(
        self, *, width: int, height: int, edit: bool = False, traced: bool = False, warmup_info: str = "warmup"
    ) -> None:
        logger.info(
            f"Warming up pipeline at {width}x{height}{' with a reference image' if edit else ''}: {warmup_info}..."
        )
        self.__call__(
            prompts=["warmup"],
            num_inference_steps=2,
            seed=0,
            width=width,
            height=height,
            images=[Image.new("RGB", (width, height), (128, 128, 128))] if edit else None,
            traced=traced,
        )

    def _prepare_transformer(self) -> None:
        self.residency.load(self.transformer)
        ttnn.synchronize_device(self._mesh_device)

    def _prepare_prompt_encoder(self) -> None:
        self.residency.load(self._prompt_encoder.encoder)
        ttnn.synchronize_device(self._mesh_device)

    def _prepare_vae(self) -> None:
        self.residency.load(self._vae_decoder)
        ttnn.synchronize_device(self._mesh_device)

    @staticmethod
    def create_pipeline(
        *,
        mesh_device: ttnn.MeshDevice,
        sp_axis: int | None = None,
        tp_axis: int | None = None,
        encoder_tp_axis: int | None = None,
        vae_tp_axis: int | None = None,
        vae_h_axis: int | None = None,
        vae_w_axis: int | None = None,
        num_links: int | None = None,
        topology: ttnn.Topology | None = None,
        width: int = 1024,
        height: int = 1024,
        resolutions: Sequence[tuple[int, int]] = _DEFAULT_RESOLUTIONS,
        max_pixels: int | None = None,
        is_fsdp: bool = False,
        dynamic_load: bool = False,
        trace_warmup: bool = False,
        checkpoint_name: str = "black-forest-labs/FLUX.2-dev",
        vae_use_conv3d: bool = False,
        shard_prompt: bool = True,
    ) -> Flux2Pipeline:
        """Build a pipeline; the parallel layout arguments left as ``None`` come from the mesh's preset.

        The VAE axes come from the preset only when none of them is given. The presets do not set
        ``is_fsdp`` or ``dynamic_load``: FLUX.2-dev needs both on 2x2, Klein neither.

        With ``dynamic_load``, loading a component releases the traces that depend on the weights it
        evicts, and the next traced call captures them again, so serving should run without it.
        """
        mesh_shape = tuple(mesh_device.shape)
        preset = (_PRESETS_BH if ttnn.device.is_blackhole() else _PRESETS_WH).get(mesh_shape)

        def from_preset(name: str, value: _T | None) -> _T:
            if value is not None:
                return value
            if preset is None:
                msg = f"{name} is required: there is no FLUX.2 preset for mesh shape {mesh_shape}"
                raise ValueError(msg)
            return preset[name]

        sp_axis = from_preset("sp_axis", sp_axis)
        tp_axis = from_preset("tp_axis", tp_axis)
        encoder_tp_axis = from_preset("encoder_tp_axis", encoder_tp_axis)
        num_links = from_preset("num_links", num_links)
        topology = from_preset("topology", topology)
        if vae_tp_axis is None and vae_h_axis is None and vae_w_axis is None:
            vae_h_axis = from_preset("vae_h_axis", vae_h_axis)
            vae_w_axis = from_preset("vae_w_axis", vae_w_axis)

        dit_parallel_config = DiTGParallelConfigNoCFG(
            tensor_parallel=ParallelFactor(factor=int(mesh_device.shape[tp_axis]), mesh_axis=tp_axis),
            sequence_parallel=ParallelFactor(factor=int(mesh_device.shape[sp_axis]), mesh_axis=sp_axis),
        )
        encoder_parallel_config = EncoderParallelConfig(
            tensor_parallel=ParallelFactor(factor=int(mesh_device.shape[encoder_tp_axis]), mesh_axis=encoder_tp_axis)
        )
        vae_parallel = Flux2VaeParallelConfig.from_axes(
            mesh_device, tp_axis=vae_tp_axis, h_axis=vae_h_axis, w_axis=vae_w_axis
        )

        return Flux2Pipeline(
            mesh_device=mesh_device,
            checkpoint_name=checkpoint_name,
            parallel_config=dit_parallel_config,
            encoder_parallel_config=encoder_parallel_config,
            vae_parallel=vae_parallel,
            topology=topology,
            num_links=num_links,
            width=width,
            height=height,
            resolutions=resolutions,
            max_pixels=max_pixels,
            is_fsdp=is_fsdp,
            dynamic_load=dynamic_load,
            trace_warmup=trace_warmup,
            vae_use_conv3d=vae_use_conv3d,
            shard_prompt=shard_prompt,
        )

    def __call__(
        self,
        *,
        num_images_per_prompt: int = 1,
        guidance_scale: float = 4.0,
        prompts: Sequence[str],
        num_inference_steps: int,
        prompt_upsample_temperature: float | None = None,  # prompt upsampling is currently very slow
        seed: int | None = None,
        width: int | None = None,
        height: int | None = None,
        images: Sequence[Image.Image] | None = None,
        traced: bool = False,
        on_event: PipelineEventCallback | None = None,
    ) -> list[Image.Image]:
        """Generate an image, or edit one if ``images`` holds a reference image.

        ``width`` and ``height`` default to the size the pipeline was created with. Untraced they
        can be any size `__init__` describes, traced one of ``resolutions``. The reference image is center-cropped to the output's aspect ratio and
        resized to the output size, at most one megapixel. Each size gets its own
        traces, with and without a reference, captured on the first traced call.
        """
        if images and len(images) > 1:
            msg = "editing with more than one reference image is not supported"
            raise NotImplementedError(msg)
        if images and self._vae_encoder is None:
            msg = "editing is not supported with dynamic loading"
            raise NotImplementedError(msg)
        reference_image = images[0] if images else None

        width = width if width is not None else self._width
        height = height if height is not None else self._height
        self._check_size(width=width, height=height, edit=reference_image is not None)
        if traced and (width, height) not in self._resolutions:
            msg = f"traced, {width}x{height} is not one of the resolutions {self._resolutions}"
            raise ValueError(msg)

        on_event = on_event if on_event is not None else null_callback
        on_event(SectionStart("total"))

        prompt_count = len(prompts)

        sp_axis = self._parallel_config.sequence_parallel.mesh_axis

        assert num_images_per_prompt == 1, "generating multiple images is not supported"
        assert prompt_count == 1, "generating multiple images is not supported"

        latents_height = height // self._vae_scale_factor
        latents_width = width // self._vae_scale_factor
        transformer_batch_size = prompt_count * num_images_per_prompt
        spatial_sequence_length = (latents_height // self._patch_size) * (latents_width // self._patch_size)

        logger.info("encoding prompts...")

        with event_section(on_event, "encoder"):
            self._prepare_prompt_encoder()
            if prompt_upsample_temperature is not None:
                prompts = self._prompt_encoder.upsample(
                    prompts,
                    max_length=224,  # TODO: this should be higher
                    temperature=prompt_upsample_temperature,
                    traced=traced,
                )

            prompt_embeds, _mask = self._prompt_encoder.encode(
                prompts,
                num_images_per_prompt=num_images_per_prompt,
                sequence_length=_PROMPT_SEQUENCE_LENGTH,
                traced=traced,
            )
            _, prompt_sequence_length, _ = prompt_embeds.shape

        if reference_image is not None:
            logger.info("encoding the reference image...")
            with event_section(on_event, "image_encoder"):
                reference, reference_ids = self._encode_reference(
                    reference_image, width=width, height=height, traced=traced
                )
            reference_sequence_length = reference.shape[1]
        else:
            reference = reference_ids = None
            reference_sequence_length = 0

        logger.info("preparing timesteps...")
        timesteps, sigmas = _schedule(
            self._scheduler,
            step_count=num_inference_steps,
            spatial_sequence_length=spatial_sequence_length,
        )

        guidance = torch.full([transformer_batch_size], fill_value=guidance_scale)

        logger.info("preparing latents...")

        # The noise of diffusers' FLUX.2 pipelines in bfloat16 for the same seed: drawn on the CPU in
        # the patchified layout, one token per row.
        generator = torch.Generator("cpu").manual_seed(seed) if seed is not None else None
        p = self._patch_size
        shape = [transformer_batch_size, self._num_channels_latents * p * p, latents_height // p, latents_width // p]
        latents = torch.randn(shape, generator=generator, dtype=torch.bfloat16).flatten(2).transpose(1, 2).float()

        state = self._denoise_state(width, height, edit=reference is not None, traced=traced)
        image_ids = _prepare_ids(height=latents_height // self._patch_size, width=latents_width // self._patch_size)
        rope_cos, rope_sin = self._pos_embed.forward(image_ids)

        # The transformer runs on one sequence of the latents, the reference
        # tokens and padding, split evenly over the SP devices (see
        # `_token_rows`); the RoPE is arranged the same way. The step only
        # updates the latent rows, so the reference and padding rows stay as
        # they are.
        rows = self._token_rows(spatial_sequence_length + reference_sequence_length)
        padding = rows - spatial_sequence_length - reference_sequence_length
        sequence = [latents] if reference is None else [latents, reference.expand(latents.shape[0], -1, -1)]
        sequence = torch.cat([*sequence, latents.new_zeros(latents.shape[0], padding, latents.shape[2])], dim=1)
        latent_mask = torch.zeros_like(sequence)
        latent_mask[:, :spatial_sequence_length] = 1
        if reference is not None:
            reference_rope_cos, reference_rope_sin = self._pos_embed.forward(reference_ids)
            rope_cos = torch.cat([rope_cos, reference_rope_cos])
            rope_sin = torch.cat([rope_sin, reference_rope_sin])
        rope_cos = torch.cat([rope_cos, rope_cos.new_zeros(padding, rope_cos.shape[1])])
        rope_sin = torch.cat([rope_sin, rope_sin.new_zeros(padding, rope_sin.shape[1])])

        state.latents.update(self._to_device(sequence, mesh_axes=[None, sp_axis, None]), traced)
        state.latent_mask.update(self._to_device(latent_mask, mesh_axes=[None, sp_axis, None]), traced)

        # Store rope tensors pre-shaped as (1, 1, seq, head_dim) so attention blocks never
        # need to reshape per-call. SP sharding is on dim 2 (seq).
        rope_mesh_axes = [None, None, sp_axis, None]
        state.rope_cos.update(self._to_device(rope_cos[None, None], mesh_axes=rope_mesh_axes), traced)
        state.rope_sin.update(self._to_device(rope_sin[None, None], mesh_axes=rope_mesh_axes), traced)

        # The single blocks run on the concatenated prompt and spatial sequence,
        # in the order of the transformer's `prompt_first`, and need the
        # matching rope. It is constant across the denoising steps, so concat
        # once here.
        def combined(spatial_rope: ttnn.Tensor, prompt_rope: ttnn.Tensor) -> ttnn.Tensor:
            parts = [prompt_rope, spatial_rope] if self.transformer.prompt_first else [spatial_rope, prompt_rope]
            return ttnn.concat(parts, dim=2, runtime_rows=True)

        state.combined_rope_cos.update(combined(state.rope_cos.data, self.ts.tt_prompt_rope_cos), traced)
        state.combined_rope_sin.update(combined(state.rope_sin.data, self.ts.tt_prompt_rope_sin), traced)

        if self._guidance_embeds:
            self.ts._tt_guidance.update(guidance.unsqueeze(1), traced, device=self._mesh_device)

        logger.info("denoising...")
        self._prepare_transformer()

        # The prompt is fixed for the whole generation, so run its input projection once here
        # instead of once per denoising step.
        prompt_embeds_mesh_axes = [None, sp_axis, None] if self._shard_prompt else None
        tt_prompt_embeds = from_torch(prompt_embeds, device=self._mesh_device, mesh_axes=prompt_embeds_mesh_axes)
        self.ts._tt_embedded_prompt.update(self.transformer.context_embedder(tt_prompt_embeds), traced)
        ttnn.deallocate(tt_prompt_embeds)

        # The token count the attention reads at run time. Traced, it goes in as
        # a host tensor, which the step's Tracer copies into the trace's own
        # input on every replay.
        total_sequence_length = total_sequence_length_tensor(
            spatial_sequence_length + reference_sequence_length + prompt_sequence_length,
            self._mesh_device,
            on_host=traced,
        )

        with event_section(on_event, "denoising"):
            for i, t in enumerate(tqdm.tqdm(timesteps)):
                with event_section(on_event, f"denoising_step_{i}"):
                    sigma_difference = (sigmas[i + 1] - sigmas[i]).item()

                    self.ts._tt_timestep.update(
                        torch.full([1, 1], fill_value=float(t)),
                        device=self._mesh_device,
                        dtype=ttnn.float32,
                        traced=traced,
                    )

                    self.ts._tt_sigma_difference.update(
                        torch.full([1, 1], fill_value=sigma_difference),
                        device=self._mesh_device,
                        dtype=ttnn.float32,
                        traced=traced,
                    )

                    step_inputs = {
                        "spatial": state.latents.data,
                        "latent_mask": state.latent_mask.data,
                        "embedded_prompt": self.ts.tt_embedded_prompt,
                        "timestep": self.ts.tt_timestep,
                        "guidance": self.ts.tt_guidance,
                        "sigma_difference": self.ts.tt_sigma_difference,
                        "spatial_rope": (state.rope_cos.data, state.rope_sin.data),
                        "prompt_rope": (self.ts.tt_prompt_rope_cos, self.ts.tt_prompt_rope_sin),
                        "combined_rope": (state.combined_rope_cos.data, state.combined_rope_sin.data),
                        "spatial_sequence_length": spatial_sequence_length + reference_sequence_length,
                        "prompt_sequence_length": prompt_sequence_length,
                        "total_sequence_length": total_sequence_length,
                    }
                    state.step_tracer(**step_inputs, traced=traced)

        logger.info("decoding image...")
        with event_section(on_event, "vae"):
            self._prepare_vae()

            # Latents arrive SP-sharded on dim=1 (patchified token dim). The
            # decoder undoes the patchify on the host and uploads the result
            # split over its H and W axes.
            latents = tensor.to_torch(state.latents.data, mesh_axes=(None, sp_axis, None))[:, :spatial_sequence_length]
            tt_latents = self._vae_decoder.preprocess_and_unpatchify(
                latents, height=latents_height, width=latents_width
            )
            masks = self._vae_decoder.padding_masks(height=latents_height, width=latents_width)
            ratio = self._vae_decoder.padded_to_real_ratio(height=latents_height, width=latents_width)

            if self._keeps_size_state(traced, width=width, height=height):
                tracer = self._vae_decoder_tracers.get((width, height))
                if tracer is None:
                    tracer = Tracer(self._vae_decoder.forward, device=self._mesh_device, clone_prep_inputs=False)
                    self._vae_decoder_tracers[width, height] = tracer
                tt_decoded_output = tracer(tt_latents, masks, ratio, traced=traced)
            else:
                tt_decoded_output = self._vae_decoder.forward(tt_latents, masks, ratio)
            # The decoder's output is flat, [N, 1, H * W, 3] tiled.
            # float_to_uint8 maps it in tiles and untilizes the flat tensor, and
            # the uint8 image is then made [N, H, W, 3] as a view.
            image_hw = self._vae_decoder.output_hw((tt_latents.shape[1], tt_latents.shape[2]))
            tt_image = float_to_uint8(tt_decoded_output, runtime_shape=self._vae_decoder.runtime_shape)
            tt_image = ttnn.reshape(tt_image, (tt_image.shape[0], *image_hw, tt_image.shape[-1]))
            decoded_output = fast_device_to_host(
                tt_image,
                self._mesh_device,
                self._vae_decoder.output_concat_dims(),
                ccl_manager=self._vae_ccl_manager,
            )
            # The decoder extends latents that do not split over its devices
            # with zeros; crop that back.
            output = [Image.fromarray(image[:height, :width].contiguous().numpy()) for image in decoded_output]

        on_event(SectionEnd("total"))
        return output

    def _keeps_size_state(self, traced: bool, *, width: int, height: int) -> bool:
        """Return whether a call at output size (width, height) keeps its
        size's denoising state and VAE tracers. A trace fixes its inputs'
        buffers, so a traced size needs its own. A pipeline with trace warmup
        also keeps them for untraced calls at its resolutions, which allocate
        them before the first capture. Untraced calls at other sizes keep
        nothing, since any size is accepted and kept state would grow with
        each new one."""
        return traced or (self._trace_warmup and (width, height) in self._resolutions)

    def _denoise_state(self, width: int, height: int, *, edit: bool, traced: bool) -> _DenoiseState:
        # The step updates the latents in place, so the run before the capture works on copies.
        if not self._keeps_size_state(traced, width=width, height=height):
            return _DenoiseState(step_tracer=Tracer(self._step, device=self._mesh_device, clone_prep_inputs=True))
        state = self._denoise_states.get((width, height, edit))
        if state is None:
            state = _DenoiseState(step_tracer=Tracer(self._step, device=self._mesh_device, clone_prep_inputs=True))
            self._denoise_states[width, height, edit] = state
        return state

    def _to_device(self, x: torch.Tensor, *, mesh_axes: Sequence[int | None]) -> ttnn.Tensor:
        """Convert a tensor whose size follows the image size to bfloat16 tiles
        on the host, then move it to the device. Converting on the device, as
        ttnn.from_torch does when it can, runs a tilize and a typecast whose
        programs compile at every new size."""
        host = from_torch(x, device=self._mesh_device, mesh_axes=mesh_axes, on_host=True)
        return ttnn.to_device(host, self._mesh_device)

    def _reference_size(self, *, width: int, height: int) -> tuple[int, int]:
        """Return the size (width, height) at which a reference image is encoded
        for an output of the given size. It is the output size scaled down to at
        most one megapixel and rounded down to whole tokens and, along each axis
        the VAE encoder splits, to whole latent rows per device."""
        scale = min(1.0, math.sqrt(1024 * 1024 / (width * height)))
        token = self._vae_scale_factor * self._patch_size

        def multiple(split: ParallelFactor | None) -> int:
            factor = split.factor if split is not None else 1
            return math.lcm(token, self._vae_scale_factor * factor)

        w_multiple = multiple(self._vae_parallel.w_parallel)
        h_multiple = multiple(self._vae_parallel.h_parallel)
        return int(width * scale) // w_multiple * w_multiple, int(height * scale) // h_multiple * h_multiple

    def _transformer_row_capacity(self) -> int:
        """Return the most tokens per device the transformer sees at any size
        `__call__` accepts, rounded up to whole tiles. The count includes the
        single blocks' spatial, reference and prompt tokens of an edit, or
        leaves out the reference when dynamic loading rules out editing. A
        reference has at most a megapixel (`_reference_size`), and fewer pixels
        than the image."""
        sp_factor = self._parallel_config.sequence_parallel.factor
        token_size = self._vae_scale_factor * self._patch_size
        prompt_rows = -(-_PROMPT_SEQUENCE_LENGTH // sp_factor) if self._shard_prompt else _PROMPT_SEQUENCE_LENGTH
        spatial_tokens = max((height // token_size) * (width // token_size) for width, height in self._largest_sizes())
        reference_tokens = 0 if self.dynamic_load else min(1024 * 1024, self._max_pixels) // token_size**2
        tokens = spatial_tokens + reference_tokens
        token_rows = self._token_rows(tokens) if self._prompt_first() else -(-tokens // sp_factor) * sp_factor
        rows = token_rows // sp_factor + prompt_rows
        return -(-rows // ttnn.TILE_SIZE) * ttnn.TILE_SIZE

    def _prompt_first(self) -> bool:
        """Return the transformer's `prompt_first`, which is known before the
        transformer is built."""
        return puts_prompt_first(
            shard_prompt=self._shard_prompt, sp_factor=self._parallel_config.sequence_parallel.factor
        )

    def _token_rows(self, tokens: int) -> int:
        """Return the number of rows of the transformer's token sequence for
        ``tokens`` latent and reference tokens, padded to whole tiles per SP
        device with all the padding at the end of the last device. The attention
        masks only the end of the whole sequence, so padding anywhere else would
        take part in it. Without the prompt in front in the single blocks
        (`prompt_first`), the padding would sit before the last device's prompt,
        so the sequence is not padded and must split evenly."""
        sp_factor = self._parallel_config.sequence_parallel.factor
        if not self._prompt_first():
            if tokens % sp_factor:
                msg = f"{tokens} tokens do not split over {sp_factor} devices without a sequence-parallel prompt"
                raise ValueError(msg)
            return tokens
        per_device = -(-tokens // (ttnn.TILE_SIZE * sp_factor)) * ttnn.TILE_SIZE
        if tokens <= (sp_factor - 1) * per_device:
            msg = f"{tokens} tokens leave a device without any over {sp_factor} devices"
            raise ValueError(msg)
        return per_device * sp_factor

    def _encode_reference(
        self, image: Image.Image, *, width: int, height: int, traced: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a reference image into normalized latent tokens and their position ids.

        The image is center-cropped to the aspect ratio of the output and resized to the output
        size, scaled down to at most one megapixel.
        """
        assert self._vae_encoder is not None

        multiple = self._vae_scale_factor * self._patch_size
        reference_width, reference_height = self._reference_size(width=width, height=height)

        image = image.convert("RGB")
        crop_width = min(image.width, round(image.height * width / height))
        crop_height = min(image.height, round(image.width * height / width))
        left = (image.width - crop_width) // 2
        top = (image.height - crop_height) // 2
        image = image.crop((left, top, left + crop_width, top + crop_height))
        image = image.resize((reference_width, reference_height), Image.Resampling.LANCZOS)

        pixels = torch.from_numpy(np.asarray(image)).float()[None] / 127.5 - 1.0
        h_axis = self._vae_parallel.h_parallel.mesh_axis if self._vae_parallel.h_parallel is not None else None
        w_axis = self._vae_parallel.w_parallel.mesh_axis if self._vae_parallel.w_parallel is not None else None
        # bfloat16 in torch, so from_torch does no device tilize/typecast, which compiles per size;
        # converting in ttnn on the host is slower (about 45 ms against 20 ms at 1024²).
        tt_pixels = from_torch(
            pixels.to(torch.bfloat16),
            device=self._mesh_device,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[None, h_axis, w_axis, None],
        )

        if self._keeps_size_state(traced, width=width, height=height):
            tracer = self._vae_encoder_tracers.get((reference_width, reference_height))
            if tracer is None:
                tracer = Tracer(self._vae_encoder.forward, device=self._mesh_device, clone_prep_inputs=False)
                self._vae_encoder_tracers[reference_width, reference_height] = tracer
            tt_latents = tracer(tt_pixels, traced=traced)
        else:
            tt_latents = self._vae_encoder.forward(tt_pixels)

        # The encoder leaves its output split over the H and W axes; the host
        # assembles it, as for the decoded image, so on a single host no gather
        # program is built per reference size.
        latents = fast_device_to_host(
            flat_to_row_major(
                tt_latents,
                self._vae_encoder.output_hw((tt_pixels.shape[1], tt_pixels.shape[2])),
                runtime_shape=self._vae_encoder.runtime_shape,
            ),
            self._mesh_device,
            self._vae_encoder.output_concat_dims(),
            ccl_manager=self._vae_ccl_manager,
        ).float()
        tokens = (self._patchify(latents) - self._latents_bn_mean) / self._latents_bn_std
        # As diffusers, the first reference image is at time 10.
        ids = _prepare_ids(
            height=reference_height // multiple,
            width=reference_width // multiple,
            time=10,
        )
        return tokens, ids

    def _step(
        self,
        *,
        spatial: ttnn.Tensor,
        latent_mask: ttnn.Tensor,
        embedded_prompt: ttnn.Tensor,
        timestep: ttnn.Tensor,
        guidance: ttnn.Tensor | None,
        sigma_difference: ttnn.Tensor,
        spatial_rope: tuple[ttnn.Tensor, ttnn.Tensor],
        prompt_rope: tuple[ttnn.Tensor, ttnn.Tensor],
        combined_rope: tuple[ttnn.Tensor, ttnn.Tensor],
        spatial_sequence_length: int,
        prompt_sequence_length: int,
        total_sequence_length: ttnn.Tensor,
    ) -> None:
        noise_pred = self.transformer.forward(
            spatial=spatial,
            embedded_prompt=embedded_prompt,
            timestep=timestep,
            guidance=guidance,
            spatial_rope=spatial_rope,
            prompt_rope=prompt_rope,
            combined_rope=combined_rope,
            spatial_sequence_length=spatial_sequence_length,
            prompt_sequence_length=prompt_sequence_length,
            total_sequence_length=total_sequence_length,
        )
        # Only the latent rows change. The reference and padding rows keep their
        # values, also where the transformer's output there is not finite.
        ttnn.multiply_(noise_pred, sigma_difference)
        ttnn.add_(spatial, ttnn.where(latent_mask, noise_pred, 0.0))

    def _patchify(self, latents: torch.Tensor) -> torch.Tensor:
        # N, H, W, C -> N, (H / P) * (W / P), C * P * P
        batch_size, height, width, channels = latents.shape
        p = self._patch_size

        if height % p != 0 or width % p != 0:
            msg = f"height ({height}) and width ({width}) must be divisible by patch_size ({p})"
            raise ValueError(msg)

        latents = latents.reshape([batch_size, height // p, p, width // p, p, channels])
        return latents.permute(0, 1, 3, 5, 2, 4).flatten(3, 5).flatten(1, 2)


def _schedule(
    scheduler: FlowMatchEulerDiscreteScheduler,
    *,
    step_count: int,
    spatial_sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    scheduler.set_timesteps(
        sigmas=np.linspace(1.0, 1 / step_count, step_count),
        mu=compute_empirical_mu(image_seq_len=spatial_sequence_length, num_steps=step_count),
    )

    timesteps = scheduler.timesteps
    sigmas = scheduler.sigmas

    assert isinstance(timesteps, torch.Tensor)
    assert isinstance(sigmas, torch.Tensor)

    return timesteps, sigmas


# From https://github.com/black-forest-labs/flux2/blob/ab7cca68018ad3ceadcace9d6ecb1bc1f6f46b4e/src/flux2/sampling.py#L251C1-L266C21
def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666

    if image_seq_len > 4300:
        mu = a2 * image_seq_len + b2
        return float(mu)

    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1

    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    mu = a * num_steps + b

    return float(mu)


def _prepare_ids(*, height: int = 1, width: int = 1, text_sequence_length: int = 1, time: int = 0) -> torch.Tensor:
    t = torch.tensor([time])
    h = torch.arange(height)
    w = torch.arange(width)
    s = torch.arange(text_sequence_length)

    return torch.cartesian_prod(t, h, w, s)
