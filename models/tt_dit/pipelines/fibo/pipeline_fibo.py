# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import tqdm
from diffusers.image_processor import VaeImageProcessor
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from loguru import logger
from PIL import Image

import ttnn
from models.tt_dit.models.transformers.transformer_fibo import FiboCheckpoint
from models.tt_dit.models.vae.vae_wan_2d import WanVaeDecoder2DAdapter, WanVaeEncoder2DAdapter
from models.tt_dit.parallel.config import DiTParallelConfig, EncoderParallelConfig, VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.cfg import CFGCombiner, create_submeshes, submesh_shape
from models.tt_dit.pipelines.events import PipelineEventCallback, SectionEnd, SectionStart, null_callback
from models.tt_dit.pipelines.fibo.text_encoder import TextEncoder
from models.tt_dit.pipelines.fibo.vlm import Vlm, clean
from models.tt_dit.pipelines.pipeline_api import (
    PipelineAPIMixin,
    base_device_params,
    finish_device_params,
    lookup_preset,
)
from models.tt_dit.solvers import EulerSolver, calculate_shift
from models.tt_dit.utils.mesh import reshape_for_factor
from models.tt_dit.utils.tensor import from_torch, from_torch_to_devices
from models.tt_dit.utils.tracing import Tracer

if TYPE_CHECKING:
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

_VAE_SCALE_FACTOR = 16
_DEFAULT_CHECKPOINT = "briaai/FIBO"
_DEFAULT_VLM_CHECKPOINT = "briaai/FIBO-vlm"
_VLM_PROMPT_LENGTH = 2048  # FIBO-edit-vlm takes images of up to 961 tokens
_VLM_CACHE_LENGTH = 4096  # Prompt and generated JSON together

# The default negative prompt for photographs, from Bria's ``get_default_negative_prompt``:
# https://github.com/Bria-AI/FIBO/blob/5a7269009c04173aeb570e34aa0a5d45aa1e6bc1/generate.py#L35-L40
_PHOTO_STYLE_MEDIA = ("photograph", "photography", "photo")
_PHOTO_NEGATIVE_PROMPT = "{'style_medium':'digital illustration','artistic_style':'non-realistic'}"

# Rules of thumb for the encoder parallelism below, from sweeping the text encoder over every
# mesh shape from one to eight devices on a T3K:
#
# - At equal device count, sequence parallelism beats tensor parallelism at every sequence
#   length and by a wide margin. Tensor parallelism all-reduces activations at every linear
#   layer, while sequence parallelism only gathers keys and values inside attention.
# - Splitting the devices between the two still beats pouring them all into either one. At four
#   devices, two by two won over both pure sequence parallelism and pure tensor parallelism,
#   and by the widest margin at the shortest sequence length.
# - Pure tensor parallelism scales negatively: four devices came out slower than one at the
#   longest sequence length.
# - Do not give the encoder more than four devices. Every eight-device shape lost to the best
#   four-device one.
# - Which physical chips a shape lands on is worth a substantial fraction of the runtime, so
#   timings taken on different mesh shapes are not directly comparable.
#
# And for the VAE decoder, from the same sweep:
#
# - Split the image spatially, over height or width. Tensor parallelism lost at every device
#   count, and mixing it into a spatial split cost more than it saved.
# - Height or width makes little difference. Pick whichever the mesh shape makes convenient.
# - Unlike the encoder, the decoder keeps gaining out to eight devices, where it was fastest.
#   The gains are sublinear but had not flattened out.
#
# ``sequence_lengths`` are the prompt lengths the encoder and the transformer are traced at; each
# must be divisible by sp * 128.
_PRESETS_WH: dict[tuple[int, ...], dict] = {
    (2, 4): {
        "cfg": (2, 1),
        "tp": (2, 0),
        "sp": (2, 1),
        "encoder_tp": (2, 0),
        "encoder_sp": (2, 1),
        "vae_h_axis": 0,
        "vae_w_axis": 1,
        "vlm_tp": (4, 0),
        "num_links": 1,
        "sequence_lengths": (1024, 2048),
    },
}

_PRESETS_BH: dict[tuple[int, ...], dict] = {
    (2, 2): {
        "cfg": (2, 1),
        "tp": (2, 0),
        "sp": (1, 1),
        "encoder_tp": (2, 0),
        "encoder_sp": None,
        "vae_h_axis": 0,
        "vae_w_axis": 1,
        "vlm_tp": (2, 0),
        "num_links": 2,
        "sequence_lengths": (1024, 1536, 3072),
    },
    (4, 8): {
        "cfg": (2, 1),
        "tp": (4, 0),
        "sp": (4, 1),
        "encoder_tp": (4, 0),
        "encoder_sp": (4, 1),
        "vae_h_axis": 0,
        "vae_w_axis": 1,
        "vlm_tp": (4, 0),
        "num_links": 2,
        "sequence_lengths": (1024, 1536, 3072),
    },
}


@dataclass(frozen=True, kw_only=True)
class PromptInputs:
    """The transformer inputs derived from the prompt of one CFG pass."""

    prompt: ttnn.Tensor
    text_encoder_layers: list[ttnn.Tensor]
    spatial_rope: tuple[ttnn.Tensor, ttnn.Tensor]
    prompt_rope: tuple[ttnn.Tensor, ttnn.Tensor]
    prompt_sequence_length: int


@dataclass(frozen=True, kw_only=True)
class FiboPipelineConfig:
    topology: ttnn.Topology
    num_links: int

    dit_parallel_config: DiTParallelConfig
    encoder_parallel_config: EncoderParallelConfig
    vae_parallel_config: VaeHWParallelConfig
    vlm_parallel_config: EncoderParallelConfig

    use_torch_text_encoder: bool
    use_torch_vae_decoder: bool
    use_torch_vae_encoder: bool

    height: int
    width: int
    cfg_enabled: bool
    sequence_lengths: tuple[int, ...]

    checkpoint_name: str
    vlm_checkpoint_name: str | None  # None leaves the VLM out
    edit: bool  # For a FIBO Edit checkpoint, which conditions on reference images

    @classmethod
    def default(
        cls,
        *,
        mesh_shape: ttnn.MeshShape | None = None,
        topology: ttnn.Topology = ttnn.Topology.Linear,
        num_links: int | None = None,
        dit_parallel_config: DiTParallelConfig | None = None,
        encoder_parallel_config: EncoderParallelConfig | None = None,
        vae_parallel_config: VaeHWParallelConfig | None = None,
        vlm_parallel_config: EncoderParallelConfig | None = None,
        use_torch_text_encoder: bool = False,
        use_torch_vae_decoder: bool = False,
        use_torch_vae_encoder: bool = False,
        height: int = 1024,
        width: int = 1024,
        cfg_enabled: bool = True,
        sequence_lengths: Sequence[int] | None = None,
        checkpoint_name: str = _DEFAULT_CHECKPOINT,
        vlm_checkpoint_name: str | None = _DEFAULT_VLM_CHECKPOINT,
        edit: bool,
    ) -> FiboPipelineConfig:
        """Build a fully populated config, picking parallelism defaults from ``mesh_shape``."""
        preset_dict = _PRESETS_BH if ttnn.device.is_blackhole() else _PRESETS_WH
        preset = preset_dict.get(tuple(mesh_shape), {}) if mesh_shape is not None else {}

        dit_parallel_config = dit_parallel_config or DiTParallelConfig.from_tuples(
            cfg=preset["cfg"], sp=preset["sp"], tp=preset["tp"]
        )

        return cls(
            topology=topology,
            num_links=num_links or preset["num_links"],
            dit_parallel_config=dit_parallel_config,
            encoder_parallel_config=encoder_parallel_config
            or EncoderParallelConfig.from_tuples(tp=preset["encoder_tp"], sp=preset["encoder_sp"]),
            vae_parallel_config=vae_parallel_config
            or VaeHWParallelConfig.from_axes(
                submesh_shape(dit_parallel_config),
                h_axis=preset["vae_h_axis"],
                w_axis=preset["vae_w_axis"],
            ),
            vlm_parallel_config=vlm_parallel_config or EncoderParallelConfig.from_tuple(preset["vlm_tp"]),
            use_torch_text_encoder=use_torch_text_encoder,
            use_torch_vae_decoder=use_torch_vae_decoder,
            use_torch_vae_encoder=use_torch_vae_encoder,
            height=height,
            width=width,
            cfg_enabled=cfg_enabled,
            sequence_lengths=tuple(sequence_lengths) if sequence_lengths is not None else preset["sequence_lengths"],
            checkpoint_name=checkpoint_name,
            vlm_checkpoint_name=vlm_checkpoint_name,
            edit=edit,
        )


class FiboPipeline(PipelineAPIMixin):
    @classmethod
    def get_device_params(cls, mesh_shape: tuple[int, ...], **overrides) -> dict:
        lookup_preset(mesh_shape, wh=_PRESETS_WH, bh=_PRESETS_BH, pipeline="Fibo")
        params = base_device_params()
        params.update(fabric_config=ttnn.FabricConfig.FABRIC_1D, l1_small_size=32768, trace_region_size=256_000_000)
        return finish_device_params(params, overrides)

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        width: int = 1024,
        height: int = 1024,
        cfg_enabled: bool = True,
        checkpoint_name: str = _DEFAULT_CHECKPOINT,
        vlm_checkpoint_name: str | None = _DEFAULT_VLM_CHECKPOINT,
        edit: bool = False,
    ) -> FiboPipeline:
        """``vlm_checkpoint_name=None`` leaves the VLM out, for structured prompts only."""
        config = FiboPipelineConfig.default(
            mesh_shape=mesh_device.shape,
            checkpoint_name=checkpoint_name,
            vlm_checkpoint_name=vlm_checkpoint_name,
            edit=edit,
            width=width,
            height=height,
            cfg_enabled=cfg_enabled,
        )
        return cls(device=mesh_device, config=config)

    def __init__(self, *, device: ttnn.MeshDevice, config: FiboPipelineConfig) -> None:
        self._cfg_parallel = config.dit_parallel_config.cfg_parallel.factor != 1
        self._sp_axis = config.dit_parallel_config.sequence_parallel.mesh_axis
        self._encoder_tp = config.encoder_parallel_config.tensor_parallel
        self._encoder_sp = config.encoder_parallel_config.sequence_parallel
        self._vlm_tp = config.vlm_parallel_config.tensor_parallel
        self._height = config.height
        self._width = config.width
        self._cfg_enabled = config.cfg_enabled
        self._sequence_lengths = config.sequence_lengths

        logger.info(f"Parallel config: {config.dit_parallel_config}")
        logger.info(f"Original mesh shape: {device.shape}")
        self._devices = create_submeshes(device, config.dit_parallel_config)
        logger.info(f"Created submeshes with shape {self._devices[0].shape}")

        # One tracer per submesh and prompt sequence length.
        self._tracers = {
            (idx, length): Tracer(self._traced_step, device=submesh, prep_run=False)
            for idx, submesh in enumerate(self._devices)
            for length in config.sequence_lengths
        }

        self._ccl_managers = [
            CCLManager(d, num_links=config.num_links, topology=config.topology) for d in self._devices
        ]

        self._combiner = CFGCombiner(self._devices)
        self._scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(config.checkpoint_name, subfolder="scheduler")
        self._solvers = (EulerSolver(), EulerSolver()) if self._cfg_parallel else (EulerSolver(),)
        self._image_processor = VaeImageProcessor(vae_scale_factor=_VAE_SCALE_FACTOR * 2)

        logger.info("creating transformer...")
        self._checkpoint = FiboCheckpoint(config.checkpoint_name)
        self._transformers = [
            self._checkpoint.build(parallel_config=config.dit_parallel_config, ccl_manager=m)
            for m in self._ccl_managers
        ]

        with self._reshape_encoder():
            logger.info("creating text encoder...")
            self._text_encoder = TextEncoder(
                checkpoint_name=config.checkpoint_name,
                device=self._devices[0],
                ccl_manager=self._ccl_managers[0],
                parallel_config=config.encoder_parallel_config,
                sequence_lengths=config.sequence_lengths,
                use_torch=config.use_torch_text_encoder,
            )

        logger.info("creating VAE decoder...")
        self._vae = WanVaeDecoder2DAdapter(
            checkpoint_name=config.checkpoint_name,
            parallel_config=config.vae_parallel_config,
            use_torch=config.use_torch_vae_decoder,
            ccl_manager=self._ccl_managers[0],
        )

        # FIBO Edit conditions the generation on a reference image, which the VAE encodes.
        self._vae_encoder: WanVaeEncoder2DAdapter | None = None
        if config.edit:
            logger.info("creating VAE encoder...")
            self._vae_encoder = WanVaeEncoder2DAdapter(
                checkpoint_name=config.checkpoint_name,
                parallel_config=config.vae_parallel_config,
                use_torch=config.use_torch_vae_encoder,
                ccl_manager=self._ccl_managers[0],
            )

        # On the last submesh: under CFG parallelism it holds only the transformer, and without
        # there is just the one.
        self._vlm: Vlm | None = None
        if config.vlm_checkpoint_name is not None:
            with self._reshape_vlm():
                logger.info("creating VLM...")
                self._vlm = Vlm(
                    checkpoint_name=config.vlm_checkpoint_name,
                    device=self._devices[-1],
                    ccl_manager=self._ccl_managers[-1],
                    parallel_config=config.vlm_parallel_config,
                    prompt_length=_VLM_PROMPT_LENGTH,
                    cache_length=_VLM_CACHE_LENGTH,
                    edit=config.edit,
                )

        self._synchronize_devices()

        logger.info("pipeline allocation run...")
        # compile OPs and allocate persistent buffers
        self._warm_up_vlm(traced=False)
        self._generate_each_length(traced=False)

        logger.info("pipeline capture run...")
        self._warm_up_vlm(traced=True)
        self._generate_each_length(traced=True)

    def _warm_up_vlm(self, *, traced: bool) -> None:
        if self._vlm is None:
            return
        with self._reshape_vlm():
            self._vlm.warm_up(traced=traced)

    def _generate_each_length(self, *, traced: bool) -> None:
        images = [Image.new("RGB", (self._width, self._height))] if self._vae_encoder is not None else None

        for length in sorted(self._sequence_lengths, reverse=True):
            prompt = "a " * (length - 8)  # "a " is a single token
            if self._vae_encoder is not None:
                # Edit prompts must carry an edit instruction, and the JSON around it takes a few
                # tokens.
                prompt = json.dumps({"edit_instruction": "a " * (length - 16)})
            self(
                prompts=[prompt],
                negative_prompts=[prompt],
                images=images,
                num_inference_steps=2,
                use_vlm=False,
                traced=traced,
                cfg_scale=2 if self._cfg_enabled else 1,
            )

    def _reshape_encoder(self) -> AbstractContextManager[None]:
        return reshape_for_factor(self._devices[0], self._encoder_tp)

    def _reshape_vlm(self) -> AbstractContextManager[None]:
        return reshape_for_factor(self._devices[-1], self._vlm_tp)

    def __call__(
        self,
        *,
        prompts: Sequence[str],
        images: Sequence[Image.Image | None] | None = None,
        negative_prompts: Sequence[str] | None = None,
        num_inference_steps: int,
        seed: int = 0,
        num_images_per_prompt: int = 1,
        cfg_scale: float = 5.0,
        use_vlm: bool = True,
        traced: bool = True,
        vae_traced: bool | None = None,
        encoder_traced: bool | None = None,
        vlm_traced: bool | None = None,
        on_event: PipelineEventCallback | None = None,
    ) -> list[Image.Image]:
        """Generates one image per prompt.

        ``prompts`` are natural-language prompts the VLM writes FIBO's structured JSON prompts from,
        or without ``use_vlm`` the structured prompts themselves. ``images`` are optional images the
        VLM writes the prompts from as well.

        With ``edit``, ``prompts`` are editing instructions, which the VLM turns into FIBO Edit's
        prompts, or without ``use_vlm`` FIBO Edit's prompts themselves. ``images`` are then required:
        they are the images to edit, which both the VLM and the transformer take.

        Without ``edit``, structured prompts are rated "very high" on both aesthetics scores, and
        without ``negative_prompts``, photographs are steered away from illustration, both as Bria's
        generate.py does.
        """
        prompt_count = len(prompts)
        edit = self._vae_encoder is not None
        self._check_inputs(prompt_count=prompt_count, images=images, cfg_scale=cfg_scale, use_vlm=use_vlm)

        vae_traced = vae_traced if vae_traced is not None else traced
        encoder_traced = encoder_traced if encoder_traced is not None else traced
        vlm_traced = vlm_traced if vlm_traced is not None else traced
        on_event = on_event if on_event is not None else null_callback

        assert num_images_per_prompt == 1, "generating multiple images is not supported"
        assert prompt_count == 1, "generating multiple images is not supported"

        latents_height = self._height // _VAE_SCALE_FACTOR
        latents_width = self._width // _VAE_SCALE_FACTOR
        latents_sequence_length = latents_height * latents_width

        on_event(SectionStart("total"))

        if use_vlm:
            logger.info("generating structured prompts...")
            on_event(SectionStart("vlm"))
            with self._reshape_vlm():
                prompts = [
                    self._vlm.generate(prompt, image=image, seed=seed, traced=vlm_traced)
                    for prompt, image in zip(prompts, images or [None] * prompt_count, strict=True)
                ]
            self._synchronize_devices()  # for time profiling
            on_event(SectionEnd("vlm"))

        if edit and not all(_has_edit_instruction(prompt) for prompt in prompts):
            msg = "with edit, prompts must be JSON objects with an edit_instruction"
            raise ValueError(msg)

        if not edit:
            prompts = [_with_top_scores(p) for p in prompts]

        if negative_prompts is None:
            negative_prompts = [""] * prompt_count if edit else [_default_negative_prompt(p) for p in prompts]

        logger.info("encoding prompts...")
        on_event(SectionStart("encoder"))
        with self._reshape_encoder():
            context = self._text_encoder.encode_cfg(
                prompts,
                negative_prompts,
                num_images_per_prompt=num_images_per_prompt,
                cfg_enabled=self._cfg_enabled,
                batch_passes=self._cfg_enabled and not self._cfg_parallel,
                traced=encoder_traced,
                on_event=on_event,
            )
        # The transformer takes no attention mask; padded positions are zeroed in the hidden states.
        context = [(context, layers) for context, layers, _ in context]
        self._synchronize_devices()  # for time profiling
        on_event(SectionEnd("encoder"))

        reference_image_inputs: list[ttnn.Tensor | None] = [None] * len(self._devices)
        if edit:
            logger.info("encoding reference images...")
            on_event(SectionStart("vae_encoder"))
            reference_image_inputs = self._encode_reference_images(images, traced=vae_traced, on_host=traced)
            self._synchronize_devices()  # for time profiling
            on_event(SectionEnd("vae_encoder"))

        logger.info("preparing timesteps...")
        sigmas = np.linspace(1.0, 1 / num_inference_steps, num_inference_steps)
        mu = calculate_shift(latents_sequence_length, self._scheduler)
        self._scheduler.set_timesteps(sigmas=sigmas, mu=mu)
        sigmas = self._scheduler.sigmas.tolist()
        for solver in self._solvers:
            solver.set_schedule(sigmas=sigmas)
        timesteps = self._scheduler.timesteps

        logger.info("preparing inputs...")
        latents = self._random_latents(batch_size=prompt_count * num_images_per_prompt, seed=seed)

        # The inputs of the CFG pass each submesh runs: one per submesh under cfg parallelism,
        # otherwise the single batched pass on the only submesh.
        prompt_inputs = [
            self._prepare_prompt_inputs(
                torch_context,
                torch_layers,
                latents_height=latents_height,
                latents_width=latents_width,
                with_reference=edit,
                device=device,
                on_host=traced,
            )
            for (torch_context, torch_layers), device in zip(context, self._devices, strict=True)
        ]

        tracers = [self._tracers[idx, inputs.prompt_sequence_length] for idx, inputs in enumerate(prompt_inputs)]

        logger.info("denoising...")
        on_event(SectionStart("denoising"))

        for step, t in enumerate(tqdm.tqdm(timesteps)):
            on_event(SectionStart(f"denoising_step_{step}"))

            velocity_preds = []
            for idx, tracer in enumerate(tracers):
                timestep = ttnn.full(
                    [1, 1],
                    fill_value=t,
                    layout=ttnn.TILE_LAYOUT,
                    dtype=ttnn.float32,
                    device=self._devices[idx],
                )

                velocity_preds.append(
                    tracer(
                        submesh_idx=idx,
                        latents=latents[idx],
                        prompt=prompt_inputs[idx].prompt if step == 0 else tracer.inputs["prompt"],
                        text_encoder_layers=prompt_inputs[idx].text_encoder_layers
                        if step == 0
                        else tracer.inputs["text_encoder_layers"],
                        timestep=timestep,
                        spatial_rope=prompt_inputs[idx].spatial_rope if step == 0 else tracer.inputs["spatial_rope"],
                        prompt_rope=prompt_inputs[idx].prompt_rope if step == 0 else tracer.inputs["prompt_rope"],
                        reference=reference_image_inputs[idx] if step == 0 else tracer.inputs["reference"],
                        spatial_sequence_length=latents_sequence_length,
                        prompt_sequence_length=prompt_inputs[idx].prompt_sequence_length,
                        traced=traced,
                        tracer_blocking_execution=False,
                    )
                )

                # latents can be overwritten by trace execution, use the captured input instead,
                # which is safe.
                latents[idx] = tracer.inputs["latents"]

            if self._cfg_enabled:
                velocity_preds = self._combiner.combine(velocity_preds, cfg_scale)

            latents = [
                solver.step(step=step, latent=latents[idx], velocity_pred=velocity_preds[idx])
                for idx, solver in enumerate(self._solvers)
            ]

            self._synchronize_devices()  # for time profiling
            on_event(SectionEnd(f"denoising_step_{step}"))

        on_event(SectionEnd("denoising"))

        if not traced:
            del prompt_inputs, reference_image_inputs
            for tracer in self._tracers.values():
                tracer.release_inputs()

        logger.info("decoding image...")
        on_event(SectionStart("vae"))
        images = self._decode_latents(latents[0], traced=vae_traced)
        on_event(SectionEnd("vae"))

        on_event(SectionEnd("total"))
        return images

    def _check_inputs(
        self,
        *,
        prompt_count: int,
        images: Sequence[Image.Image | None] | None,
        cfg_scale: float,
        use_vlm: bool,
    ) -> None:
        edit = self._vae_encoder is not None

        if cfg_scale > 1 and not self._cfg_enabled:
            msg = "cfg_scale > 1 requires CFG to be enabled"
            raise ValueError(msg)

        if use_vlm and self._vlm is None:
            msg = "use_vlm requires the pipeline to be created with a VLM checkpoint"
            raise ValueError(msg)

        if edit and (images is None or any(image is None for image in images)):
            msg = "edit requires an image for every prompt"
            raise ValueError(msg)

        if images is not None and not edit and not use_vlm:
            msg = "images require use_vlm"
            raise ValueError(msg)

        if images is not None and len(images) != prompt_count:
            msg = f"got {len(images)} images for {prompt_count} prompts"
            raise ValueError(msg)

    def _traced_step(
        self, *, submesh_idx: int, latents: ttnn.Tensor, reference: ttnn.Tensor | None, **kwargs: Any
    ) -> ttnn.Tensor:
        if self._cfg_enabled and not self._cfg_parallel:
            latents = ttnn.concat([latents, latents])
            if reference is not None:
                reference = ttnn.concat([reference, reference])

        return self._transformers[submesh_idx].forward(spatial=latents, reference=reference, **kwargs)

    def _encode_reference_images(
        self, images: Sequence[Image.Image], *, traced: bool, on_host: bool
    ) -> list[ttnn.Tensor | None]:
        """Encode the reference images into tokens, sequence-parallel sharded on each submesh."""
        torch_images = self._image_processor.preprocess(list(images), height=self._height, width=self._width)
        torch_latents = self._vae_encoder.encode(torch_images, traced=traced)
        torch_latents = self._transformers[0].patchify(torch_latents.to(dtype=torch.bfloat16))

        return from_torch_to_devices(
            torch_latents, devices=self._devices, mesh_axes=[None, self._sp_axis, None], on_host=on_host
        )

    def _prepare_prompt_inputs(
        self,
        torch_context: torch.Tensor,
        torch_layers: list[torch.Tensor],
        *,
        latents_height: int,
        latents_width: int,
        with_reference: bool,
        device: ttnn.MeshDevice,
        on_host: bool,
    ) -> PromptInputs:
        prompt_sequence_length = torch_context.shape[1]

        spatial_rope, prompt_rope = self._checkpoint.rope_tables(
            latents_height=latents_height,
            latents_width=latents_width,
            prompt_sequence_length=prompt_sequence_length,
            with_reference=with_reference,
            device=device,
            sp_axis=self._sp_axis,
        )

        return PromptInputs(
            prompt=from_torch(torch_context, device=device, on_host=on_host),
            text_encoder_layers=[from_torch(layer, device=device, on_host=on_host) for layer in torch_layers],
            spatial_rope=spatial_rope,
            prompt_rope=prompt_rope,
            prompt_sequence_length=prompt_sequence_length,
        )

    def _random_latents(self, batch_size: int, seed: int) -> list[ttnn.Tensor]:
        torch.manual_seed(seed)

        shape = [
            batch_size,
            self._checkpoint.latent_channels,
            self._height // _VAE_SCALE_FACTOR,
            self._width // _VAE_SCALE_FACTOR,
        ]

        # We let randn generate a permuted latent tensor in float32, so that the generated noise
        # matches the reference implementation.
        latents = torch.randn(shape, dtype=torch.float32).to(dtype=torch.bfloat16).permute(0, 2, 3, 1)
        latents = self._transformers[0].patchify(latents)

        return from_torch_to_devices(latents, devices=self._devices, mesh_axes=[None, self._sp_axis, None])

    def _decode_latents(self, tt_latents: ttnn.Tensor, *, traced: bool) -> list[Image.Image]:
        # Sync because we don't pass a persistent buffer or a barrier semaphore.
        ttnn.synchronize_device(self._devices[0])

        tt_latents = self._ccl_managers[0].all_gather_persistent_buffer(
            tt_latents, dim=1, mesh_axis=self._sp_axis, use_hyperparams=True
        )

        torch_latents = ttnn.to_torch(ttnn.get_device_tensors(tt_latents)[0])
        torch_latents = self._transformers[0].unpatchify(
            torch_latents,
            height=self._height // _VAE_SCALE_FACTOR,
            width=self._width // _VAE_SCALE_FACTOR,
        )

        decoded_output = self._vae.decode(torch_latents, traced=traced)

        image = self._image_processor.postprocess(decoded_output, output_type="pt")
        assert isinstance(image, torch.Tensor)

        return self._image_processor.numpy_to_pil(self._image_processor.pt_to_numpy(image))

    def _synchronize_devices(self) -> None:
        for d in self._devices:
            ttnn.synchronize_device(d)


def _has_edit_instruction(prompt: str) -> bool:
    try:
        record = json.loads(prompt)
    except json.JSONDecodeError:
        return False
    return isinstance(record, dict) and "edit_instruction" in record


def _with_top_scores(prompt: str) -> str:
    """Rates a structured prompt "very high" on both aesthetics scores, as Bria's generate.py does.

    Like ``clean_json`` there, it also reduces the prompt to FIBO's fields with empty values
    dropped. Text that is not a JSON object is returned as it is.
    """
    try:
        record = json.loads(prompt)
    except json.JSONDecodeError:
        return prompt
    if not isinstance(record, dict):
        return prompt

    caption = clean(json.dumps({**record, "pickascore": 1.0, "aesthetic_score": 10.0}))
    return json.dumps(caption, separators=(",", ":")) if caption is not None else prompt


def _default_negative_prompt(prompt: str) -> str:
    """Picks the negative prompt for a structured prompt as Bria's generate.py does.

    Photographs are steered away from illustration; anything else gets none.
    """
    try:
        record = json.loads(prompt)
    except json.JSONDecodeError:
        return ""
    style_medium = record.get("style_medium", "") if isinstance(record, dict) else ""
    if str(style_medium).lower() in _PHOTO_STYLE_MEDIA:
        return _PHOTO_NEGATIVE_PROMPT
    return ""
