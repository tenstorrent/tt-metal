# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design text-to-image on one Blackhole Galaxy (4x8 mesh).

    prompt -> tokenizer (host) -> MLLM prefill (BailingMoeV2, once) -> query states -> connector (once)
           -> caption features: connector output + proj_directvlm of the MLLM hidden states
           -> DiT caption prep + context refiner (once per image)
           -> num_inference_steps x [DiT forward -> FlowMatch Euler step], latents on device
              (steps with dt = 0, i.e. the last one, are skipped: they leave the latents unchanged)
           -> VAE decode (RGBA)

The sampling follows the reference pipeline (github.com/inclusionAI/Ming-Image, `diffusion/pipeline.py`): fp32 noise
from `torch.manual_seed(seed)`, the checkpoint's FlowMatchEulerDiscreteScheduler (static shift, sigma_min 0), model
timestep (1000 - t) / 1000, latents cast to bf16 for the transformer, velocity negated, Euler step in fp32. With
guidance_scale <= 1 the reference runs no classifier-free guidance (one transformer forward per step); guidance > 1 is
not implemented here.
"""

from __future__ import annotations

import gc
import json
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import Image

import ttnn

from ...encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict
from ...encoders.ming_image.mllm import MingMllm
from ...models.transformers.ming_image.transformer_ming_image import (
    MingImageTransformer,
    MingPrecision,
    load_ming_dit_state_dict,
)
from ...models.vae.vae_ming_image import MingVaeDecoderAdapter
from ...parallel.config import DiTParallelConfig, ParallelFactor, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...utils import tensor as tensor_utils
from ..events import DenoiseStep, PipelineEventCallback, event_section, null_callback
from ..pipeline_api import PipelineAPIMixin
from . import policy

HF_REPO = "inclusionAI/Ming-Image-0.2-Design"
_WEIGHTS_SUBFOLDERS = ("mllm", "mlp", "connector", "transformer", "vae", "scheduler")

# Per-mesh-shape presets (Blackhole). `sp_axis` and `tp_axis` are the DiT's sequence and tensor parallel mesh axes
# (the factors are the mesh's sizes on them). The DiT's collectives run as rings, so the mesh is opened with the 1D
# ring fabric; L1_SMALL is for the VAE's convolutions.
_PRESETS: dict[tuple[int, ...], dict] = {
    (4, 8): {
        "sp_axis": 0,
        "tp_axis": 1,
        "num_links": 2,
        "device_params": {"fabric_config": ttnn.FabricConfig.FABRIC_1D_RING, "l1_small_size": 32768},
    },
}


def _preset(mesh_shape: Sequence[int]) -> dict:
    preset = _PRESETS.get(tuple(mesh_shape))
    if preset is None:
        msg = f"no Ming-Image preset for mesh shape {tuple(mesh_shape)}; known: {list(_PRESETS)}"
        raise ValueError(msg)
    return preset


def device_params(mesh_shape: Sequence[int]) -> dict:
    """The keyword arguments to open a mesh of `mesh_shape` with (`ttnn.open_mesh_device` / pytest `device_params`)."""
    return dict(_preset(mesh_shape)["device_params"])


def resolve_weights_dir(weights_dir: str | os.PathLike | None = None) -> Path:
    """A local checkpoint directory as is; else MING_WEIGHTS; else the Hugging Face repo, downloaded (cached)."""
    weights = weights_dir if weights_dir is not None else os.environ.get("MING_WEIGHTS")
    if weights is not None and os.path.isdir(weights):
        return Path(weights)
    from huggingface_hub import snapshot_download

    repo = HF_REPO if weights is None else str(weights)
    logger.info(f"resolving Ming-Image weights from Hugging Face repo {repo}")
    patterns = ["config.json", *(f"{sub}/*" for sub in _WEIGHTS_SUBFOLDERS)]
    return Path(snapshot_download(repo_id=repo, allow_patterns=patterns))


# The reference processor's text-to-image chat text (BailingMM2Processor.apply_chat_template with one HUMAN text
# message and add_generation_prompt=True): a fixed system turn, the prompt, then the assistant role.
CHAT_TEMPLATE = (
    "<role>SYSTEM</role>你是一个友好的AI助手。\n\ndetailed thinking off<|role_end|>"
    "<role>HUMAN</role>{prompt}<|role_end|><role>ASSISTANT</role>"
)


class FlowMatchEulerSchedule:
    """The checkpoint's FlowMatchEulerDiscreteScheduler as the reference pipeline sets it up (sigma_min forced to 0),
    computed as diffusers does (float64 linspace and shift, then float32)."""

    def __init__(self, scheduler_dir: str | Path) -> None:
        config = json.loads((Path(scheduler_dir) / "scheduler_config.json").read_text())
        if config.get("use_dynamic_shifting"):
            msg = "dynamic shifting is not implemented (the Ming checkpoint uses a static shift)"
            raise NotImplementedError(msg)
        self.num_train_timesteps = int(config.get("num_train_timesteps", 1000))
        self.shift = float(config.get("shift", 1.0))

    def sigmas(self, num_inference_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(timesteps [n] float32, sigmas [n + 1] float32 ending in 0)."""
        n = self.num_train_timesteps
        t = np.linspace(1.0 * n, 0.0 * n, num_inference_steps)  # sigma_max 1, sigma_min 0 (reference override)
        s = t / n
        s = self.shift * s / (1 + (self.shift - 1) * s)
        sigmas = torch.from_numpy(s).to(dtype=torch.float32)
        timesteps = sigmas * n
        return timesteps, torch.cat([sigmas, torch.zeros(1)])


@dataclass
class MingImageTimings:
    """Wall times (s) of one image; the steps are queued back to back, so only the whole loop is timed."""

    load_s: dict[str, float] = field(default_factory=dict)
    encode_s: float = 0.0
    caption_s: float = 0.0
    forwards: int = 0
    loop_s: float = 0.0  # the sampling loop: latent upload, the forwards and Euler steps, latent download
    decode_s: float = 0.0  # VAE decode, download and conversion to PIL
    total_s: float = 0.0

    def summary(self) -> str:
        return (
            f"encode {self.encode_s:.3f}s, caption {self.caption_s:.3f}s, {self.forwards} forwards "
            f"{self.loop_s:.3f}s ({self.loop_s / max(self.forwards, 1):.3f}s/forward), decode {self.decode_s:.3f}s, "
            f"total {self.total_s:.3f}s"
        )


class MingImagePipeline(PipelineAPIMixin):
    """Text-to-image. `MingImagePipeline.create_pipeline(mesh_device=...)` (or `MingImagePipeline(mesh_device=...,
    weights_dir=...)`) loads every component on the mesh; calling it with a prompt returns the RGBA PIL image (and
    records `last_timings`, `last_latents`); with `prompts=[...]` it returns a list of images."""

    # Caption rows on device are rounded up to this, so prompts of different lengths share compiled programs.
    CAPTION_BUCKET = 128

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | os.PathLike | None = None,
        precision: str | MingPrecision = "lossless",
        num_links: int | None = None,
        resolutions: Sequence[tuple[int, int]] | None = None,
        run_warmup: bool = True,
    ) -> MingImagePipeline:
        """Build the pipeline with the preset of the mesh's shape and, by default, warm it up to serve.

        `weights_dir`: a checkpoint directory, else MING_WEIGHTS, else the Hugging Face repo (downloaded). The
        mesh must be open with `device_params(mesh_device.shape)`. `resolutions` ((width, height); default
        `policy.served_resolutions(mesh_shape)`) are warmed by `warmup`: after it, no request at those sizes with a
        prompt of at most `policy.MING_IMAGE_MAX_TEXT_TOKENS` tokens compiles a program. `run_warmup=False` skips it."""
        preset = _preset(mesh_device.shape)
        pipe = cls(
            mesh_device=mesh_device,
            weights_dir=resolve_weights_dir(weights_dir),
            sp_axis=preset["sp_axis"],
            tp_axis=preset["tp_axis"],
            num_links=num_links if num_links is not None else preset["num_links"],
            precision=precision,
        )
        if run_warmup:
            pipe.warmup(sizes=resolutions)
        return pipe

    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | Path,
        sp_axis: int = 0,
        tp_axis: int = 1,
        num_links: int = 2,
        precision: str | MingPrecision = "lossless",
    ) -> None:
        """`precision`: the DiT precision, "lossless" (default), "low" (`MingPrecision.low`) or a `MingPrecision`."""
        from tokenizers import Tokenizer

        self.mesh_device = mesh_device
        self.weights_dir = Path(weights_dir)
        self.load_timings: dict[str, float] = {}
        shape = tuple(mesh_device.shape)

        t = time.time()
        self.tokenizer = Tokenizer.from_file(str(self.weights_dir / "mllm" / "tokenizer.json"))
        self.schedule = FlowMatchEulerSchedule(self.weights_dir / "scheduler")

        # One link: the MLLM's collectives are small (one all-reduce of ~330 x 2048 per MoE layer).
        self.mllm_ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
        self.mllm = MingMllm.from_checkpoint(self.weights_dir, mesh_device=mesh_device, ccl_manager=self.mllm_ccl)
        self.load_timings["mllm"] = time.time() - t

        t = time.time()
        self.connector = MingConnector(MingConnectorConfig.from_checkpoint(self.weights_dir), mesh_device=mesh_device)
        self.connector.load_torch_state_dict(load_connector_state_dict(self.weights_dir))
        self.load_timings["connector"] = time.time() - t

        t = time.time()
        self.dit_ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=ttnn.Topology.Ring)
        self._dit_parallel = DiTParallelConfig(
            cfg_parallel=ParallelFactor(factor=1, mesh_axis=0),
            tensor_parallel=ParallelFactor(factor=shape[tp_axis], mesh_axis=tp_axis),
            sequence_parallel=ParallelFactor(factor=shape[sp_axis], mesh_axis=sp_axis),
        )
        self.dit: MingImageTransformer | None = None
        self.set_precision(precision)
        self.load_timings["dit"] = time.time() - t

        # VAE: the Qwen-Image layout on 4x8 (H over the TP axis, W over the SP axis).
        t = time.time()
        self.vae_ccl = CCLManager(mesh_device, num_links=num_links, topology=ttnn.Topology.Linear)
        self.vae = MingVaeDecoderAdapter(
            vae_dir=self.weights_dir / "vae",
            parallel_config=VaeHWParallelConfig.from_axes(mesh_device, h_axis=tp_axis, w_axis=sp_axis),
            ccl_manager=self.vae_ccl,
        )
        self.load_timings["vae"] = time.time() - t
        logger.info("loaded: " + ", ".join(f"{k} {v:.1f}s" for k, v in self.load_timings.items()))

        self.last_timings: MingImageTimings | None = None
        self.last_latents: torch.Tensor | None = None

    def set_precision(self, precision: str | MingPrecision) -> None:
        """Build the DiT at `precision` ("lossless", "low" or a `MingPrecision`), replacing the current one."""
        if not isinstance(precision, MingPrecision):
            precision = MingPrecision.from_name(precision)
        self.dit = None
        gc.collect()  # free the old DiT's device weights before the new ones load
        config, state = load_ming_dit_state_dict(self.weights_dir / "transformer")
        self.dit = MingImageTransformer.from_config(
            config,
            mesh_device=self.mesh_device,
            ccl_manager=self.dit_ccl,
            parallel_config=self._dit_parallel,
            precision=precision,
        )
        self.dit.load_torch_state_dict(state)
        self.precision = precision
        logger.info(f"DiT precision: {precision}")

    # ------------------------------------------------------------------------------------------------------------
    # host helpers
    # ------------------------------------------------------------------------------------------------------------

    def tokenize(self, prompt: str) -> torch.Tensor:
        """Chat-templated token ids [L_text] (no BOS, as the reference processor)."""
        ids = self.tokenizer.encode(CHAT_TEMPLATE.format(prompt=prompt), add_special_tokens=False).ids
        return torch.tensor(ids, dtype=torch.int64)

    def count_text_tokens(self, prompt: str) -> int:
        """Tokens of the chat-templated prompt (what `policy.validate_prompt` limits)."""
        return int(self.tokenize(prompt).numel())

    def latent_size(self, width: int, height: int) -> tuple[int, int]:
        r = self.vae.spatial_compression_ratio
        return 2 * (height // (r * 2)), 2 * (width // (r * 2))

    @staticmethod
    def initial_latents(latent_h: int, latent_w: int, channels: int, seed: int) -> torch.Tensor:
        """The reference's noise: randn_tensor(generator=torch.manual_seed(seed)) on CPU, fp32."""
        return torch.randn(1, channels, latent_h, latent_w, generator=torch.manual_seed(seed), dtype=torch.float32)

    # ------------------------------------------------------------------------------------------------------------
    # stages
    # ------------------------------------------------------------------------------------------------------------

    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Prompt -> (cap_feats [1, 256, 2560] connector output, cap_feats_2 [1, L_text, 3840] direct-VLM features).

        Every device shape depends only on the tile-padded sequence length (and L rounded up to 128 for
        proj_directvlm), so a new prompt length in the same bucket reuses the compiled programs."""
        return self._encode_ids(self.tokenize(prompt))

    def _encode_ids(self, text_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = self.mllm.encode(text_ids)
        q = out.query_states
        cond = self.connector.forward(ttnn.reshape(q, [1, q.shape[-2], q.shape[-1]]))
        cap_feats = tensor_utils.to_torch(cond).float().reshape(1, -1, cond.shape[-1])
        dv = tensor_utils.to_torch(out.directvlm_padded)
        cap_feats_2 = dv.reshape(-1, dv.shape[-1])[: out.text_len].float().reshape(1, out.text_len, -1)
        return cap_feats, cap_feats_2

    def _denoise(
        self,
        latents: torch.Tensor,
        timesteps: torch.Tensor,
        sigmas: torch.Tensor,
        caption,
        geometry: dict,
        *,
        on_event: PipelineEventCallback,
    ) -> tuple[torch.Tensor, int]:
        """The sampling loop with the latents on device: fp32 patchified latents [1, image_len, 64], replicated; per
        step the DiT forward (bf16 input as the reference) and the fp32 Euler step latents + (sigma_next - sigma) *
        -velocity, on device. Steps with sigma_next == sigma (the last one, 0 -> 0, in the reference sampler too)
        leave the latents unchanged, so their forward is skipped. Returns the final latents and the forward count."""
        dit, mesh = self.dit, self.mesh_device
        _, _, h, w = latents.shape
        x = tensor_utils.from_torch(dit.patchify(latents.float()), device=mesh, dtype=ttnn.float32)
        n, forwards = len(timesteps), 0
        for i, ts in enumerate(timesteps):
            dt = float(sigmas[i + 1] - sigmas[i])  # fp32 difference, as the reference's (sigma_next - sigma)
            if dt == 0.0:
                continue
            on_event(DenoiseStep(step=i + 1, total=n, sigma=float(sigmas[i])))
            with event_section(on_event, f"denoising_step_{i + 1}"):
                t_freq = dit.upload_timestep((1000 - ts) / 1000)
                v = dit.velocity(x, t_freq, caption, geometry)
                # latents + dt * (-v) == latents + (-dt) * v exactly (fp32, round to nearest)
                x = ttnn.add(x, ttnn.multiply(ttnn.typecast(v, ttnn.float32), -dt))
            forwards += 1
        return dit.unpatchify(tensor_utils.to_torch(x).float(), h, w), forwards

    def __call__(
        self,
        prompt: str | None = None,
        *,
        prompts: Sequence[str] | None = None,
        negative_prompts: Sequence[str] | None = None,
        width: int = 2048,
        height: int = 2048,
        num_inference_steps: int = policy.MING_IMAGE_NUM_INFERENCE_STEPS,
        guidance_scale: float = policy.MING_IMAGE_GUIDANCE_SCALE,
        seed: int = 0,
        traced: bool = False,
        on_event: PipelineEventCallback | None = None,
    ) -> Image.Image | list[Image.Image]:
        """`prompt` returns one image; `prompts` (the tt_dit pipeline API, `PipelineAPIMixin.run_single_prompt`)
        returns a list, one image per prompt, all with `seed`. `negative_prompts` must be None or empty: without
        classifier-free guidance (guidance 1.0) the reference has no negative prompt. `traced` is accepted for the
        pipeline API; the pipeline runs untraced. `on_event`: section events `total`, `encoder`, `denoising` (with
        `denoising_step_<n>` per forward, each after a `DenoiseStep`) and `vae`."""
        del traced
        if negative_prompts and any(negative_prompts):
            msg = "negative prompts need classifier-free guidance, which Ming-Image does not run at guidance 1.0"
            raise ValueError(msg)
        if (prompt is None) == (prompts is None):
            msg = "pass exactly one of prompt or prompts"
            raise ValueError(msg)
        kwargs = dict(
            width=width,
            height=height,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            seed=seed,
            on_event=on_event or null_callback,
        )
        if prompts is not None:
            return [self._generate(self.tokenize(p), **kwargs) for p in prompts]
        return self._generate(self.tokenize(prompt), **kwargs)

    def _generate(
        self,
        text_ids: torch.Tensor,
        *,
        width: int,
        height: int,
        num_inference_steps: int,
        guidance_scale: float,
        seed: int,
        on_event: PipelineEventCallback,
    ) -> Image.Image:
        if guidance_scale > 1.0:
            msg = "classifier-free guidance (guidance_scale > 1) is not implemented; the checkpoint's setting is 1.0"
            raise NotImplementedError(msg)
        timings = MingImageTimings(load_s=dict(self.load_timings))
        sync = lambda: ttnn.synchronize_device(self.mesh_device)  # noqa: E731
        t_all = time.time()

        with event_section(on_event, "total"):
            with event_section(on_event, "encoder"):
                cap_feats, cap_feats_2 = self._encode_ids(text_ids)
                timings.encode_s = time.time() - t_all

                t = time.time()
                latent_h, latent_w = self.latent_size(width, height)
                geometry = self.dit.prepare_geometry(
                    latent_h=latent_h,
                    latent_w=latent_w,
                    text_len=cap_feats_2.shape[1],
                    caption_bucket=self.CAPTION_BUCKET,
                )
                caption = self.dit.prepare_caption(cap_feats, cap_feats_2, geometry)
                sync()
                timings.caption_s = time.time() - t

            latents = self.initial_latents(latent_h, latent_w, self.dit.in_channels, seed)
            timesteps, sigmas = self.schedule.sigmas(num_inference_steps)
            t = time.time()
            with event_section(on_event, "denoising"):
                latents, timings.forwards = self._denoise(
                    latents, timesteps, sigmas, caption, geometry, on_event=on_event
                )
            timings.loop_s = time.time() - t
            self.last_latents = latents

            t = time.time()
            with event_section(on_event, "vae"):
                pil = self.vae.decode_pil(latents)[0]
            timings.decode_s = time.time() - t
        timings.total_s = time.time() - t_all
        self.last_timings = timings
        logger.info(f"generated {width}x{height}: {timings.summary()}")
        return pil

    # ------------------------------------------------------------------------------------------------------------
    # serving
    # ------------------------------------------------------------------------------------------------------------

    def warmup_text_lengths(
        self, max_text_tokens: int = policy.MING_IMAGE_MAX_TEXT_TOKENS
    ) -> tuple[list[int], list[int]]:
        """Text lengths (chat-templated tokens) covering every prompt-length shape up to `max_text_tokens`: one per
        MLLM shape (sequence of text + query tokens in 32-row tiles, and directvlm rows in `mllm.TEXT_BUCKET`s), and
        one per DiT caption bucket (`CAPTION_BUCKET`)."""
        nq = self.mllm.cfg.num_query_tokens + 2  # the query tokens and their start / end markers
        mllm: dict[tuple[int, int], int] = {}
        dit: dict[int, int] = {}
        for n in range(self.count_text_tokens(""), max_text_tokens + 1):
            padded = -(-(n + nq) // 32) * 32
            mllm.setdefault((padded, self.mllm.text_rows_padded(n, padded)), n)
            caption_len, _ = self.dit.caption_lengths(n)
            dit.setdefault(-(-caption_len // self.CAPTION_BUCKET), n)
        return sorted(mllm.values()), sorted(dit.values())

    def warmup_ids(self, text_len: int) -> torch.Tensor:
        """Chat-templated token ids of `text_len` tokens: the template with a repeated word as the prompt."""
        head, tail = CHAT_TEMPLATE.split("{prompt}")
        head_ids = self.tokenizer.encode(head, add_special_tokens=False).ids
        tail_ids = self.tokenizer.encode(tail, add_special_tokens=False).ids
        word = self.tokenizer.encode("sunrise", add_special_tokens=False).ids[0]
        n = text_len - len(head_ids) - len(tail_ids)
        assert n >= 0, (text_len, len(head_ids), len(tail_ids))
        return torch.tensor([*head_ids, *([word] * n), *tail_ids], dtype=torch.int64)

    def warmup(
        self,
        sizes: Sequence[tuple[int, int]] | None = None,
        *,
        max_text_tokens: int = policy.MING_IMAGE_MAX_TEXT_TOKENS,
        num_inference_steps: int = 2,
    ) -> float:
        """Compile every program a request at `sizes` (default the mesh's served sizes) with a prompt of at most
        `max_text_tokens` tokens runs: the prompt encode at one length per MLLM sequence bucket, then a whole image
        (`num_inference_steps` = 2: one forward and the dt = 0 step) at one length per DiT caption bucket and size.
        The images are discarded. Returns the time it took (s), also kept in `warmup_s`."""
        if sizes is None:
            sizes = policy.served_resolutions(self.mesh_device.shape)
        t = time.time()
        mllm_lengths, dit_lengths = self.warmup_text_lengths(max_text_tokens)
        for n in mllm_lengths:
            self._encode_ids(self.warmup_ids(n))
        for width, height in sizes:
            for n in dit_lengths:
                self._generate(
                    self.warmup_ids(n),
                    width=width,
                    height=height,
                    num_inference_steps=num_inference_steps,
                    guidance_scale=1.0,
                    seed=0,
                    on_event=null_callback,
                )
        ttnn.synchronize_device(self.mesh_device)
        self.warmup_s = time.time() - t
        logger.info(
            f"warmup {self.warmup_s:.1f}s: sizes {list(sizes)}, encode at text lengths {mllm_lengths}, "
            f"images at text lengths {dit_lengths}"
        )
        return self.warmup_s
