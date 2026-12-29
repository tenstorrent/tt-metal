# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image-0.2-Design text-to-image on one Blackhole Galaxy (4x8 mesh).

    prompt -> MLLM (BailingMoeV2) -> query states -> connector, plus proj_directvlm of the MLLM hidden states
           -> DiT caption prep (once per image) -> num_inference_steps x [DiT forward -> Euler step] -> VAE (RGBA)

The sampling follows the reference pipeline (github.com/inclusionAI/Ming-Image, `diffusion/pipeline.py`): fp32 noise
from `torch.manual_seed(seed)`, the checkpoint's FlowMatchEulerDiscreteScheduler (static shift, sigma_min 0), model
timestep (1000 - t) / 1000, latents cast to bf16 for the transformer, velocity negated, Euler step in fp32. With
guidance_scale <= 1 the reference runs no classifier-free guidance; guidance > 1 is not implemented here.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

import torch
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from loguru import logger
from PIL import Image

import ttnn

from ...encoders.ming_image.connector import MingConnector, MingConnectorConfig, load_connector_state_dict
from ...encoders.ming_image.mllm import MingMllm
from ...models.transformers.ming_image.transformer_ming_image import MingImageTransformer, load_ming_dit_state_dict
from ...models.vae.vae_ming_image import MingVaeDecoderAdapter
from ...parallel.config import DiTParallelConfig, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...solvers import EulerSolver
from ...utils import tensor as tensor_utils
from ..events import DenoiseStep, PipelineEvent, PipelineEventCallback, SectionTimer, event_section, null_callback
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


def _section_times(timer: SectionTimer) -> str:
    return ", ".join(f"{k} {v:.3f}s" for k, v in timer.durations.items() if not k.startswith("denoising_step_"))


class MingImagePipeline(PipelineAPIMixin):
    """Text-to-image. `MingImagePipeline.create_pipeline(mesh_device=...)` loads every component on the mesh; calling it
    with a prompt returns the RGBA PIL image (and records `last_latents`), with `prompts=[...]` a list of images."""

    # Caption rows on device are rounded up to this, so prompts of different lengths share compiled programs.
    CAPTION_BUCKET = 128

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        weights_dir: str | os.PathLike | None = None,
        num_links: int | None = None,
        resolutions: Sequence[tuple[int, int]] | None = None,
        run_warmup: bool = True,
    ) -> MingImagePipeline:
        """Build the pipeline with the preset of the mesh's shape and, by default, warm it up to serve.

        `weights_dir`: a checkpoint directory, else MING_WEIGHTS, else the Hugging Face repo (downloaded). The
        mesh must be open with `device_params(mesh_device.shape)`. `resolutions` ((width, height); default
        `policy.served_resolutions(mesh_shape)`) are warmed by `warmup`: after it, no request at those sizes with a
        prompt of at most `policy.MING_IMAGE_MAX_TEXT_TOKENS` tokens compiles a program. `run_warmup=False` skips it."""
        pipe = cls(mesh_device=mesh_device, weights_dir=resolve_weights_dir(weights_dir), num_links=num_links)
        if run_warmup:
            pipe.warmup(sizes=resolutions)
        return pipe

    def __init__(self, *, mesh_device: ttnn.MeshDevice, weights_dir: str | Path, num_links: int | None = None) -> None:
        from tokenizers import Tokenizer

        preset = _preset(mesh_device.shape)
        sp_axis, tp_axis = preset["sp_axis"], preset["tp_axis"]
        num_links = num_links if num_links is not None else preset["num_links"]
        weights_dir = Path(weights_dir)
        self.mesh_device = mesh_device
        self.last_latents: torch.Tensor | None = None

        self.tokenizer = Tokenizer.from_file(str(weights_dir / "mllm" / "tokenizer.json"))
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(weights_dir / "scheduler")
        scheduler.sigma_min = 0.0  # as the reference pipeline sets it: the sigmas are evenly spaced from 1 to 0
        self.solver = EulerSolver(scheduler=scheduler)

        timer = SectionTimer(mesh_device)
        with event_section(timer, "mllm"):
            # One link: the MLLM's collectives are small (one all-reduce of ~330 x 2048 per MoE layer).
            mllm_ccl = CCLManager(mesh_device=mesh_device, num_links=1, topology=ttnn.Topology.Linear)
            self.mllm = MingMllm.from_checkpoint(weights_dir, mesh_device=mesh_device, ccl_manager=mllm_ccl)

        with event_section(timer, "connector"):
            self.connector = MingConnector(MingConnectorConfig.from_checkpoint(weights_dir), mesh_device=mesh_device)
            self.connector.load_torch_state_dict(load_connector_state_dict(weights_dir))

        with event_section(timer, "dit"):
            config, state = load_ming_dit_state_dict(weights_dir / "transformer")
            self.dit = MingImageTransformer.from_config(
                config,
                mesh_device=mesh_device,
                ccl_manager=CCLManager(mesh_device=mesh_device, num_links=num_links, topology=ttnn.Topology.Ring),
                parallel_config=DiTParallelConfig.from_tuples(
                    cfg=(1, 0), tp=(mesh_device.shape[tp_axis], tp_axis), sp=(mesh_device.shape[sp_axis], sp_axis)
                ),
            )
            self.dit.load_torch_state_dict(state)
            del state

        with event_section(timer, "vae"):
            # The Qwen-Image layout on 4x8: H over the TP axis, W over the SP axis.
            self.vae = MingVaeDecoderAdapter(
                vae_dir=weights_dir / "vae",
                parallel_config=VaeHWParallelConfig.from_axes(mesh_device, h_axis=tp_axis, w_axis=sp_axis),
                ccl_manager=CCLManager(mesh_device, num_links=num_links, topology=ttnn.Topology.Linear),
            )
        logger.info(f"loaded: {_section_times(timer)}")

    def tokenize(self, prompt: str) -> torch.Tensor:
        """Chat-templated token ids [L_text] (no BOS, as the reference processor)."""
        ids = self.tokenizer.encode(CHAT_TEMPLATE.format(prompt=prompt), add_special_tokens=False).ids
        return torch.tensor(ids, dtype=torch.int64)

    def count_text_tokens(self, prompt: str) -> int:
        """Tokens of the chat-templated prompt (what `policy.validate_prompt` limits)."""
        return int(self.tokenize(prompt).numel())

    def encode_prompt(self, text_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Token ids -> (cap_feats [1, 256, 2560] connector output, cap_feats_2 [1, L_text, 3840] direct-VLM features).

        Every device shape depends only on the tile-padded sequence length (and L rounded up to 128 for
        proj_directvlm), so a new prompt length in the same bucket reuses the compiled programs."""
        out = self.mllm.encode(text_ids)
        q = out.query_states
        cond = self.connector.forward(ttnn.reshape(q, [1, q.shape[-2], q.shape[-1]]))
        cap_feats = tensor_utils.to_torch(cond).float().reshape(1, -1, cond.shape[-1])
        dv = tensor_utils.to_torch(out.directvlm_padded)
        cap_feats_2 = dv.reshape(-1, dv.shape[-1])[: out.text_len].float().reshape(1, out.text_len, -1)
        return cap_feats, cap_feats_2

    def _denoise(
        self, latents: torch.Tensor, caption, geometry: dict, *, on_event: PipelineEventCallback
    ) -> torch.Tensor:
        """The sampling loop, with fp32 patchified latents [1, image_len, 64] replicated on device. Steps with
        sigma_next == sigma (the last one, 0 -> 0, in the reference sampler too) leave the latents unchanged, so their
        forward is skipped."""
        dit, solver = self.dit, self.solver
        _, _, h, w = latents.shape
        x = tensor_utils.from_torch(dit.patchify(latents), device=self.mesh_device, dtype=ttnn.float32)
        for i, t in enumerate(solver.timesteps):
            if solver.sigmas[i + 1] == solver.sigmas[i]:
                continue
            on_event(DenoiseStep(step=i + 1, total=len(solver.timesteps), sigma=solver.sigmas[i]))
            with event_section(on_event, f"denoising_step_{i + 1}"):
                t_freq = dit.upload_timestep((1000 - torch.tensor(t)) / 1000)
                v = ttnn.neg(dit.velocity(x, t_freq, caption, geometry))
                x = solver.step(step=i, latent=x, velocity_pred=ttnn.typecast(v, ttnn.float32))
        return dit.unpatchify(tensor_utils.to_torch(x).float(), h, w)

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
        if guidance_scale > 1.0:
            msg = "classifier-free guidance (guidance_scale > 1) is not implemented; the checkpoint's setting is 1.0"
            raise NotImplementedError(msg)
        images = [
            self._generate(
                self.tokenize(p),
                width=width,
                height=height,
                num_inference_steps=num_inference_steps,
                seed=seed,
                on_event=on_event or null_callback,
            )
            for p in ([prompt] if prompts is None else prompts)
        ]
        return images[0] if prompts is None else images

    def _generate(
        self,
        text_ids: torch.Tensor,
        *,
        width: int,
        height: int,
        num_inference_steps: int,
        seed: int,
        on_event: PipelineEventCallback,
    ) -> Image.Image:
        timer = SectionTimer(self.mesh_device)

        def notify(event: PipelineEvent) -> None:
            timer(event)
            on_event(event)

        with event_section(notify, "total"):
            r = self.vae.spatial_compression_ratio
            latent_h, latent_w = 2 * (height // (r * 2)), 2 * (width // (r * 2))
            with event_section(notify, "encoder"):
                cap_feats, cap_feats_2 = self.encode_prompt(text_ids)
                geometry = self.dit.prepare_geometry(
                    latent_h=latent_h,
                    latent_w=latent_w,
                    text_len=cap_feats_2.shape[1],
                    caption_bucket=self.CAPTION_BUCKET,
                )
                caption = self.dit.prepare_caption(cap_feats, cap_feats_2, geometry)
                ttnn.synchronize_device(self.mesh_device)

            # The reference's noise: fp32 on the CPU from this generator.
            latents = torch.randn(1, self.dit.in_channels, latent_h, latent_w, generator=torch.manual_seed(seed))
            self.solver.set_schedule(num_inference_steps)
            with event_section(notify, "denoising"):
                latents = self._denoise(latents, caption, geometry, on_event=notify)
            self.last_latents = latents

            with event_section(notify, "vae"):
                image = self.vae.decode_pil(latents)[0]
        logger.info(f"generated {width}x{height}, {len(timer.step_ms())} forwards: {_section_times(timer)}")
        return image

    def warmup(self, sizes: Sequence[tuple[int, int]] | None = None) -> None:
        """Compile every program a request at `sizes` (default the mesh's served sizes) with a prompt of at most
        `policy.MING_IMAGE_MAX_TEXT_TOKENS` tokens runs: one image, discarded, per size and prompt-length shape."""
        if sizes is None:
            sizes = policy.served_resolutions(self.mesh_device.shape)
        template = self.tokenize("")

        # One text length per combination of the MLLM's shapes (text + query tokens in 32-row tiles, and directvlm
        # rows) and the DiT's caption bucket.
        lengths: dict[tuple[int, int, int], int] = {}
        for n in range(len(template), policy.MING_IMAGE_MAX_TEXT_TOKENS + 1):
            mllm_len = n + self.mllm.cfg.num_query_tokens + 2  # the query tokens and their start / end markers
            padded = -(-mllm_len // 32) * 32
            caption_len, _ = self.dit.caption_lengths(n)
            key = (padded, self.mllm.text_rows_padded(n, padded), -(-caption_len // self.CAPTION_BUCKET))
            lengths.setdefault(key, n)

        timer = SectionTimer(self.mesh_device)
        with event_section(timer, "warmup"):
            for width, height in sizes:
                for n in lengths.values():
                    # The programs depend on the number of tokens only, so the template is padded with its last token.
                    ids = torch.nn.functional.pad(template, (0, n - len(template)), value=int(template[-1]))
                    # Two steps: one forward and the skipped 0 -> 0 step.
                    self._generate(
                        ids, width=width, height=height, num_inference_steps=2, seed=0, on_event=null_callback
                    )
            ttnn.synchronize_device(self.mesh_device)
        logger.info(f"{_section_times(timer)}: sizes {list(sizes)}, text lengths {list(lengths.values())}")
