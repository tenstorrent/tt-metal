# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""LongCat-Video-Avatar 1.6 audio-driven video generation (8-step distilled sampling).

The DiT runs on device as two resident copies, one per distillation LoRA phase (``ref.distill_loras``). The Whisper
encoder, umT5 and the Wan VAE run on device.
"""

from __future__ import annotations

import functools
import os
import re
import time

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from diffusers.video_processor import VideoProcessor
from loguru import logger
from transformers import AutoFeatureExtractor, AutoTokenizer, WhisperModel

import ttnn

from ...models.transformers.longcat_avatar.transformer_longcat_avatar import LongCatAvatarTransformer
from ...models.vae.vae_wan2_1 import WanEncoder, WanVAEDecoderAdapter
from ...parallel.config import DiTParallelConfig, EncoderParallelConfig, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...reference.longcat_avatar import modeling_longcat_avatar as ref
from ...utils.conv3d import aligned_channels, conv_pad_height, conv_pad_width
from ...utils.tensor import bf16_tensor_2dshard, fast_device_to_host
from ...utils.tracing import StateTensor, Tracer
from ..wan.text_encoder import TextEncoder
from .whisper_encoder import WhisperGroupedEncoder

NUM_TRAIN_TIMESTEPS = 1000
NUM_DISTILL_STEPS = 8
AUDIO_WINDOW_RADIUS = 2
WHISPER_FPS = 50
WHISPER_MEL_CHUNK = 750 * 640
WHISPER_ENC_CHUNK = 3000


def _prompt_clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# upstream ASPECT_RATIO_627 (480p buckets, longcat_video/utils/bukcet_config.py): h / w -> (h, w)
BUCKETS_480P = {
    0.26: (320, 1216), 0.31: (352, 1120), 0.38: (384, 1024), 0.43: (416, 960), 0.52: (448, 864),
    0.58: (480, 832), 0.67: (512, 768), 0.74: (544, 736), 0.86: (576, 672), 0.95: (608, 640),
    1.05: (640, 608), 1.17: (672, 576), 1.29: (704, 544), 1.35: (736, 544), 1.50: (768, 512),
    1.67: (800, 480), 1.73: (832, 480), 2.00: (896, 448), 2.31: (960, 416), 2.58: (992, 384),
    2.75: (1056, 384), 3.09: (1088, 352), 3.70: (1184, 320), 3.80: (1216, 320), 3.90: (1248, 320),
    4.00: (1280, 320),
}  # fmt: skip


def condition_shape(image: PIL.Image.Image) -> tuple[int, int]:
    """(height, width) of the 480p bucket closest to the image's aspect ratio (upstream ``get_condition_shape``)."""
    ratio = image.height / image.width
    return BUCKETS_480P[min(BUCKETS_480P, key=lambda r: abs(r - ratio))]


def distill_sigmas(num_steps: int = NUM_DISTILL_STEPS) -> torch.Tensor:
    """Upstream ``get_timesteps_sigmas(use_distill=True)`` for avatar-v1.5 / v1.6: 1.0, 0.875, ..., 0.125."""
    indices = (torch.arange(1, NUM_DISTILL_STEPS + 1) * (NUM_TRAIN_TIMESTEPS // NUM_DISTILL_STEPS)).long()
    inference = np.floor(np.linspace(0, NUM_DISTILL_STEPS, num=num_steps, endpoint=False)).astype(np.int64)
    return (torch.flip(indices, [0])[inference].float() / NUM_TRAIN_TIMESTEPS).to(torch.float32)


def _clone_tensors(tree):
    if isinstance(tree, ttnn.Tensor):
        return ttnn.clone(tree)
    if isinstance(tree, dict):
        return {k: _clone_tensors(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_clone_tensors(v) for v in tree)
    return tree


def _forward_conditioned(model, ctx, prompt: StateTensor, audio: StateTensor, x, mods, final):
    return model.forward_device(x, prompt.data, audio.data, mods, final, ctx)


class LongCatAvatarPipeline:
    def __init__(
        self,
        *,
        mesh_device: ttnn.MeshDevice,
        parallel_config: DiTParallelConfig,
        num_links: int,
        topology: ttnn.Topology,
        checkpoint_dir: str,
        base_checkpoint_dir: str,
        num_layers: int | None = None,
        height: int = 480,
        width: int = 832,
        num_frames: int = 93,
    ) -> None:
        """``checkpoint_dir``: LongCat-Video-Avatar-1.6 (DiT, LoRAs, scheduler, whisper-large-v3).
        ``base_checkpoint_dir``: LongCat-Video (umT5 text encoder, tokenizer, Wan VAE).
        The device VAE decoder is built for one ``height`` x ``width`` x ``num_frames`` video size."""
        self.mesh_device = mesh_device
        self.config = ref.load_config(checkpoint_dir)
        self.ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=topology)

        self.transformers = {}
        for phase, loras in ref.distill_loras(checkpoint_dir).items():
            t0 = time.time()
            model = LongCatAvatarTransformer(
                self.config,
                mesh_device=mesh_device,
                ccl_manager=self.ccl_manager,
                parallel_config=parallel_config,
                num_layers=num_layers,
            )
            model.load_torch_state_dict(ref.load_state_dict(checkpoint_dir, num_blocks=num_layers, loras=loras))
            self.transformers[phase] = model
            logger.info(f"DiT ({phase}) loaded in {time.time() - t0:.1f} s")

        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(base_checkpoint_dir, "tokenizer"))
        whisper_dir = os.path.join(checkpoint_dir, "whisper-large-v3")
        self.audio_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_dir)
        self.audio_encoder = WhisperModel.from_pretrained(whisper_dir).eval()
        t0 = time.time()
        self.tt_audio_encoder = WhisperGroupedEncoder(self.audio_encoder.encoder, mesh_device)
        logger.info(f"Whisper encoder loaded in {time.time() - t0:.1f} s")
        self.vae = AutoencoderKLWan.from_pretrained(
            os.path.join(base_checkpoint_dir, "vae"), torch_dtype=torch.float32
        ).eval()
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(checkpoint_dir, subfolder="scheduler")
        self.vae_scale_temporal = 2 ** sum(self.vae.config.temperal_downsample)
        self.vae_scale_spatial = 2 ** len(self.vae.config.temperal_downsample)
        self.video_processor = VideoProcessor(vae_scale_factor=self.vae_scale_spatial)

        t0 = time.time()
        tp, sp = parallel_config.tensor_parallel, parallel_config.sequence_parallel
        self.vae_ccl_manager = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=ttnn.Topology.Linear)
        self.vae_parallel_config = VaeHWParallelConfig.from_tuples(
            height=(tp.factor, tp.mesh_axis), width=(sp.factor, sp.mesh_axis)
        )
        self.tt_vae = WanVAEDecoderAdapter(
            checkpoint_name=base_checkpoint_dir,
            parallel_config=self.vae_parallel_config,
            ccl_manager=self.vae_ccl_manager,
            height=height,
            width=width,
            num_frames=num_frames,
            vae_t_chunk_size=None,
        )
        self.tt_vae.reload_weights()
        # a single reference frame is encoded in one unchunked pass, with the fallback conv3d blockings
        vae_config = self.vae.config
        self.tt_vae_encoder = WanEncoder(
            base_dim=vae_config.base_dim,
            in_channels=vae_config.in_channels,
            z_dim=vae_config.z_dim,
            dim_mult=vae_config.dim_mult,
            num_res_blocks=vae_config.num_res_blocks,
            attn_scales=vae_config.attn_scales,
            temperal_downsample=vae_config.temperal_downsample,
            is_residual=vae_config.is_residual,
            mesh_device=mesh_device,
            ccl_manager=self.vae_ccl_manager,
            parallel_config=self.vae_parallel_config,
            latents_mean=vae_config.latents_mean,
            latents_std=vae_config.latents_std,
        )
        self.tt_vae_encoder.load_torch_state_dict(self.vae.state_dict())
        self.text_encoder = TextEncoder(
            checkpoint_name=base_checkpoint_dir,
            device=mesh_device,
            ccl_manager=self.vae_ccl_manager,
            encoder_parallel_config=EncoderParallelConfig.from_tuple((tp.factor, tp.mesh_axis)),
            dit_parallel_config=parallel_config,
            max_sequence_length=self.config["model_max_length"],
        )
        self.text_encoder.prepare()
        self.video_size = (height, width, num_frames)
        self._modulation: dict[tuple[str, float], tuple[list[dict], dict]] = {}
        self._tracers: dict[tuple, Tracer] = {}
        self._conditioning: dict[tuple, tuple[StateTensor, StateTensor]] = {}
        logger.info(f"VAE decoder loaded in {time.time() - t0:.1f} s")

    # -----------------------------------------------------------------------------------------------------------------
    # encoders
    # -----------------------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def encode_prompt(self, prompt: str, on_device: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """-> umT5 embeddings [1, 1, L, 4096] and attention mask [1, L]."""
        inputs = self.tokenizer(
            [_prompt_clean(prompt)],
            padding="max_length",
            max_length=self.config["model_max_length"],
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        if on_device:
            embeds, _ = self.text_encoder.encode_cfg([prompt], [], cfg_enabled=False)
            embeds = ttnn.to_torch(ttnn.get_device_tensors(embeds)[0])[:, :1]
        else:
            host_encoder = self.text_encoder._torch_text_encoder
            embeds = host_encoder(inputs.input_ids, inputs.attention_mask).last_hidden_state[:, None]
        return embeds.to(torch.bfloat16), inputs.attention_mask

    @torch.no_grad()
    def encode_audio(
        self, speech: np.ndarray, fps: float, sample_rate: int = 16000, on_device: bool = True
    ) -> torch.Tensor:
        """Upstream ``get_audio_embedding_whisper`` (v1.6: no loudness normalization) -> [T_video, 5, 1280]."""
        video_length = int(len(speech) / sample_rate * fps)
        mels = [
            self.audio_feature_extractor(
                speech[i : i + WHISPER_MEL_CHUNK], sampling_rate=sample_rate, return_tensors="pt"
            ).input_features
            for i in range(0, len(speech), WHISPER_MEL_CHUNK)
        ]
        mel = torch.cat(mels, dim=-1).to(self.audio_encoder.dtype)
        groups = []
        for i in range(0, mel.shape[-1], WHISPER_ENC_CHUNK):
            chunk = mel[:, :, i : i + WHISPER_ENC_CHUNK]
            if on_device:
                groups.append(self.tt_audio_encoder(chunk))
            else:
                hidden = torch.stack(self.audio_encoder.encoder(chunk, output_hidden_states=True).hidden_states, dim=2)
                means = [hidden[:, :, j : j + 8].mean(dim=2) for j in (0, 8, 16, 24)]
                groups.append(torch.stack([*means, hidden[:, :, 32]], dim=2))
        groups = torch.cat(groups, dim=1)[:, : video_length * 2]  # [1, T_enc, 5, 1280]

        # linear resampling commutes with the group means, so it is applied after grouping
        groups = F.interpolate(groups.flatten(2).transpose(1, 2), size=video_length, align_corners=True, mode="linear")
        return groups.transpose(1, 2).unflatten(2, (5, -1))[0]

    @staticmethod
    def audio_windows(audio_emb: torch.Tensor, num_frames: int, start: int = 0, stride: int = 1) -> torch.Tensor:
        """[T_audio, 5, C] -> per-frame windows [1, num_frames, 2r+1, 5, C] centred on each video frame."""
        offsets = torch.arange(2 * AUDIO_WINDOW_RADIUS + 1) - AUDIO_WINDOW_RADIUS
        centers = torch.arange(start, start + stride * num_frames, stride)
        indices = (centers[:, None] + offsets[None]).clamp(0, audio_emb.shape[0] - 1)
        return audio_emb[indices][None]

    # -----------------------------------------------------------------------------------------------------------------
    # latents
    # -----------------------------------------------------------------------------------------------------------------

    def _latent_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = torch.tensor(self.vae.config.latents_mean).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std).view(1, -1, 1, 1, 1)
        return mean, std

    @torch.no_grad()
    def encode_image(self, image: PIL.Image.Image, on_device: bool = True) -> torch.Tensor:
        """Reference image -> normalized first-frame latent [1, 16, 1, H, W] (VAE encoder, distribution mode)."""
        height, width, _ = self.video_size
        pixels = self.video_processor.preprocess(image, height=height, width=width, resize_mode="crop").float()
        if not on_device:
            latent = self.vae.encode(pixels[:, :, None]).latent_dist.mode()
            mean, std = self._latent_stats()
            return (latent - mean) / std

        hp, wp = self.vae_parallel_config.height_parallel, self.vae_parallel_config.width_parallel
        frame = pixels[:, None].permute(0, 1, 3, 4, 2)  # B, T, H, W, C
        frame, logical_h = conv_pad_height(frame, hp.factor * self.vae_scale_spatial)
        frame, logical_w = conv_pad_width(frame, wp.factor * self.vae_scale_spatial)
        channels = frame.shape[-1]
        frame = F.pad(frame, (0, aligned_channels(channels) - channels))
        tt_frame = bf16_tensor_2dshard(
            frame, self.mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, shard_mapping={hp.mesh_axis: 2, wp.mesh_axis: 3}
        )
        with self.vae_ccl_manager.transient_ping_pong_buffers():
            latent, latent_h, latent_w = self.tt_vae_encoder(
                tt_frame, logical_h, logical_w=logical_w, encoder_t_chunk_size=None
            )
            concat_dims = [None, None]
            concat_dims[hp.mesh_axis], concat_dims[wp.mesh_axis] = 3, 4
            latent = fast_device_to_host(latent, self.mesh_device, concat_dims, ccl_manager=self.vae_ccl_manager)
        return latent[:, :, :, :latent_h, :latent_w].float()

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> np.ndarray:
        """Normalized latents [1, 16, T, H, W] -> uint8 frames [F, H, W, 3], on device."""
        with self.vae_ccl_manager.transient_ping_pong_buffers():
            return self.tt_vae.decode(latents, output_type="uint8")[0].numpy()

    @torch.no_grad()
    def decode_host(self, latents: torch.Tensor) -> np.ndarray:
        """Host reference for ``decode``."""
        mean, std = self._latent_stats()
        video = self.vae.decode(latents.float() * std + mean, return_dict=False)[0]
        frames = self.video_processor.postprocess_video(video, output_type="np")[0]
        return (frames * 255).round().clip(0, 255).astype(np.uint8)

    # -----------------------------------------------------------------------------------------------------------------
    # sampling
    # -----------------------------------------------------------------------------------------------------------------

    def _noise(self, seed: int) -> torch.Tensor:
        height, width, num_frames = self.video_size
        assert (num_frames - 1) % self.vae_scale_temporal == 0, "num_frames - 1 must be divisible by 4"
        T = (num_frames - 1) // self.vae_scale_temporal + 1
        H, W = height // self.vae_scale_spatial, width // self.vae_scale_spatial
        generator = torch.Generator().manual_seed(seed)
        return torch.randn((1, self.config["in_channels"], T, H, W), generator=generator, dtype=torch.float32)

    def _denoise(
        self,
        prompt: str,
        audio_emb: torch.Tensor,
        latents: torch.Tensor,
        num_cond_latents: int,
        num_inference_steps: int,
        output_type: str,
        traced: bool,
    ) -> np.ndarray | torch.Tensor:
        """Distilled sampling of ``latents``; the first ``num_cond_latents`` latent frames stay fixed (timestep 0)."""
        t0 = time.time()
        prompt_embeds, prompt_mask = self.encode_prompt(prompt)
        logger.info(f"umT5 {time.time() - t0:.1f} s")

        self.scheduler.set_timesteps(num_inference_steps, sigmas=distill_sigmas(num_inference_steps))
        phases = ["mix" if i < ref.DISTILL_MIX_STEPS else "opsd" for i in range(len(self.scheduler.timesteps))]
        latent_shape = tuple(latents.shape[2:])
        # prompt and audio live in persistent buffers allocated before any trace capture, since they are read by
        # every step and later device allocations may be overwritten by trace execution
        inputs = {}
        for phase, model in self.transformers.items():
            ctx = model.get_context(latent_shape, num_cond_latents)
            key = (phase, latent_shape, num_cond_latents)
            prompt_state, audio_state = self._conditioning.setdefault(key, (StateTensor(), StateTensor()))
            prompt_state.update(model.prepare_text(prompt_embeds, prompt_mask), traced=traced)
            audio_state.update(model.prepare_audio(audio_emb, ctx.latent_shape[0]), traced=traced)
            inputs[phase] = (key, ctx, prompt_state, audio_state)

        # all modulation is uploaded before the first trace capture, since later device allocations may be
        # overwritten by trace execution
        t0 = time.time()
        for phase, t in zip(phases, self.scheduler.timesteps):
            if (phase, float(t)) not in self._modulation:
                self._modulation[phase, float(t)] = self.transformers[phase].prepare_modulation(float(t))
        logger.info(f"modulation {time.time() - t0:.1f} s")

        t0 = time.time()
        n = num_cond_latents
        for i, (phase, t) in enumerate(zip(phases, self.scheduler.timesteps)):
            model = self.transformers[phase]
            key, ctx, prompt_state, audio_state = inputs[phase]
            mods, final = self._modulation[phase, float(t)]
            ts = time.time()
            x = model._sp_tensor(model.patchify(latents.to(torch.bfloat16)))
            if traced:
                if key not in self._tracers:
                    self._tracers[key] = Tracer(
                        functools.partial(_forward_conditioned, model, ctx, prompt_state, audio_state),
                        device=self.mesh_device,
                    )
                    # the tracer keeps its first inputs as the slots it copies later inputs into, so the cached
                    # modulation must not be one of them
                    mods, final = _clone_tensors((mods, final))
                out = self._tracers[key](x, mods, final)
            else:
                out = model.forward_device(x, prompt_state.data, audio_state.data, mods, final, ctx)
            noise_pred = model.unpatchify(ttnn.to_torch(ttnn.get_device_tensors(out)[0]), ctx).float()
            latents[:, :, n:] = self.scheduler.step(-noise_pred[:, :, n:], t, latents[:, :, n:], return_dict=False)[0]
            logger.info(f"step {i} ({phase}, t={float(t):.1f}) {time.time() - ts:.2f} s")
        logger.info(f"denoising {time.time() - t0:.1f} s ({'traced' if traced else 'untraced'})")

        if output_type == "latent":
            return latents
        t0 = time.time()
        frames = self.decode(latents)
        logger.info(f"VAE decode {time.time() - t0:.1f} s")
        return frames

    @torch.no_grad()
    def generate_at2v(
        self,
        prompt: str,
        audio_emb: torch.Tensor,
        *,
        num_inference_steps: int = NUM_DISTILL_STEPS,
        seed: int = 42,
        output_type: str = "np",
        traced: bool = True,
    ) -> np.ndarray | torch.Tensor:
        """Text + audio to video. ``audio_emb``: per-frame windows [1, num_frames, 5, 5, 1280]."""
        return self._denoise(prompt, audio_emb, self._noise(seed), 0, num_inference_steps, output_type, traced)

    @torch.no_grad()
    def generate_ai2v(
        self,
        prompt: str,
        image: PIL.Image.Image,
        audio_emb: torch.Tensor,
        *,
        num_inference_steps: int = NUM_DISTILL_STEPS,
        seed: int = 42,
        output_type: str = "np",
        traced: bool = True,
    ) -> np.ndarray | torch.Tensor:
        """Text + audio + reference image (the first frame) to video. The pipeline must be built for
        ``condition_shape(image)``."""
        height, width, _ = self.video_size
        assert condition_shape(image) == (height, width), f"build the pipeline for {condition_shape(image)}"
        latents = self._noise(seed)
        latents[:, :, :1] = self.encode_image(image)
        return self._denoise(prompt, audio_emb, latents, 1, num_inference_steps, output_type, traced)

    def release_traces(self) -> None:
        for tracer in self._tracers.values():
            tracer.release_trace()
        self._tracers.clear()
        self._conditioning.clear()
