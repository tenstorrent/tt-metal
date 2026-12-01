# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""LongCat-Video-Avatar 1.6 audio-driven video generation (8-step distilled sampling).

The DiT runs on device as two resident copies, one per distillation LoRA phase (``ref.distill_loras``). umT5,
Whisper and the Wan VAE run on host.
"""

from __future__ import annotations

import os
import re
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderKLWan, FlowMatchEulerDiscreteScheduler
from diffusers.video_processor import VideoProcessor
from loguru import logger
from transformers import AutoFeatureExtractor, AutoTokenizer, UMT5EncoderModel, WhisperModel

import ttnn

from ...models.transformers.longcat_avatar.transformer_longcat_avatar import LongCatAvatarTransformer
from ...models.vae.vae_wan2_1 import WanVAEDecoderAdapter
from ...parallel.config import DiTParallelConfig, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...reference.longcat_avatar import modeling_longcat_avatar as ref

NUM_TRAIN_TIMESTEPS = 1000
NUM_DISTILL_STEPS = 8
AUDIO_WINDOW_RADIUS = 2
WHISPER_FPS = 50
WHISPER_MEL_CHUNK = 750 * 640
WHISPER_ENC_CHUNK = 3000


def _prompt_clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def distill_sigmas(num_steps: int = NUM_DISTILL_STEPS) -> torch.Tensor:
    """Upstream ``get_timesteps_sigmas(use_distill=True)`` for avatar-v1.5 / v1.6: 1.0, 0.875, ..., 0.125."""
    indices = (torch.arange(1, NUM_DISTILL_STEPS + 1) * (NUM_TRAIN_TIMESTEPS // NUM_DISTILL_STEPS)).long()
    inference = np.floor(np.linspace(0, NUM_DISTILL_STEPS, num=num_steps, endpoint=False)).astype(np.int64)
    return (torch.flip(indices, [0])[inference].float() / NUM_TRAIN_TIMESTEPS).to(torch.float32)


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
        self.text_encoder = UMT5EncoderModel.from_pretrained(
            os.path.join(base_checkpoint_dir, "text_encoder"), torch_dtype=torch.bfloat16
        ).eval()
        whisper_dir = os.path.join(checkpoint_dir, "whisper-large-v3")
        self.audio_feature_extractor = AutoFeatureExtractor.from_pretrained(whisper_dir)
        self.audio_encoder = WhisperModel.from_pretrained(whisper_dir).eval()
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
        self.tt_vae = WanVAEDecoderAdapter(
            checkpoint_name=base_checkpoint_dir,
            parallel_config=VaeHWParallelConfig.from_tuples(
                height=(tp.factor, tp.mesh_axis), width=(sp.factor, sp.mesh_axis)
            ),
            ccl_manager=self.vae_ccl_manager,
            height=height,
            width=width,
            num_frames=num_frames,
            vae_t_chunk_size=None,
        )
        self.tt_vae.reload_weights()
        self.video_size = (height, width, num_frames)
        logger.info(f"VAE decoder loaded in {time.time() - t0:.1f} s")

    # -----------------------------------------------------------------------------------------------------------------
    # encoders
    # -----------------------------------------------------------------------------------------------------------------

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> tuple[torch.Tensor, torch.Tensor]:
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
        embeds = self.text_encoder(inputs.input_ids, inputs.attention_mask).last_hidden_state
        return embeds[:, None].to(torch.bfloat16), inputs.attention_mask

    @torch.no_grad()
    def encode_audio(self, speech: np.ndarray, fps: float, sample_rate: int = 16000) -> torch.Tensor:
        """Upstream ``get_audio_embedding_whisper`` (v1.6: no loudness normalization) -> [T_video, 5, 1280]."""
        video_length = int(len(speech) / sample_rate * fps)
        mels = [
            self.audio_feature_extractor(
                speech[i : i + WHISPER_MEL_CHUNK], sampling_rate=sample_rate, return_tensors="pt"
            ).input_features
            for i in range(0, len(speech), WHISPER_MEL_CHUNK)
        ]
        mel = torch.cat(mels, dim=-1).to(self.audio_encoder.dtype)
        hidden = []
        for i in range(0, mel.shape[-1], WHISPER_ENC_CHUNK):
            states = self.audio_encoder.encoder(mel[:, :, i : i + WHISPER_ENC_CHUNK], output_hidden_states=True)
            hidden.append(torch.stack(states.hidden_states, dim=2))
        hidden = torch.cat(hidden, dim=1)[:, : video_length * 2]  # [1, T_enc, 33, 1280]

        def resample(features: torch.Tensor) -> torch.Tensor:
            features = F.interpolate(features.transpose(1, 2), size=video_length, align_corners=True, mode="linear")
            return features.transpose(1, 2)

        groups = [hidden[:, :, i : i + 8].mean(dim=2) for i in (0, 8, 16, 24)] + [hidden[:, :, 32]]
        return torch.stack([resample(g) for g in groups], dim=2)[0]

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

    @torch.no_grad()
    def generate_at2v(
        self,
        prompt: str,
        audio_emb: torch.Tensor,
        *,
        num_inference_steps: int = NUM_DISTILL_STEPS,
        seed: int = 42,
        output_type: str = "np",
    ) -> np.ndarray | torch.Tensor:
        """Text + audio to video. ``audio_emb``: per-frame windows [1, num_frames, 5, 5, 1280]."""
        height, width, num_frames = self.video_size
        assert (num_frames - 1) % self.vae_scale_temporal == 0, "num_frames - 1 must be divisible by 4"
        t0 = time.time()
        prompt_embeds, prompt_mask = self.encode_prompt(prompt)
        logger.info(f"umT5 {time.time() - t0:.1f} s")

        T = (num_frames - 1) // self.vae_scale_temporal + 1
        H, W = height // self.vae_scale_spatial, width // self.vae_scale_spatial
        generator = torch.Generator().manual_seed(seed)
        latents = torch.randn((1, self.config["in_channels"], T, H, W), generator=generator, dtype=torch.float32)

        self.scheduler.set_timesteps(num_inference_steps, sigmas=distill_sigmas(num_inference_steps))
        inputs = {}
        for phase, model in self.transformers.items():
            ctx = model.get_context((T, H, W))
            prompt_tt = model.prepare_text(prompt_embeds, prompt_mask)
            audio_tt = model.prepare_audio(audio_emb, ctx.latent_shape[0])
            inputs[phase] = (ctx, prompt_tt, audio_tt)

        t0 = time.time()
        for i, t in enumerate(self.scheduler.timesteps):
            phase = "mix" if i < ref.DISTILL_MIX_STEPS else "opsd"
            model = self.transformers[phase]
            ctx, prompt_tt, audio_tt = inputs[phase]
            ts = time.time()
            mods, final = model.prepare_modulation(float(t))
            x = model._sp_tensor(model.patchify(latents.to(torch.bfloat16)))
            out = model.forward_device(x, prompt_tt, audio_tt, mods, final, ctx)
            noise_pred = model.unpatchify(ttnn.to_torch(ttnn.get_device_tensors(out)[0]), ctx).float()
            latents = self.scheduler.step(-noise_pred, t, latents, return_dict=False)[0]
            logger.info(f"step {i} ({phase}, t={float(t):.1f}) {time.time() - ts:.2f} s")
        logger.info(f"denoising {time.time() - t0:.1f} s")

        if output_type == "latent":
            return latents
        t0 = time.time()
        frames = self.decode(latents)
        logger.info(f"VAE decode {time.time() - t0:.1f} s")
        return frames
