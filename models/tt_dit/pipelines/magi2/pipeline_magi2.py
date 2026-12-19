# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text-to-video+audio pipeline on a Blackhole Galaxy (SandAI-org/MAGI-2-preview @ f68a0f9,
`inference/pipeline/inference_engine.py`).

Prompt -> Qwen3.5-27B `hidden_states[-3]` (TP 8 over axis 1) -> preview DiT on the 4x8 mesh at 896x512, UniPC
(flow, shift 7) with CFG against the negative prompt (video 5, audio 7; conditional and unconditional in one forward)
-> refiner DiT at 1920x1088 (preview latent upsampled to 2T - 1 latent frames, 5 UniPC steps, CFG 2, as
`evaluate_magi2_refiner_with_latent` with configs/magi2_refiner.json) -> TurboVAED sliding-window video decode and the
Oobleck audio decoder. Latents and samplers stay on the host in fp32, as in the reference; every model call runs on
device.

Reference images (image-to-video, ref2vid; `Magi2InferenceEngine.evaluate` with `image`): each image resized,
encoded by the Wan2.2 VAE encoder on the host (`vae/`) and appended to both preview CFG sequences after its special
token (the prompt's encoding pooled over its "<Figure N>" tokens); the prompt gets the reference hint
(`conditioning_magi2`). The refiner takes no reference images.

Checkpoint: the `sand-ai/MAGI-2-preview` directory (`preview/`, `refiner/`, `text_encoder/`, `turbo_vae/`, `vae/`,
`stable-audio-open-1.0/`).
"""

from __future__ import annotations

import dataclasses
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

import ttnn

from ...models.transformers.magi2.layers_magi2 import MeshLayout, text_slots
from ...models.transformers.magi2.ops_magi2 import release_pool
from ...models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer, PreviewSequencePair
from ...models.vae.vae_turbo_magi2 import TurboVAEDDecoder
from ...parallel.config import ParallelFactor, VaeHWParallelConfig
from ...parallel.manager import CCLManager
from ...utils.dbcache import DBCacheConfig
from .conditioning_magi2 import (
    Wan22ImageEncoder,
    ensure_figure_tokens,
    figure_id,
    normalize_prompt,
    parse_images,
    preprocess_image,
    special_tokens,
)
from .step_cache_magi2 import PreviewCacheConfig, PreviewStepCache

# inference_engine.DEFAULT_NEGATIVE_PROMPT (use_negative_prompt is on in configs/magi2_preview.json).
NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
    ", low quality, worst quality, poor quality, noise, background noise, hiss, hum, buzz, crackle, static, "
    "compression artifacts, MP3 artifacts, digital clipping, distortion, muffled, muddy, unclear, echo, reverb, "
    "room echo, over-reverberated, hollow sound, distant, washed out, harsh, shrill, piercing, grating, tinny, "
    "thin sound, boomy, bass-heavy, flat EQ, over-compressed, abrupt cut, jarring transition, sudden silence, "
    "looping artifact, music, instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, "
    "disorganized, messy, cheap sound"
    ", emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, mechanical, monotone, flat intonation, "
    "undynamic, boring, reading from a script, AI voice, synthetic, text-to-speech, TTS, insincere, fake emotion, "
    "exaggerated, overly dramatic, melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, "
    "stuttering, stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, creaky "
    "voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, plosives, p-pops, "
    "coughing, clearing throat, sneezing, speaking too fast, rushed, speaking too slow, dragged out, unnatural "
    "pauses, awkward silence, choppy, disconnected, multiple speakers, two voices, background talking, out of tune, "
    "off-key, autotune artifacts"
)

# turbo_vaed.TurboVAED: Wan2.2 latent statistics; the decoder takes z * std + mean.
LATENT_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813, 0.0891, 0.1570,
    -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322,
    0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.1230, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.0520,
    0.3748, 0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
]  # fmt: skip
LATENT_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.4990, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901, 0.6885, 0.6165,
    0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917,
    0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.0600,
    0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]  # fmt: skip


VAE_COPY_THREADS = 8  # host threads writing the decoded uint8 shards into the frames


@dataclass
class Magi2Config:
    """configs/magi2_preview.json `evaluation_config` values the pipeline uses, and the clip: 10 s (the only length
    the model supports) at the preview resolution."""

    seconds: float = 10.0
    width: int = 896
    height: int = 512
    fps: float = 12.5
    shift: float = 7.0
    vae_stride: tuple[int, int, int] = (8, 16, 16)
    z_dim: int = 48
    audio_channels: int = 64
    audio_latent_fps: float = 25.0
    video_guidance: float = 5.0
    audio_guidance: float = 7.0
    num_inference_steps: int = 100
    text_skip_layer: int = 2
    text_max_length: int = 7000
    ref_image_type: str = "original"  # reference images: long edge = the clip's long side ("original") or 320 x 320
    # The most reference-image tokens (latent tokens + one special token per image) a call takes at full size with all
    # models resident, lossless: test_ref_image_capacity (job 291584) fit 16 square "original" images (56 x 56 latents,
    # 112,640 rows per sequence with a 4,096-row prompt) and not 18; 14 leaves room for the 8,192-row prompt bucket.
    # That is 26 original-size 16:9 images (30 x 56).
    ref_max_tokens: int = 14 * (1 + 56 * 56)
    # Step caching of the preview DiT (DBCache: skip the middle layers on steps whose first layer barely changed its
    # output); None: every step computes every layer. Lossy.
    preview_cache: PreviewCacheConfig | None = None
    # A guidance interval: the unconditional (negative prompt) sequence runs on the first `uncond_warmup` steps and then
    # on every `uncond_interval`-th step; the other steps run the conditional sequence alone and reuse the last
    # unconditional output. 1: every step (the reference). Lossy; with a step cache each sequence has its own, whose
    # warmup and caps count that sequence's forwards. Keeps both sequences' device state (more DRAM).
    uncond_interval: int = 1
    uncond_warmup: int = 0

    def runs_uncond(self, step: int) -> bool:
        """Whether preview step `step` (from 0) runs the unconditional sequence."""
        i, w = self.uncond_interval, self.uncond_warmup
        return i <= 1 or step < w or (step - w) % i == 0


@dataclass
class ReferenceImages:
    """A call's reference images (`_encode_images`), in sorted "<Figure N>" key order: each one's normalised Wan2.2
    latent (48, h, w) fp32 and figure number; `special` [images, 5120] bf16, their special tokens."""

    latents: list[torch.Tensor]
    figure_ids: list[int]
    special: torch.Tensor | None = None

    @property
    def hw(self) -> list[tuple[int, int]]:
        return [tuple(x.shape[1:]) for x in self.latents]

    def tokens(self) -> list[torch.Tensor]:
        """Each image's latent tokens [h * w, 48] in raster order (`img2tokens`)."""
        return [x.permute(1, 2, 0).reshape(-1, x.shape[0]) for x in self.latents]


@dataclass
class Magi2RefinerConfig:
    """configs/magi2_refiner.json `evaluation_config` values for the refiner stage (entry.py preset "1080p"). The
    refiner sees no audio tokens (audio noise scale -1), so it has no audio guidance."""

    width: int = 1920
    height: int = 1088
    vae_stride: tuple[int, int, int] = (4, 16, 16)
    video_guidance: float = 2.0
    noise_value: int = 220  # index into the ZeroSNR DDPM signal levels
    num_inference_steps: int = 5
    shift: float = 5.0
    # where the prompt gives the cond sequence larger shards than the negative prompt's (past 2,048 tokens): the uncond
    # sequence reserves the cond's text rows (empty text blocks, masked), so both share one layout and one set of
    # per-shape buffers; else each forward's buffers are freed after it (a device sync between them)
    equal_layouts: bool = False
    # the unconditional forward on the first `uncond_steps` steps only, the later ones reusing its last output; 0: none
    # (no guidance, one forward a step); None: every step (the reference). Lossy.
    uncond_steps: int | None = None


def _cached(threshold: float, warmup: int, run: int) -> PreviewCacheConfig:
    """Preview step caching: layer 0 always computed, the last residual reused (no TaylorSeer: it extrapolates
    badly on MAGI-2), at most `run` cached steps in a row after `warmup` computed ones."""
    return PreviewCacheConfig(DBCacheConfig(Fn_compute_blocks=1, Bn_compute_blocks=0, residual_diff_threshold=threshold,
                                            max_warmup_steps=warmup, max_continuous_cached_steps=run,
                                            taylorseer_order=0))  # fmt: skip


# Lossy speed presets (Magi2Pipeline `speed_preset`): per preset and mode ("t2v": no reference images, "i2v": with
# them) the Magi2Config fields and, under "refiner", the Magi2RefinerConfig fields they set. The refiner's
# unconditional forward changes its output little (guidance 2.0: PSNR 39 dB against the reference refiner); preview
# caching computes 45 (fast) or 39 (fastest) of the 100 steps. Measured in models/tt_dit/models/Magi2.md.
SPEED_PRESETS: dict[str, dict[str, dict]] = {
    "fast": {
        mode: {"preview_cache": _cached(0.05, 10, 2), "refiner": {"uncond_steps": 0}} for mode in ("t2v", "i2v")
    },
    "fastest": {
        mode: {"preview_cache": _cached(0.05, 10, 3), "refiner": {"uncond_steps": 0, "num_inference_steps": 3}}
        for mode in ("t2v", "i2v")
    },
}


def preset_configs(config: Magi2Config, refiner_config: Magi2RefinerConfig, preset: str | None, mode: str
                   ) -> tuple[Magi2Config, Magi2RefinerConfig]:  # fmt: skip
    """`config` and `refiner_config` with speed preset `preset` (None: unchanged) for `mode` ("t2v" or "i2v")."""
    if preset is None:
        return config, refiner_config
    if preset not in SPEED_PRESETS:
        raise ValueError(f"unknown speed preset {preset!r}: {sorted(SPEED_PRESETS)}")
    fields = dict(SPEED_PRESETS[preset][mode])
    refiner = fields.pop("refiner", {})
    return dataclasses.replace(config, **fields), dataclasses.replace(refiner_config, **refiner)


def zero_snr_sigmas(
    num_timesteps: int = 1000, linear_start: float = 0.00085, linear_end: float = 0.012
) -> torch.Tensor:
    """`inference_engine.ZeroSNRDDPMDiscretization()(1000, do_append_zero=False, flip=True)` (shift_scale 1): the
    rescaled sqrt(alpha_cumprod) with the last step at 0, index 0 = t 0 (signal ~1)."""
    betas = torch.linspace(linear_start**0.5, linear_end**0.5, num_timesteps, dtype=torch.float64) ** 2
    acp = torch.tensor(np.cumprod(1.0 - betas.numpy(), axis=0), dtype=torch.float32)
    s = acp.sqrt()
    s0, st = s[0].clone(), s[-1].clone()
    s = (s - st) * (s0 / (s0 - st))
    return s  # get_sigmas flips to t descending, __call__(flip=True) flips back


def set_flow_timesteps(sched, num_inference_steps: int, shift: float) -> None:
    """`FlowUniPCMultistepScheduler.set_timesteps(n, shift=shift)` of the reference: sigmas linspace(sigma_max, 0,
    n + 1)[:-1] with sigma_max = 0.999 (its shift-1 training sigmas), shifted, then a final 0; timesteps sigma * 1000
    truncated to int64. diffusers' use_flow_sigmas schedule differs (e.g. last timesteps 182, 130, 72 instead of 177,
    124, 65 at 100 steps, shift 7)."""
    sched.set_timesteps(num_inference_steps)  # resets the solver state
    alphas = np.linspace(1, 1 / 1000, 1000)[::-1].copy()
    sigma_max = torch.from_numpy(1.0 - alphas).to(torch.float32)[0].item()
    sigmas = np.linspace(sigma_max, 0.0, num_inference_steps + 1).copy()[:-1]
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    sched.timesteps = torch.from_numpy(sigmas * 1000).to(torch.int64)
    sched.sigmas = torch.from_numpy(np.concatenate([sigmas, [0.0]]).astype(np.float32))
    sched.num_inference_steps = num_inference_steps


def flow_unipc_scheduler(shift: float):
    """sampler.FlowUniPCMultistepScheduler (Wan's flow UniPC: bh2, order 2, x0-prediction, final sigma 0) as the
    diffusers scheduler it was derived from. Set its schedule with set_flow_timesteps (not set_timesteps)."""
    from diffusers.schedulers import UniPCMultistepScheduler

    return UniPCMultistepScheduler(
        num_train_timesteps=1000,
        solver_order=2,
        prediction_type="flow_prediction",
        use_flow_sigmas=True,
        flow_shift=shift,
        predict_x0=True,
        solver_type="bh2",
        lower_order_final=True,
        final_sigmas_type="zero",
    )


def load_tokenizer(text_encoder_dir: str):
    """The text encoder's tokenizer as `qwen35.Qwen35TextEncoder` sets it up: right padding, CJK characters split
    into their own pre-tokens."""
    from tokenizers import Regex, pre_tokenizers
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(text_encoder_dir, padding_side="right")
    cjk = pre_tokenizers.Split(
        pattern=Regex(r"([ᄀ-ᇿ⺀-꓏ꡀ-힯豈-﫿︰-﹏･-ￜ\U00020000-\U0002FFFF])"),
        behavior="isolated",
    )
    tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk, tok.backend_tokenizer.pre_tokenizer])
    return tok


class Magi2Pipeline:
    def __init__(self, mesh_device: ttnn.MeshDevice, checkpoint_dir: str, *, config: Magi2Config | None = None,
                 refiner_config: Magi2RefinerConfig | None = None, text_encoder_dir: str | None = None,
                 preview_cache_dir: str | None = None, refiner_cache_dir: str | None = None,
                 low_precision: bool = False, trace: bool = False, speed_preset: str | None = None):  # fmt: skip
        """`mesh_device`: the 4x8 Galaxy mesh (FABRIC_1D_RING). The text encoder runs on it too (tensor-parallel along
        axis 1, the rows replicas). `text_encoder_dir` overrides `<checkpoint_dir>/text_encoder` (qwen36 derives the
        model name from the directory name).
        `preview_cache_dir` / `refiner_cache_dir`: the DiTs' tensor caches (see load_transformer / load_refiner).
        `low_precision`: the DiTs' and the decoders' lossy configuration (bf8 weights, lower math fidelity). `trace`:
        the preview DiT's layers run as a captured trace. `speed_preset`: a lossy speed preset of SPEED_PRESETS
        ("fast", "fastest"; None: off), applied per call for its mode (with or without reference images)."""
        if speed_preset is not None and speed_preset not in SPEED_PRESETS:
            raise ValueError(f"unknown speed preset {speed_preset!r}: {sorted(SPEED_PRESETS)}")
        self.speed_preset = speed_preset
        self.mesh_device = mesh_device
        self.checkpoint_dir = checkpoint_dir
        self.config = config or Magi2Config()
        self.refiner_config = refiner_config or Magi2RefinerConfig()
        self.text_encoder_dir = text_encoder_dir or os.path.join(checkpoint_dir, "text_encoder")
        self.low_precision = low_precision
        self.trace = trace
        self.step_callback = None  # tests: called after each preview step with (step, velocity, latent)
        ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
        self.layout = MeshLayout(mesh_device, ccl, sp_axis=1, tp_axis=0)
        self.preview_cache_dir, self.refiner_cache_dir = preview_cache_dir, refiner_cache_dir
        self.text_encoder = None
        self.null_text = None  # the negative prompt's encoding, the same for every call
        self.transformer = None
        self.refiner = None
        self.vae = None
        self.audio_decoder = None
        self.image_encoder = None  # the Wan2.2 VAE encoder (host), loaded with the first reference image
        self._tok = None
        self.timings: dict[str, float] = {}
        self.run_info: dict = {}  # the last call's token counts

    def load(self, *, refine: bool = True, images: bool = False) -> None:
        """Every model not loaded yet (the refiner only with `refine`, the host image encoder only with `images`),
        before any runs, in the order their transient load peaks need: the audio decoder (its conv weights are prepared
        on device, up to 3 GiB at a time; loaded even for calls without audio, so a later one cannot need that peak
        with the DiTs resident) and the VAE while most of DRAM is free, then the DiTs."""
        loads = [(self.text_encoder, self.load_text_encoder), (self.audio_decoder, self.load_audio_decoder),
                 (self.vae, self.load_vae), (self.transformer, self.load_transformer)]  # fmt: skip
        if refine:
            loads.append((self.refiner, self.load_refiner))
        if images:
            loads.append((self.image_encoder, self.load_image_encoder))
        for model, load in loads:
            if model is None:
                load()

    def _tokenizer(self):
        if self._tok is None:
            self._tok = load_tokenizer(self.text_encoder_dir)
        return self._tok

    def load_text_encoder(self) -> None:
        """Qwen3.5-27B without its last `text_skip_layer` layers, for prompts up to `text_max_length` tokens."""
        from ...encoders.magi2.encoder_qwen35_magi2 import GDN_CHUNK, Qwen35TextEncoderMagi2

        t0 = time.time()
        hf_model = os.environ.get("HF_MODEL")
        os.environ["HF_MODEL"] = self.text_encoder_dir  # qwen36's model args read the checkpoint from it
        try:
            max_len = GDN_CHUNK * -(-self.config.text_max_length // GDN_CHUNK)
            self.text_encoder = Qwen35TextEncoderMagi2(self.mesh_device, skip_layer=self.config.text_skip_layer,
                                                       max_seq_len=max_len)  # fmt: skip
            # its lasting state made now, before the other models load, not between a call's buffers
            self.text_encoder.warm_up()
        finally:
            if hf_model is None:
                del os.environ["HF_MODEL"]
            else:
                os.environ["HF_MODEL"] = hf_model
        self.timings["text_encoder_load_s"] = time.time() - t0

    def encode_prompts(self, prompts: list[str], *, warm_runs: int = 0) -> list[torch.Tensor]:
        """Each prompt (structured JSON prompts normalised as the reference encoder does) -> [T, 5120] bf16
        (`hidden_states[-3]` of Qwen3.5-27B). `warm_runs`: encode the prompts that many more times and record the
        fastest as `text_encode_warm_s`."""
        tok = self._tokenizer()
        ids = [
            tok([normalize_prompt(p)], return_tensors="pt", padding="longest", max_length=self.config.text_max_length,
                truncation=True)["input_ids"]
            for p in prompts
        ]  # fmt: skip
        if self.text_encoder is None:
            self.load_text_encoder()
        t0 = time.time()
        out = [self.text_encoder.encode(i)[0].to(torch.bfloat16) for i in ids]
        self.timings["text_encode_s"] = time.time() - t0
        logger.info(f"text encoder: token counts {[i.shape[1] for i in ids]}, {self.timings['text_encode_s']:.1f} s")
        for _ in range(warm_runs):
            t0 = time.time()
            for i in ids:
                self.text_encoder.encode(i)
            dt = time.time() - t0
            self.timings["text_encode_warm_s"] = min(dt, self.timings.get("text_encode_warm_s", dt))
        return out

    def load_transformer(self, cache_dir: str | None = None) -> None:
        """From `cache_dir` (default `preview_cache_dir`; tensorbin files, Magi2PreviewTransformer.save_cache) when it
        holds a complete cache, else from the safetensors checkpoint (about 14 min), writing the cache when a cache
        directory is given."""
        t0 = time.time()
        cache_dir = cache_dir or self.preview_cache_dir
        self.transformer = Magi2PreviewTransformer(self.layout)
        self.transformer.trace = self.trace
        cached = cache_dir is not None and Magi2PreviewTransformer.cache_exists(cache_dir)
        if cached:
            self.transformer.load_cache(cache_dir)
        else:
            self.transformer.load_checkpoint(os.path.join(self.checkpoint_dir, "preview"))
        self.timings["preview_load_s"] = time.time() - t0
        logger.info(
            f"preview DiT loaded in {self.timings['preview_load_s']:.0f} s ({'cache' if cached else 'checkpoint'})"
        )
        if cache_dir is not None and not cached:
            t0 = time.time()
            self.transformer.save_cache(cache_dir)
            logger.info(f"preview DiT cache written to {cache_dir} in {time.time() - t0:.0f} s")
        if self.low_precision:
            self.transformer.set_low_precision()
        # the expert weights made now (one sync), not on each MoE layer's first call in the first step
        self.transformer.prepare_expert_weights()
        self.transformer.keep_forward_weights()

    def latent_shape(self, seconds: float, width: int, height: int) -> tuple[tuple[int, int, int], int]:
        """((T, h, w) video latent, audio latent frames) of a clip."""
        c = self.config
        frames = int(round(seconds * c.fps * 2))
        t = (frames - 1) // c.vae_stride[0] + 1
        return (t, height // c.vae_stride[1], width // c.vae_stride[2]), int(round(seconds * c.audio_latent_fps))

    def load_image_encoder(self) -> None:
        t0 = time.time()
        self.image_encoder = Wan22ImageEncoder.from_checkpoint_dir(self.checkpoint_dir, LATENT_MEAN, LATENT_STD)
        self.timings["image_encoder_load_s"] = time.time() - t0

    def check_request(self, prompt: str, images) -> None:
        """Before any model runs: a prompt past text_max_length tokens is truncated, as the reference encoder does
        (logged). (The reference images' size is checked when they are resized, before encoding: encode_images.)"""
        if parse_images(images):
            prompt = ensure_figure_tokens(prompt)
        n = self._tokenizer()([normalize_prompt(prompt)], return_tensors="pt")["input_ids"].shape[1]
        if n > self.config.text_max_length:
            logger.warning(f"prompt of {n} tokens: truncated to {self.config.text_max_length} (as the reference)")

    def encode_images(self, images) -> ReferenceImages | None:
        """`_encode_images`: the images argument (a path or image = <Figure 1>, or {"<Figure N>": path} / its JSON) ->
        their latents at the config's `ref_image_type`, in sorted key order (None without images). All images must
        give the same latent size (the reference stacks them)."""
        image_dict = parse_images(images)
        if not image_dict:
            return None
        c = self.config
        keys = sorted(image_dict)
        t0 = time.time()
        pixels = [preprocess_image(image_dict[k], c.ref_image_type, c.height, c.width) for k in keys]
        self.timings["image_preprocess_s"] = time.time() - t0
        n_tokens = sum(1 + (p.shape[-2] // c.vae_stride[1]) * (p.shape[-1] // c.vae_stride[2]) for p in pixels)
        if n_tokens > c.ref_max_tokens:
            raise ValueError(f"{len(pixels)} reference images make {n_tokens} tokens, past ref_max_tokens "
                             f"{c.ref_max_tokens} (what fits at full size)")  # fmt: skip
        if self.image_encoder is None:  # load() loads it with the other models for a call with images
            self.load_image_encoder()
        t0 = time.time()
        latents = [self.image_encoder(p) for p in pixels]
        self.timings["image_encode_s"] = time.time() - t0
        if len({tuple(x.shape) for x in latents}) > 1:
            raise ValueError(f"reference images must give one latent size (the reference stacks them), got "
                             f"{[tuple(x.shape[1:]) for x in latents]}: use ref_image_type 'square' or one aspect")  # fmt: skip
        refs = ReferenceImages(latents, [figure_id(k) for k in keys])
        logger.info(f"reference images {keys}: latents {refs.hw}, {self.timings['image_encode_s']:.1f} s encode")
        return refs

    def sample(self, text: torch.Tensor, null_text: torch.Tensor, *, seed: int,
               refs: ReferenceImages | None = None) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Preview denoising (`Magi2PreviewSampler.sample`) at the config's clip length and size: returns the video
        latent (1, 48, T, H, W) and the audio latent (1, A, 64), fp32 on host. `refs` (with `special` set): reference
        images in both CFG sequences."""
        c, model = self.config, self.transformer
        steps = c.num_inference_steps
        t_setup = time.time()
        (t_len, h, w), n_audio = self.latent_shape(c.seconds, c.width, c.height)
        gen = torch.Generator().manual_seed(seed)
        latent = torch.randn(1, c.z_dim, t_len, h, w, generator=gen)
        audio = torch.randn(1, n_audio, c.audio_channels, generator=gen)
        # the run's activation buffers (CCL gathers) are freed at its end: made again on the next call
        with self.layout.ccl_manager.transient_ping_pong_buffers():
            ref_hw, special = (refs.hw, refs.special) if refs else ((), None)
            ref_tokens = refs.tokens() if refs else ()
            # one layout for both (the uncond reserves the cond's text rows): one set of the ring attention's buffers
            seqs = model.cfg_sequences((t_len, h, w), n_audio, [x.shape[0] for x in (text, null_text)], ref_hw,
                                       equal_layouts=True)  # fmt: skip
            # steps without the unconditional sequence run the conditional one alone (its own device state and rows)
            cond_alone = any(not c.runs_uncond(i) for i in range(steps))
            pair = PreviewSequencePair(*seqs, release_parts=not cond_alone)
            text_rows = model.prepare_run_text(pair, (text, null_text), special)
            cond_rows = model.prepare_run_text(seqs[0], [text], special) if cond_alone else None
            self.run_info.update(preview_tokens=[s.n for s in seqs], preview_rows=[s.padded for s in seqs],
                                 text_tokens=[x.shape[0] for x in (text, null_text)])  # fmt: skip
            logger.info(f"preview: latent {tuple(latent.shape)}, {seqs[0].n} / {seqs[1].n} tokens (cond / uncond), "
                        f"{seqs[0].n_ref} of them for {len(ref_hw)} reference images")  # fmt: skip

            caches = {}  # step caches by the sequence run: "pair" (CFG pair) and "cond" (the conditional one alone)
            if c.preview_cache is not None:  # their buffers before the run's transient ones
                for key, seq in (("pair", pair), ("cond", seqs[0] if cond_alone else None)):
                    if seq is not None:
                        caches[key] = PreviewStepCache(c.preview_cache, len(model.block.layers))
                        caches[key].begin(model, seq)
            forwards, uncond = {"pair": 0, "cond": 0}, None
            v_sched, a_sched = flow_unipc_scheduler(c.shift), flow_unipc_scheduler(c.shift)
            set_flow_timesteps(v_sched, steps, c.shift)
            set_flow_timesteps(a_sched, steps, c.shift)
            t0 = time.time()
            self.timings["preview_setup_s"] = t0 - t_setup  # host work and queued uploads (no sync)
            try:
                for i, t in enumerate(v_sched.timesteps):
                    tv = latent[0].permute(1, 2, 3, 0).reshape(-1, c.z_dim)
                    key = "pair" if c.runs_uncond(i) else "cond"
                    forwards[key] += 1
                    cache = caches.get(key)
                    if key == "pair":
                        (vc, ac), uncond = model.forward_cfg(pair, text_rows, tv, audio[0], float(t), ref_tokens,
                                                             step_cache=cache)  # fmt: skip
                    else:
                        vc, ac = model.forward(seqs[0], cond_rows, tv, audio[0], float(t), ref_tokens,
                                               step_cache=cache)  # fmt: skip
                    vu, au = uncond
                    v = vu + c.video_guidance * (vc - vu)
                    a = au + c.audio_guidance * (ac - au)
                    v = v.reshape(t_len, h, w, c.z_dim).permute(3, 0, 1, 2).unsqueeze(0)
                    latent = v_sched.step(v, t, latent, return_dict=False)[0]
                    audio = a_sched.step(a.unsqueeze(0), t, audio, return_dict=False)[0]
                    if self.step_callback is not None:  # tests: the step's velocity and latent
                        self.step_callback(i, v, latent)
                    if i == 0:
                        self.timings["preview_first_step_s"] = time.time() - t0
                    tag = "" if key == "pair" else " (conditional only)"
                    tag += " (cached)" if cache is not None and cache.cached[-1] else ""
                    logger.info(f"step {i + 1}/{steps} t={int(t)}{tag}: {(time.time() - t0) / (i + 1):.2f} s/step")
            except BaseException:  # the step caches' buffers do not outlive the run (the models stay loaded)
                ttnn.synchronize_device(self.mesh_device)
                for cache in caches.values():
                    cache.release()
                raise
            model.release_trace()
            ttnn.synchronize_device(self.mesh_device)  # nothing in flight reads the buffers the scope frees
            self.run_info["preview_forwards"] = forwards
            for key, cache in caches.items():
                summary = self.run_info.setdefault("preview_cache", {})[key] = cache.summary()
                cache.release()
                logger.info(f"preview step cache ({key}): {summary['computed']} of {summary['steps']} forwards "
                            f"computed, cached {summary['cached_steps']}")  # fmt: skip
            for rows in (text_rows, cond_rows):
                if hasattr(rows, "release"):
                    rows.release()
                elif rows is not None:
                    ttnn.deallocate(rows)
            if cond_alone:  # the sequences' own device state (the pair's goes with it)
                for seq in seqs:
                    seq.release_device_state()
        model.release_run_buffers()
        release_pool(self.layout.ccl_manager)
        self.timings["preview_denoise_s"] = time.time() - t0
        self.timings["preview_s_per_step"] = self.timings["preview_denoise_s"] / steps
        return latent, audio

    def load_refiner(self, cache_dir: str | None = None) -> None:
        """The refiner DiT from `cache_dir` (default `refiner_cache_dir`; Magi2RefinerTransformer.save_cache) when
        complete, else from `<checkpoint>/refiner` (writing the cache when a cache directory is given)."""
        from ...models.transformers.magi2.transformer_magi2_refiner import Magi2RefinerTransformer

        t0 = time.time()
        cache_dir = cache_dir or self.refiner_cache_dir
        self.refiner = Magi2RefinerTransformer(self.layout)
        cached = cache_dir is not None and Magi2RefinerTransformer.cache_exists(cache_dir)
        if cached:
            self.refiner.load_cache(cache_dir)
        else:
            self.refiner.load_checkpoint(os.path.join(self.checkpoint_dir, "refiner"))
        self.timings["refiner_load_s"] = time.time() - t0
        logger.info(
            f"refiner DiT loaded in {self.timings['refiner_load_s']:.0f} s ({'cache' if cached else 'checkpoint'})"
        )
        if cache_dir is not None and not cached:
            t0 = time.time()
            self.refiner.save_cache(cache_dir)
            logger.info(f"refiner DiT cache written to {cache_dir} in {time.time() - t0:.0f} s")
        if self.low_precision:
            self.refiner.set_low_precision()
        self.refiner.keep_forward_weights()

    def refiner_latent_shape(self, preview_t: int) -> tuple[int, int, int]:
        rc = self.refiner_config
        return 2 * preview_t - 1, rc.height // rc.vae_stride[1], rc.width // rc.vae_stride[2]

    def refine(self, latent: torch.Tensor, text: torch.Tensor, null_text: torch.Tensor, *, seed: int) -> torch.Tensor:
        """`Magi2InferenceEngine.evaluate_magi2_refiner_with_latent` with the shipped config: the preview latent
        (1, 48, T, h, w) upsampled trilinearly (align_corners) to (2T - 1, 68, 120), noised to the ZeroSNR level at
        index 220, then 5 UniPC steps (shift 5), each a conditional and an unconditional forward with CFG 2. Returns
        the refined latent (1, 48, 2T - 1, 68, 120), fp32 on host."""
        rc, model = self.refiner_config, self.refiner
        steps = rc.num_inference_steps
        t_setup = time.time()
        thw = self.refiner_latent_shape(latent.shape[2])
        x = torch.nn.functional.interpolate(latent.float(), size=thw, mode="trilinear", align_corners=True)
        gen = torch.Generator().manual_seed(seed + 1)
        sigma = zero_snr_sigmas()[rc.noise_value]
        x = x * sigma + torch.randn(x.shape, generator=gen) * (1 - sigma**2) ** 0.5
        # the run's activation buffers (CCL gathers) are freed at its end: made again on the next call
        t_noise = time.time()
        with self.layout.ccl_manager.transient_ping_pong_buffers():
            # equal_layouts: the uncond reserves the cond's text rows where they are more (built once)
            null_rows = max(text_slots(text.shape[0]), text_slots(null_text.shape[0])) if rc.equal_layouts else None
            if rc.uncond_steps is not None and rc.uncond_steps < 0:
                raise ValueError(f"refiner uncond_steps must be >= 0 or None, got {rc.uncond_steps}")
            uncond_steps = steps if rc.uncond_steps is None else min(rc.uncond_steps, steps)
            seqs = [model.sequence(thw, text.shape[0])]
            if uncond_steps:
                seqs.append(model.sequence(thw, null_text.shape[0], null_rows))
            t_seqs = time.time()
            text_rows = [model.prepare_text(s, t, blocks_only=True) for s, t in zip(seqs, (text, null_text))]
            ttnn.synchronize_device(self.mesh_device)  # the setup's device work in its own time, not the first step's
            t_end = time.time()
            self.timings["refiner_setup_s"] = t_end - t_setup
            logger.info(f"refiner setup {t_end - t_setup:.2f} s: upsample + noise {t_noise - t_setup:.2f}, sequences "
                        f"{t_seqs - t_noise:.2f}, text rows {t_end - t_seqs:.2f}")  # fmt: skip
            self.run_info.update(refiner_tokens=[s.n for s in seqs], refiner_rows=[s.rows.padded_len for s in seqs],
                                 refiner_k_chunk=[s.k_chunk for s in seqs])  # fmt: skip
            logger.info(f"refiner: latent {tuple(x.shape)}, {' / '.join(str(q.n) for q in seqs)} tokens (cond / "
                        f"uncond), the uncond forward on {uncond_steps} of {steps} steps")  # fmt: skip
            sched = flow_unipc_scheduler(rc.shift)
            set_flow_timesteps(sched, steps, rc.shift)
            z = self.config.z_dim
            t0 = time.time()
            # A prompt past 2,048 tokens gives the conditional sequence larger shards than the negative prompt's: the
            # buffers kept per shape (the attention's gathered K / V, about 1 GiB per chip a set; the collectives'
            # ping-pong buffers) then come in two sets, which do not fit beside the resident models. Then each
            # forward's set is freed after it (a device sync between the two forwards).
            one_set = len({q.rows.rows_per_shard for q in seqs}) == 1
            vu = None
            ccl = self.layout.ccl_manager
            for i, t in enumerate(sched.timesteps):
                tokens = x[0].permute(1, 2, 3, 0).reshape(-1, z)
                # both forwards queued before the first download: no host round trip between them on the device
                outs = []
                for s, r in list(zip(seqs, text_rows))[: 2 if i < uncond_steps else 1]:
                    if one_set:
                        outs.append(model.velocity(s, r, tokens, text_blocks=True))
                        continue
                    with ccl.transient_ping_pong_buffers():
                        outs.append(model.velocity(s, r, tokens, text_blocks=True))
                        ttnn.synchronize_device(self.mesh_device)  # nothing in flight reads the buffers freed here
                    release_pool(ccl)
                vc, *rest = (s.download_video(o, z) for s, o in zip(seqs, outs))
                vu = rest[0] if rest else vu
                for o in outs:
                    ttnn.deallocate(o)
                v = vc if vu is None else vu + rc.video_guidance * (vc - vu)
                v = v.reshape(*thw, z).permute(3, 0, 1, 2).unsqueeze(0)
                x = sched.step(v, t, x, return_dict=False)[0]
                if i == 0:
                    self.timings["refiner_first_step_s"] = time.time() - t0
                logger.info(f"refiner step {i + 1}/{steps} t={int(t)}: {(time.time() - t0) / (i + 1):.2f} s/step")
            ttnn.synchronize_device(self.mesh_device)  # nothing in flight reads the buffers the scope frees
        release_pool(self.layout.ccl_manager)
        self.timings["refiner_denoise_s"] = time.time() - t0
        self.timings["refiner_s_per_step"] = self.timings["refiner_denoise_s"] / steps
        return x

    def load_vae(self) -> None:
        """TurboVAED on the whole mesh: frame height over axis 0, width over axis 1."""
        t0 = time.time()
        d = os.path.join(self.checkpoint_dir, "turbo_vae")
        with open(os.path.join(d, "TurboV3-Wan22-TinyShallow_7_7.json")) as f:
            self.vae_config = json.load(f)
        shape = tuple(self.mesh_device.shape)
        parallel = VaeHWParallelConfig(
            height_parallel=ParallelFactor(factor=shape[0], mesh_axis=0),
            width_parallel=ParallelFactor(factor=shape[1], mesh_axis=1),
        )
        self.vae_ccl = CCLManager(self.mesh_device, topology=ttnn.Topology.Linear)
        self.vae = TurboVAEDDecoder.from_config(self.vae_config, mesh_device=self.mesh_device,
                                                parallel_config=parallel, ccl_manager=self.vae_ccl)  # fmt: skip
        if self.low_precision:
            self.vae.set_low_precision()
        ckpt = torch.load(os.path.join(d, "checkpoint.ckpt"), map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt.get("state_dict") or ckpt
        state = {(k[7:] if k.startswith("module.") else k): v.float() for k, v in state.items()}
        if not any(k.startswith("decoder.") for k in state):
            state = {f"decoder.{k}": v for k, v in state.items()}
        self.vae.load_torch_state_dict({k: v for k, v in state.items() if k.startswith("decoder.")})
        self.timings["vae_load_s"] = time.time() - t0

    def decode_video(self, latent: torch.Tensor) -> np.ndarray:
        """`TurboVAED._sliding_window_decode`: a first chunk of `first_chunk_size` latent frames, then chunks of
        `step_size`, each with one overlapping latent frame per side -> uint8 (T', H, W, 3). Each chunk is converted to
        uint8 on device and read without blocking; its frames are written on host threads while the next chunk
        decodes. Only the kept frames are read."""
        t0 = time.time()
        first, step = self.vae_config.get("first_chunk_size", 3), self.vae_config.get("step_size", 5)
        overlap = 4  # output frames per overlapping latent frame
        mean = torch.tensor(LATENT_MEAN).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENT_STD).view(1, -1, 1, 1, 1)
        z = (latent.float() * std + mean).to(torch.bfloat16).float()
        n = z.shape[2]
        pad = first - n if n < first else (-(n - first)) % step
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        n = z.shape[2]

        calls = []  # (latent slice, first chunk, kept output frames lo, hi of the chunk's output)
        if n == first:
            calls.append((z, True, 0, 4 * n - 3))
        else:
            calls.append((z[:, :, : first + 1], True, 0, 4 * (first + 1) - 3 - overlap))
            for i in range(first, n, step):
                last = i + step == n
                zc = z[:, :, i - 1 : (i + step if last else i + step + 1)]
                calls.append((zc, False, overlap, 4 * zc.shape[2] - (0 if last else overlap)))
        p = self.vae.patch_size
        total = sum(hi - lo for _, _, lo, hi in calls)
        video = torch.empty(total, z.shape[3] * 8 * p, z.shape[4] * 8 * p, self.vae.out_channels, dtype=torch.uint8)
        finishes, futures, off = [], [], 0  # `finishes` frees each chunk's device output on this thread
        # the decode's neighbor-pad buffers are freed at its end: made again on the next call
        with (
            self.vae_ccl.transient_ping_pong_buffers(),
            ThreadPoolExecutor(max_workers=VAE_COPY_THREADS) as copy_pool,
            ThreadPoolExecutor(max_workers=2) as pool,
        ):
            for zc, is_first, lo, hi in calls:
                finishes.append(self.vae.start_async(zc, is_first_chunk=is_first, keep=(lo, hi)))
                futures.append(pool.submit(finishes[-1], video[off : off + hi - lo], copy_pool))
                off += hi - lo
            for f in futures:
                f.result()
            ttnn.synchronize_device(self.mesh_device)  # nothing in flight reads the buffers the scope frees
        if pad:
            video = video[: -pad * 4]
        self.timings["vae_decode_s"] = time.time() - t0
        return video.numpy()

    def load_audio_decoder(self) -> None:
        """Stable Audio Open 1.0's Oobleck decoder (`audio_decoder.SAAudioFeatureExtractor`) on the whole mesh, the
        clip split over the devices in time (OobleckDecoder.forward_chunked). Lossless: fp32 convs with the hi/lo
        operand split; the low-precision configuration drops the split."""
        from safetensors.torch import load_file

        from ...models.audio_vae.oobleck_magi2 import OobleckDecoder

        t0 = time.time()
        d = os.path.join(self.checkpoint_dir, "stable-audio-open-1.0")
        with open(os.path.join(d, "model_config.json")) as f:
            full = json.load(f)
        self.audio_sample_rate = full["sample_rate"]
        cfg = full["model"]["pretransform"]["config"]["decoder"]["config"]
        keys = ("out_channels", "channels", "latent_dim", "c_mults", "strides", "final_tanh")
        split_mode = "off" if self.low_precision else "kernel"
        self.audio_decoder = OobleckDecoder(mesh_device=self.mesh_device, split_mode=split_mode,
                                            **{k: cfg[k] for k in keys if k in cfg})  # fmt: skip
        prefix = "pretransform.model.decoder."
        state = {k[len(prefix) :]: v.float() for k, v in load_file(os.path.join(d, "model.safetensors")).items()
                 if k.startswith(prefix)}  # fmt: skip
        self.audio_decoder.load_torch_state_dict(state)
        self.timings["audio_decoder_load_s"] = time.time() - t0

    def decode_audio(self, audio_latent: torch.Tensor) -> np.ndarray:
        """(1, A, 64) latent -> float32 (samples, 2) at `audio_sample_rate`, time-stretched by 441 / 512 as
        `inference_engine.decode_audio` does."""
        from scipy.signal import resample

        t0 = time.time()
        wave = self.audio_decoder.forward_chunked(audio_latent[0].T.unsqueeze(0).float())  # (1, 2, A * 2048)
        audio = wave[0].T.numpy()
        self.timings["audio_decode_s"] = time.time() - t0
        return resample(audio, int(audio.shape[0] * 441 / 512)).astype(np.float32)

    def __call__(self, prompt: str, *, images=None, seed: int = 42, refine: bool = True,
                 decode_audio: bool = True) -> dict:  # fmt: skip
        """prompt -> {"video": uint8 (T, H, W, 3) at "fps", "video_latent", "audio_latent"[, "preview_latent"]
        [, "audio" float32 (samples, 2), "audio_sample_rate"]}. With `refine` (the production run) the video is the
        refiner's 1920x1088 at twice the preview frame rate and `preview_latent` holds the preview's latent; without,
        the preview's 896x512. Models not loaded yet are loaded first (`load`) and stay loaded for the next call.
        `images`: reference images (a path or image = <Figure 1>, or {"<Figure N>": path} or its JSON string); the
        prompt names them as <Figure N> and gets the reference hint. `timings["call_s"]` is the call's wall time
        (loads included)."""
        if self.speed_preset is None:
            return self._call(prompt, images=images, seed=seed, refine=refine, decode_audio=decode_audio)
        mode = "i2v" if parse_images(images) else "t2v"
        saved = self.config, self.refiner_config
        self.config, self.refiner_config = preset_configs(*saved, self.speed_preset, mode)
        try:
            return self._call(prompt, images=images, seed=seed, refine=refine, decode_audio=decode_audio)
        finally:
            self.config, self.refiner_config = saved

    def _call(self, prompt: str, *, images, seed: int, refine: bool, decode_audio: bool) -> dict:
        t_call = time.time()
        self.run_info = {}
        self.check_request(prompt, images)
        self.load(refine=refine, images=bool(parse_images(images)))
        refs = self.encode_images(images)
        if refs is not None:
            prompt = ensure_figure_tokens(prompt)
        if self.null_text is None:
            text, self.null_text = self.encode_prompts([prompt, NEGATIVE_PROMPT])
        else:
            (text,) = self.encode_prompts([prompt])
        null_text = self.null_text
        if refs is not None:
            t0 = time.time()
            refs.special = special_tokens(self._tokenizer(), prompt, refs.figure_ids, text, self.config.text_max_length)
            self.timings["special_token_s"] = time.time() - t0
        self.run_info.update(ref_images=len(refs.latents) if refs else 0,
                             ref_image_tokens=[h * w for h, w in refs.hw] if refs else [])  # fmt: skip
        latent, audio = self.sample(text, null_text, seed=seed, refs=refs)
        result = {"fps": self.config.fps, "audio_latent": audio}
        if refine:
            result["preview_latent"], latent = latent, self.refine(latent, text, null_text, seed=seed)
            result["fps"] = 2 * self.config.fps
        result["video"], result["video_latent"] = self.decode_video(latent), latent
        if decode_audio:
            result["audio"], result["audio_sample_rate"] = self.decode_audio(audio), self.audio_sample_rate
        self.timings["call_s"] = time.time() - t_call
        logger.info(f"call: {json.dumps(self.run_info)}, {self.timings['call_s']:.1f} s")
        return result
