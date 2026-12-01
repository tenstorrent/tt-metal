# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text-to-video(+audio) pipeline on a Blackhole Galaxy (SandAI-org/MAGI-2-preview @ f68a0f9,
`inference/pipeline/inference_engine.py`).

Prompt -> Qwen3.5-27B `hidden_states[-3]` (1x8 row of the mesh) -> preview DiT on the 4x8 mesh, UniPC (flow, shift 7)
with CFG against the negative prompt (video 5, audio 7) -> TurboVAED sliding-window decode (video) and the Oobleck
decoder (audio). The latents and the sampler stay on the host (fp32), as in the reference; every model call runs on
device. The 1080p refiner stage is not wired in yet: the output is the preview resolution (896x512, 12.5 fps).

Checkpoint: the `sand-ai/MAGI-2-preview` directory (`preview/`, `text_encoder/`, `turbo_vae/`,
`stable-audio-open-1.0/`).
"""

from __future__ import annotations

import gc
import json
import os
import tempfile
import time
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

import ttnn

from ...models.transformers.magi2.layers_magi2 import MeshLayout
from ...models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer
from ...models.vae.vae_turbo_magi2 import TurboVAEDDecoder
from ...parallel.config import ParallelFactor, VaeHWParallelConfig
from ...parallel.manager import CCLManager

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


# Per-mesh-shape defaults, as `pipelines/minimax_h3/pipeline_minimax_h3.py`'s `_PRESETS_BH`. Only the 4x8 Blackhole
# Galaxy is measured (stage 2): SP over the 8 columns (ring attention), TP over the 4 rows. An unlisted shape raises.
# `device_params` are what the mesh must be opened with (the pipeline test's): ring fabric with 8 KB packets.
_PRESETS_BH: dict[tuple[int, ...], dict] = {
    (4, 8): {
        "sp_axis": 1,
        "tp_axis": 0,
        "num_links": 2,
        "fabric_config": "FABRIC_1D_RING",
        "max_packet_payload_size_bytes": 8192,
        "l1_small_size": 32768,
    },
}

#: Server defaults: the shortest clip (13 frames = 4 latent frames) at the trained 896x512, the only size measured.
DEFAULT_SECONDS, DEFAULT_WIDTH, DEFAULT_HEIGHT = 1.0, 896, 512
WARMUP_PROMPT, WARMUP_STEPS = "Sunrise on a beach", 2
# qwen36 derives the model name from the text encoder's directory name.
TEXT_ENCODER_DIR_NAME = "Qwen3.5-27B"


def resolve_mesh_preset(mesh_shape: tuple[int, ...]) -> dict:
    preset = _PRESETS_BH.get(tuple(mesh_shape))
    if preset is None:
        raise ValueError(f"no MAGI-2 preset for mesh shape {tuple(mesh_shape)}; known: {list(_PRESETS_BH)}")
    return preset


def device_params(mesh_shape: tuple[int, ...]) -> dict:
    """`ttnn` mesh-open parameters for this shape's preset (what a server passes when it opens the mesh)."""
    preset = resolve_mesh_preset(mesh_shape)
    router = ttnn.FabricRouterConfig()
    router.max_packet_payload_size_bytes = preset["max_packet_payload_size_bytes"]
    return {
        "fabric_config": getattr(ttnn.FabricConfig, preset["fabric_config"]),
        "fabric_router_config": router,
        "l1_small_size": preset["l1_small_size"],
    }


def _text_encoder_dir(path: str, link_root: str | None = None) -> str:
    """A directory named `TEXT_ENCODER_DIR_NAME` that qwen36 can read the checkpoint from and write its weight cache in
    (it writes `<dir>/P150x8/...`): `path` itself when it has that name and is writable, else a directory under
    `link_root` (else a temporary one) holding links to `path`'s files. A server mounts the checkpoint read-only."""
    path = os.path.abspath(path)
    if os.path.basename(path) == TEXT_ENCODER_DIR_NAME and os.access(path, os.W_OK):
        return path
    link = os.path.join(link_root or tempfile.mkdtemp(prefix="magi2_text_"), TEXT_ENCODER_DIR_NAME)
    os.makedirs(link, exist_ok=True)
    for name in os.listdir(path):
        source, target = os.path.join(path, name), os.path.join(link, name)
        # Files only: a weight cache left in `path` (a directory) may be another mesh's or incomplete.
        if os.path.isfile(source) and not os.path.lexists(target):
            os.symlink(source, target)
    return link


@dataclass
class Magi2Config:
    """configs/magi2_preview.json `evaluation_config` values the pipeline uses."""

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


def flow_unipc_scheduler(shift: float):
    """sampler.FlowUniPCMultistepScheduler (Wan's flow UniPC: bh2, order 2, x0-prediction, final sigma 0) as the
    diffusers scheduler it was derived from."""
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


class Magi2Pipeline:
    def __init__(self, mesh_device: ttnn.MeshDevice, checkpoint_dir: str, *, config: Magi2Config | None = None,
                 sp_axis: int = 1, tp_axis: int = 0, num_links: int = 2, text_encoder_dir: str | None = None):  # fmt: skip
        """`mesh_device`: the 4x8 Galaxy mesh (FABRIC_1D_RING). The text encoder runs on a 1x8 row of it; it is built,
        used for the prompts and released before the DiT is loaded. `text_encoder_dir` overrides
        `<checkpoint_dir>/text_encoder` (qwen36 derives the model name from the directory name)."""
        self.mesh_device = mesh_device
        self.checkpoint_dir = checkpoint_dir
        self.config = config or Magi2Config()
        self.text_encoder_dir = text_encoder_dir or os.path.join(checkpoint_dir, "text_encoder")
        ccl = CCLManager(mesh_device=mesh_device, num_links=num_links, topology=ttnn.Topology.Ring)
        self.layout = MeshLayout(mesh_device, ccl, sp_axis, tp_axis)
        self.transformer = None
        self.vae = None
        self.timings: dict[str, float] = {}

    @classmethod
    def create_pipeline(cls, *, mesh_device: ttnn.MeshDevice, weights_dir: str | None = None,
                        text_encoder_dir: str | None = None, cache_dir: str | None = None, sp_axis: int | None = None,
                        tp_axis: int | None = None, num_links: int | None = None,
                        warmup: bool = True) -> Magi2Pipeline:  # fmt: skip
        """A pipeline with every model loaded, ready to serve, on a mesh opened with `device_params(mesh shape)`.

        `weights_dir` (else `MAGI2_CKPT`): the `sand-ai/MAGI-2-preview` directory. `text_encoder_dir` (else
        `MAGI2_TEXT_ENCODER`, else `<weights_dir>/text_encoder`). `cache_dir` (else `MAGI2_DIT_CACHE`): the DiT's tensorbin
        cache, read when complete, else written after the ~14 min checkpoint load. The parallel settings default to the
        mesh shape's preset. `warmup` runs one short request (`WARMUP_STEPS` steps at the default size) so the programs a
        request uses are compiled before the first one; the text encoder is built per request (see `encode_prompts`).
        """
        weights_dir = weights_dir or os.environ.get("MAGI2_CKPT")
        if not weights_dir or not os.path.isdir(weights_dir):
            raise ValueError(f"MAGI-2 needs weights_dir= or MAGI2_CKPT set to the checkpoint directory; got {weights_dir!r}")
        cache_dir = cache_dir or os.environ.get("MAGI2_DIT_CACHE")
        text_encoder_dir = text_encoder_dir or os.environ.get("MAGI2_TEXT_ENCODER")
        # The text encoder's weight cache goes beside the DiT's, so a server keeps it across restarts.
        text_cache_root = os.path.join(os.path.dirname(os.path.abspath(cache_dir)), "magi2_text_encoder") if cache_dir else None
        text_encoder_dir = _text_encoder_dir(text_encoder_dir or os.path.join(weights_dir, "text_encoder"), text_cache_root)
        preset = resolve_mesh_preset(tuple(mesh_device.shape))
        pipeline = cls(
            mesh_device,
            weights_dir,
            sp_axis=preset["sp_axis"] if sp_axis is None else sp_axis,
            tp_axis=preset["tp_axis"] if tp_axis is None else tp_axis,
            num_links=preset["num_links"] if num_links is None else num_links,
            text_encoder_dir=text_encoder_dir,
        )
        pipeline.load_transformer(cache_dir)
        pipeline.load_vae()
        pipeline.load_audio_decoder()
        if warmup:
            pipeline.warmup()
        return pipeline

    def warmup(self) -> None:
        t0 = time.time()
        self(WARMUP_PROMPT, num_inference_steps=WARMUP_STEPS)
        self.timings["warmup_s"] = time.time() - t0
        logger.info(f"warmup done in {self.timings['warmup_s']:.0f} s")

    # ------------------------------------------------------------ text

    def _tokenizer(self):
        from tokenizers import Regex, pre_tokenizers
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.text_encoder_dir, padding_side="right")
        # qwen35.Qwen35TextEncoder: CJK characters split into their own pre-tokens.
        cjk = pre_tokenizers.Split(
            pattern=Regex(
                r"([ᄀ-ᇿ⺀-꓏ꡀ-힯豈-﫿︰-﹏･-ￜ\U00020000-\U0002FFFF])"
            ),
            behavior="isolated",
        )
        tok.backend_tokenizer.pre_tokenizer = pre_tokenizers.Sequence([cjk, tok.backend_tokenizer.pre_tokenizer])
        return tok

    def encode_prompts(self, prompts: list[str]) -> list[torch.Tensor]:
        """Each prompt -> [T, 5120] bf16 (`hidden_states[-3]` of Qwen3.5-27B)."""
        from ...encoders.magi2.encoder_qwen35_magi2 import Qwen35TextEncoderMagi2

        t0 = time.time()
        tok = self._tokenizer()
        ids = [
            tok([p], return_tensors="pt", padding="longest", max_length=self.config.text_max_length,
                truncation=True)["input_ids"]
            for p in prompts
        ]  # fmt: skip
        os.environ["HF_MODEL"] = self.text_encoder_dir
        row = self.mesh_device.create_submesh(ttnn.MeshShape(1, tuple(self.mesh_device.shape)[1]))
        # Only one of a mesh and its submesh may hold the command queues: hand them over both ways (as the
        # flux3_klein upsampler does), else closing the mesh throws.
        self.mesh_device.quiesce_devices()
        max_len = max(128 * ((i.shape[1] + 127) // 128) for i in ids)
        encoder = Qwen35TextEncoderMagi2(row, skip_layer=self.config.text_skip_layer, max_seq_len=max(max_len, 1024))
        self.timings["text_encoder_load_s"] = time.time() - t0
        t0 = time.time()
        out = [encoder.encode(i)[0].to(torch.bfloat16) for i in ids]
        self.timings["text_encode_s"] = time.time() - t0
        logger.info(f"text encoder: token counts {[i.shape[1] for i in ids]}, {self.timings['text_encode_s']:.1f} s")
        del encoder
        gc.collect()
        row.quiesce_devices()
        return out

    # ------------------------------------------------------------ models

    def load_transformer(self, cache_dir: str | None = None) -> None:
        """From `cache_dir` (tensorbin files, Magi2PreviewTransformer.save_cache) when it holds a complete cache, else
        from the safetensors checkpoint (about 14 min), writing the cache when `cache_dir` is given."""
        t0 = time.time()
        self.transformer = Magi2PreviewTransformer(self.layout)
        cached = cache_dir is not None and Magi2PreviewTransformer.cache_exists(cache_dir)
        if cached:
            self.transformer.load_cache(cache_dir)
        else:
            self.transformer.load_checkpoint(os.path.join(self.checkpoint_dir, "preview"))
        self.timings["preview_load_s"] = time.time() - t0
        logger.info(f"preview DiT loaded in {self.timings['preview_load_s']:.0f} s ({'cache' if cached else 'checkpoint'})")
        if cache_dir is not None and not cached:
            t0 = time.time()
            self.transformer.save_cache(cache_dir)
            logger.info(f"preview DiT cache written to {cache_dir} in {time.time() - t0:.0f} s")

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
        ccl = CCLManager(self.mesh_device, topology=ttnn.Topology.Linear)
        self.vae = TurboVAEDDecoder.from_config(self.vae_config, mesh_device=self.mesh_device,
                                                parallel_config=parallel, ccl_manager=ccl)  # fmt: skip
        ckpt = torch.load(os.path.join(d, "checkpoint.ckpt"), map_location="cpu", weights_only=False)
        state = ckpt.get("ema_state_dict") or ckpt.get("state_dict") or ckpt
        state = {(k[7:] if k.startswith("module.") else k): v.float() for k, v in state.items()}
        if not any(k.startswith("decoder.") for k in state):
            state = {f"decoder.{k}": v for k, v in state.items()}
        self.vae.load_torch_state_dict({k: v for k, v in state.items() if k.startswith("decoder.")})
        self.timings["vae_load_s"] = time.time() - t0

    # ------------------------------------------------------------ sampling

    def latent_shape(self, seconds: float, width: int, height: int) -> tuple[tuple[int, int, int], int]:
        c = self.config
        frames = int(round(seconds * c.fps * 2))
        t = (frames - 1) // c.vae_stride[0] + 1
        return (t, height // c.vae_stride[1], width // c.vae_stride[2]), int(round(seconds * c.audio_latent_fps))

    def sample(self, text: torch.Tensor, null_text: torch.Tensor, *, seconds: float, width: int, height: int,
               num_inference_steps: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """Preview denoising (`Magi2PreviewSampler.sample`): returns the video latent (1, 48, T, H, W) and the audio
        latent (1, A, 64), fp32 on host."""
        c, model = self.config, self.transformer
        (t_len, h, w), n_audio = self.latent_shape(seconds, width, height)
        gen = torch.Generator().manual_seed(seed)
        latent = torch.randn(1, c.z_dim, t_len, h, w, generator=gen)
        audio = torch.randn(1, n_audio, c.audio_channels, generator=gen)
        seqs = [model.sequence((t_len, h, w), n_audio, x.shape[0]) for x in (text, null_text)]
        text_rows = [model.prepare_text(s, x) for s, x in zip(seqs, (text, null_text))]
        logger.info(f"preview: latent {tuple(latent.shape)}, {seqs[0].n} / {seqs[1].n} tokens (cond / uncond)")

        v_sched, a_sched = flow_unipc_scheduler(c.shift), flow_unipc_scheduler(c.shift)
        v_sched.set_timesteps(num_inference_steps)
        a_sched.set_timesteps(num_inference_steps)
        t0 = time.time()
        for i, t in enumerate(v_sched.timesteps):
            tv = latent[0].permute(1, 2, 3, 0).reshape(-1, c.z_dim)
            ta = audio[0]
            (vc, ac), (vu, au) = (model(s, r, tv, ta, float(t)) for s, r in zip(seqs, text_rows))
            v = vu + c.video_guidance * (vc - vu)
            a = au + c.audio_guidance * (ac - au)
            v = v.reshape(t_len, h, w, c.z_dim).permute(3, 0, 1, 2).unsqueeze(0)
            latent = v_sched.step(v, t, latent, return_dict=False)[0]
            audio = a_sched.step(a.unsqueeze(0), t, audio, return_dict=False)[0]
            logger.info(f"step {i + 1}/{num_inference_steps} t={int(t)}: {(time.time() - t0) / (i + 1):.1f} s/step")
        self.timings["preview_denoise_s"] = time.time() - t0
        self.timings["preview_s_per_step"] = self.timings["preview_denoise_s"] / num_inference_steps
        return latent, audio

    # ------------------------------------------------------------ decode

    def decode_video(self, latent: torch.Tensor) -> np.ndarray:
        """`TurboVAED._sliding_window_decode`: chunks of `step_size` latent frames after a first chunk of
        `first_chunk_size`, each with one overlapping latent frame per side -> uint8 (T', H, W, 3)."""
        t0 = time.time()
        first, step = self.vae_config.get("first_chunk_size", 3), self.vae_config.get("step_size", 5)
        overlap = 4  # one latent frame = temporal_compression_ratio pixel frames
        mean = torch.tensor(LATENT_MEAN).view(1, -1, 1, 1, 1)
        std = torch.tensor(LATENT_STD).view(1, -1, 1, 1, 1)
        z = (latent.float() * std + mean).to(torch.bfloat16).float()
        n = z.shape[2]
        pad = first - n if n < first else (-(n - first)) % step
        if pad:
            z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
        n = z.shape[2]
        if n == first:
            chunks = [self.vae(z, is_first_chunk=True)]
        else:
            chunks = [self.vae(z[:, :, : first + 1], is_first_chunk=True)[:, :, :-overlap]]
            for i in range(first, n, step):
                last = i + step == n
                out = self.vae(z[:, :, i - 1 : (i + step if last else i + step + 1)], is_first_chunk=False)
                chunks.append(out[:, :, overlap:] if last else out[:, :, overlap:-overlap])
        video = torch.cat(chunks, dim=2)
        if pad:
            video = video[:, :, : -pad * 4]
        self.timings["vae_decode_s"] = time.time() - t0
        video = video[0].float().mul(0.5).add(0.5).clamp(0, 1)
        return video.permute(1, 2, 3, 0).mul(255).numpy().astype(np.uint8)

    def load_audio_decoder(self) -> None:
        """Stable Audio Open 1.0's Oobleck decoder on one chip (`audio_decoder.SAAudioFeatureExtractor`)."""
        from safetensors.torch import load_file

        from ...models.audio_vae.oobleck_magi2 import OobleckDecoder

        d = os.path.join(self.checkpoint_dir, "stable-audio-open-1.0")
        with open(os.path.join(d, "model_config.json")) as f:
            full = json.load(f)
        self.audio_sample_rate = full["sample_rate"]
        cfg = full["model"]["pretransform"]["config"]["decoder"]["config"]
        keys = ("out_channels", "channels", "latent_dim", "c_mults", "strides", "final_tanh")
        chip = self.mesh_device.create_submesh(ttnn.MeshShape(1, 1))
        self.mesh_device.quiesce_devices()  # the submesh holds the command queues from here (see encode_prompts)
        self.audio_chip = chip
        self.audio_decoder = OobleckDecoder(mesh_device=chip, **{k: cfg[k] for k in keys if k in cfg})
        prefix = "pretransform.model.decoder."
        state = {k[len(prefix) :]: v.float() for k, v in load_file(os.path.join(d, "model.safetensors")).items()
                 if k.startswith(prefix)}  # fmt: skip
        self.audio_decoder.load_torch_state_dict(state)

    def decode_audio(self, audio_latent: torch.Tensor) -> np.ndarray:
        """(1, A, 64) latent -> float32 (samples, 2) at `audio_sample_rate`, time-stretched by 441 / 512 as
        `inference_engine.decode_audio` does (rescale mean 0, std 1)."""
        from scipy.signal import resample

        t0 = time.time()
        # The DiT and VAE ran on the mesh since the decoder was loaded: hand the command queues back to the chip.
        self.mesh_device.quiesce_devices()
        wave = self.audio_decoder(audio_latent[0].T.unsqueeze(0).float())  # (1, 2, A * 2048)
        audio = wave[0].T.numpy()
        self.audio_chip.quiesce_devices()
        self.timings["audio_decode_s"] = time.time() - t0
        return resample(audio, int(audio.shape[0] * 441 / 512)).astype(np.float32)

    # ------------------------------------------------------------ end to end

    def __call__(self, prompt: str, *, seconds: float = DEFAULT_SECONDS, width: int = DEFAULT_WIDTH,
                 height: int = DEFAULT_HEIGHT,
                 num_inference_steps: int | None = None, seed: int = 42, decode_audio: bool = True) -> dict:  # fmt: skip
        """prompt -> {"video": uint8 (T, H, W, 3) at `fps`, "fps", "video_latent", "audio_latent"[, "audio" float32
        (samples, 2), "audio_sample_rate"]}."""
        steps = num_inference_steps or self.config.num_inference_steps
        text, null_text = self.encode_prompts([prompt, NEGATIVE_PROMPT])
        if self.transformer is None:
            self.load_transformer()
        latent, audio = self.sample(text, null_text, seconds=seconds, width=width, height=height,
                                    num_inference_steps=steps, seed=seed)  # fmt: skip
        if self.vae is None:
            self.load_vae()
        video = self.decode_video(latent)
        result = {"video": video, "fps": self.config.fps, "video_latent": latent, "audio_latent": audio}
        if decode_audio:
            if getattr(self, "audio_decoder", None) is None:
                self.load_audio_decoder()
            result["audio"], result["audio_sample_rate"] = self.decode_audio(audio), self.audio_sample_rate
        return result
