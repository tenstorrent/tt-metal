# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 text-to-video(+audio) pipeline on a Blackhole Galaxy (SandAI-org/MAGI-2-preview @ f68a0f9,
`inference/pipeline/inference_engine.py`).

Prompt -> Qwen3.5-27B `hidden_states[-3]` (1x8 row of the mesh) -> preview DiT on the 4x8 mesh, UniPC (flow, shift 7)
with CFG against the negative prompt (video 5, audio 7) -> TurboVAED sliding-window decode (video) and the Oobleck
decoder (audio). The latents and the sampler stay on the host (fp32), as in the reference; every model call runs on
device. By default the output is the preview resolution (896x512, 12.5 fps); the 1080p refiner stage is opt-in
(`refine=True`: preview latent upsampled to 1920x1088 and 2T-1 latent frames, 5 UniPC steps of the refiner DiT,
TurboVAED decode at 25 fps, as `inference_engine.evaluate_magi2_refiner_with_latent` with configs/magi2_refiner.json).

Checkpoint: the `sand-ai/MAGI-2-preview` directory (`preview/`, `text_encoder/`, `turbo_vae/`,
`stable-audio-open-1.0/`).
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from loguru import logger

import ttnn

from ...models.transformers.magi2.layers_magi2 import MeshLayout
from ...models.transformers.magi2.transformer_magi2 import Magi2PreviewTransformer, PreviewSequencePair
from ...models.vae.vae_turbo_magi2 import TurboVAEDDecoder
from ...parallel.config import ParallelFactor, VaeHWParallelConfig
from ...parallel.manager import CCLManager

# inference_engine.DEFAULT_NEGATIVE_PROMPT (use_negative_prompt is on in configs/magi2_preview.json).
DIAG = os.environ.get("MAGI2_DIAG", "0") == "1"  # per-step health log in sample()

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


@dataclass
class Magi2Config:
    """configs/magi2_preview.json `evaluation_config` values the pipeline uses."""

    fps: float = 12.5
    shift: float = 7.0
    vae_stride: tuple[int, int, int] = (8, 16, 16)
    z_dim: int = 48
    audio_channels: int = 64
    audio_latent_fps: float = 25.0
    # MAGI2_VIDEO_GUIDANCE / MAGI2_AUDIO_GUIDANCE override them (guidance ablation when localizing artifacts)
    video_guidance: float = float(os.environ.get("MAGI2_VIDEO_GUIDANCE", 5.0))
    audio_guidance: float = float(os.environ.get("MAGI2_AUDIO_GUIDANCE", 7.0))
    num_inference_steps: int = 100
    text_skip_layer: int = 2
    text_max_length: int = 7000


@dataclass
class Magi2RefinerConfig:
    """configs/magi2_refiner.json `evaluation_config` values for the refiner stage (entry.py preset "1080p")."""

    width: int = 1920
    height: int = 1088
    vae_stride: tuple[int, int, int] = (4, 16, 16)
    video_guidance: float = 2.0
    noise_value: int = 220  # index into the ZeroSNR DDPM signal levels
    num_inference_steps: int = 5
    shift: float = 5.0


def zero_snr_sigmas(num_timesteps: int = 1000, linear_start: float = 0.00085, linear_end: float = 0.012) -> torch.Tensor:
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


def unipc_linear_coefficients(num_inference_steps: int, shift: float) -> list[list[float]]:
    """a57: the flow UniPC step (flow_unipc_scheduler + set_flow_timesteps) is linear in its tensors, with
    coefficients that depend only on the schedule. Runs the same scheduler on coefficient vectors (float64, one basis
    entry for the initial sample and one per step's model output) and returns, per step i, the coefficients
    (a, b, c, d) with  x_{i+1} = a * x_i + b * m_i + c * x_{i-1} + d * m_{i-1}  (x the sample passed to step i, m the
    model output, the corrector reaches back to step i - 2: HISTORY steps kept). Checked exact to 1e-9 relative."""
    sched = flow_unipc_scheduler(shift)
    set_flow_timesteps(sched, num_inference_steps, shift)
    nb = num_inference_steps + 1
    x = torch.zeros(1, nb, dtype=torch.float64)
    x[0, 0] = 1.0
    hist = []  # [(x_j, m_j)] newest first
    out = []
    for i, t in enumerate(sched.timesteps):
        m = torch.zeros(1, nb, dtype=torch.float64)
        m[0, i + 1] = 1.0
        new = sched.step(m, t, x, return_dict=False)[0].to(torch.float64).reshape(-1, 1)
        hist = [(x, m)] + hist[: UNIPC_HISTORY - 1]
        vecs = [v for pair in hist for v in pair]
        a = torch.stack([v.reshape(-1) for v in vecs], 1)
        coef = torch.linalg.lstsq(a, new).solution
        resid = float((a @ coef - new).abs().max())
        assert resid <= 1e-9 * max(1.0, float(new.abs().max())), (i, resid)
        out.append([float(v) for v in coef.reshape(-1)])
        x = new.reshape(1, -1)
    return out


UNIPC_HISTORY = 3  # steps of (sample, model output) the device update combines


class DeviceDenoiseState:
    """a57 (MAGI2_DEVICE_LATENTS=1): the preview's denoising state on device. The video + audio latents as one
    replicated fp32 [1, 1, P, 64] tensor in the first CFG sequence's row order (video tokens raster, then audio; zeros
    on the text / pad rows and on video columns 48-63), P the first sequence's padded length. Per step: the input rows
    of each sequence by a local mesh_partition over SP (no upload), the PostAdapter output's two sequences all-gathered
    over SP into the same row order, the CFG combine (per-row guidance) and the UniPC update (unipc_linear_coefficients)
    in fp32 on device. Only the final latents are read back."""

    def __init__(self, model, pair: PreviewSequencePair, latent: torch.Tensor, audio: torch.Tensor,
                 video_guidance: float, audio_guidance: float, coefs: list[list[float]]):  # fmt: skip
        lay = model.layout
        self.model, self.pair, self.lay, self.coefs = model, pair, lay, coefs
        s0, s1 = pair.seqs
        self.nv, self.na, self.z = s0.n_video, s0.n_audio, latent.shape[1]
        self.p0, self.p1 = s0.padded, s1.padded
        self.r0, self.r1 = pair.local
        self.c = model.pre_adapter.channels[0]
        assert self.c == model.post_adapter.out_dim == 64, (self.c, model.post_adapter.out_dim)
        host = torch.zeros(self.p0, self.c)
        host[: self.nv, : self.z] = latent[0].permute(1, 2, 3, 0).reshape(-1, self.z)
        host[self.nv : self.nv + self.na, : audio.shape[-1]] = audio[0]
        self.x = lay.replicated(host.view(1, 1, self.p0, self.c))
        g = torch.zeros(1, 1, self.p0, self.c)
        g[..., : self.nv, :] = video_guidance
        g[..., self.nv :, :] = audio_guidance
        self.g = lay.replicated(g)
        self.pad = lay.replicated(torch.zeros(1, 1, abs(self.p1 - self.p0), self.c)) if self.p1 != self.p0 else None
        self.hist = []  # [(x_j, m_j)] newest first, device tensors

    def _resize(self, x: ttnn.Tensor, p_from: int, p_to: int) -> ttnn.Tensor:
        if p_to == p_from:
            return x
        if p_to < p_from:
            return ttnn.slice(x, [0, 0, 0, 0], [1, 1, p_to, self.c])
        return ttnn.concat([x, self.pad], dim=2)

    def step(self, i: int, text_rows: ttnn.Tensor, t: float) -> None:
        lay, sp_axis = self.lay, self.lay.sp_axis
        x1 = self._resize(self.x, self.p0, self.p1)
        parts = [ttnn.mesh_partition(self.x, 2, cluster_axis=sp_axis), ttnn.mesh_partition(x1, 2, cluster_axis=sp_axis)]
        rows = ttnn.concat(parts, dim=2)
        for p in parts:
            ttnn.deallocate(p)
        if x1 is not self.x:
            ttnn.deallocate(x1)
        out = self.model.forward_cfg_device(self.pair, text_rows, rows, t)
        ttnn.deallocate(rows)
        from ...models.transformers.magi2 import layers_magi2 as lm

        o = [ttnn.slice(out, [0, 0, 0, 0], [1, 1, self.r0, self.c]),
             ttnn.slice(out, [0, 0, self.r0, 0], [1, 1, self.r0 + self.r1, self.c])]  # fmt: skip
        ttnn.deallocate(out)
        cond = lm.all_gather(lay.ccl_manager, o[0], dim=2, mesh_axis=sp_axis)
        unc_full = lm.all_gather(lay.ccl_manager, o[1], dim=2, mesh_axis=sp_axis)
        for p in o:
            ttnn.deallocate(p)
        unc = self._resize(unc_full, self.p1, self.p0)
        # host: v = vu + g * (vc - vu), fp32
        diff = ttnn.subtract(cond, unc, dtype=ttnn.float32)
        m = ttnn.add(unc, ttnn.multiply(diff, self.g, dtype=ttnn.float32), dtype=ttnn.float32)
        for tt in {id(cond): cond, id(unc): unc, id(unc_full): unc_full, id(diff): diff}.values():
            ttnn.deallocate(tt)
        self.hist = [(self.x, m)] + self.hist
        for old in self.hist[UNIPC_HISTORY:]:
            for tt in old:
                ttnn.deallocate(tt)
        self.hist = self.hist[:UNIPC_HISTORY]
        new = None
        for coef, tt in zip(self.coefs[i], [v for pair in self.hist for v in pair]):
            if coef == 0.0:
                continue
            term = ttnn.multiply(tt, coef, dtype=ttnn.float32)
            new = term if new is None else ttnn.add(new, term, dtype=ttnn.float32)
        self.x = new

    def result(self, latent_shape) -> tuple[torch.Tensor, torch.Tensor]:
        host = ttnn.to_torch(ttnn.get_device_tensors(self.x)[0]).float().reshape(self.p0, self.c)
        t_len, h, w = latent_shape
        v = host[: self.nv, : self.z].reshape(t_len, h, w, self.z).permute(3, 0, 1, 2).unsqueeze(0).contiguous()
        a = host[self.nv : self.nv + self.na].unsqueeze(0).contiguous()
        for tt in [self.x, self.g, self.pad] + [v for pair in self.hist for v in pair]:
            if tt is not None:
                ttnn.deallocate(tt)
        self.hist = []
        return v, a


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
        self.refiner = None  # opt-in 1088x1920 stage (load_refiner / refine)
        self.refiner_config = Magi2RefinerConfig()
        self.timings: dict[str, float] = {}
        # CFG cond and uncond in one transformer pass (rows of both on every device; attention per sequence).
        self.batch_cfg = os.environ.get("MAGI2_BATCH_CFG", "1") == "1"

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

    def encode_prompts(self, prompts: list[str], *, warm_runs: int = 0) -> list[torch.Tensor]:
        """Each prompt -> [T, 5120] bf16 (`hidden_states[-3]` of Qwen3.5-27B). `warm_runs`: encode the prompts that
        many more times and record the fastest as `text_encode_warm_s` (timing tests)."""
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
        for _ in range(warm_runs):
            t0 = time.time()
            warm = [encoder.encode(i)[0].to(torch.bfloat16) for i in ids]
            dt = time.time() - t0
            self.timings["text_encode_warm_s"] = min(dt, self.timings.get("text_encode_warm_s", dt))
            self.timings["text_warm_max_abs_diff"] = max(float((a.float() - b.float()).abs().max()) for a, b in zip(out, warm))
        self.text_tokens = [int(i.shape[1]) for i in ids]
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
        # Trace the 40 layers when the MoE plans allow (CFG in one pass: one sequence shape per step).
        self.transformer.trace = self.batch_cfg and os.environ.get("MAGI2_TRACE", "0") == "1"
        self.transformer.speculate = os.environ.get("MAGI2_SPECULATE", "0") == "1"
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
        if os.environ.get("MAGI2_LOW_PRECISION", "0") == "1":  # the lossy configuration (lossless is the default)
            self.transformer.set_low_precision(**self.transformer.low_precision_env())
        # the expert kernel's weights made now (one sync), not on each MoE layer's first call in the first step
        t0 = time.time()
        layers = self.transformer.prepare_expert_weights()
        if layers:
            logger.info(f"expert kernel weights of {layers} MoE layers made in {time.time() - t0:.1f} s")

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
        if self.batch_cfg:  # (a50: the pair's padding may depend on both sequences, cfg_sequences)
            seqs = model.cfg_sequences((t_len, h, w), n_audio, [x.shape[0] for x in (text, null_text)])
        else:
            seqs = [model.sequence((t_len, h, w), n_audio, x.shape[0]) for x in (text, null_text)]
        text_rows = [model.prepare_text(s, x) for s, x in zip(seqs, (text, null_text))]
        if self.batch_cfg:
            pair = PreviewSequencePair(*seqs)
            pair_rows = model.pair_text_rows(text_rows)
        logger.info(f"preview: latent {tuple(latent.shape)}, {seqs[0].n} / {seqs[1].n} tokens (cond / uncond), "
                    f"CFG {'in one pass' if self.batch_cfg else 'as two passes'}")  # fmt: skip

        v_sched, a_sched = flow_unipc_scheduler(c.shift), flow_unipc_scheduler(c.shift)
        set_flow_timesteps(v_sched, num_inference_steps, c.shift)
        set_flow_timesteps(a_sched, num_inference_steps, c.shift)
        # a57 MAGI2_DEVICE_LATENTS (1 = on; default off since session 24): latents, CFG combine and UniPC update on
        # device (CFG in one pass, untraced). 10 s clip at 160 W ~40 ms per step faster (255144), but at 10 s its output
        # differs run to run and some runs break (gray or corrupt frames, lossless and LP alike: stage 4 session 24,
        # a71 257731 / 257771 / 257623 / 257685); the host loop is deterministic across nodes (257740 / 257754).
        on_device = (self.batch_cfg and not model.trace and not DIAG
                     and os.environ.get("MAGI2_DEVICE_LATENTS", "0") == "1")  # fmt: skip
        self.step_times = []
        t0 = time.time()
        if on_device:
            state = DeviceDenoiseState(model, pair, latent, audio, c.video_guidance, c.audio_guidance,
                                       unipc_linear_coefficients(num_inference_steps, c.shift))  # fmt: skip
            for i, t in enumerate(v_sched.timesteps):
                state.step(i, pair_rows, float(t))
                if DIAG or os.environ.get("MAGI2_STEP_SYNC", "0") == "1":
                    ttnn.synchronize_device(self.mesh_device)
                self.step_times.append(time.time() - t0)
                logger.info(f"step {i + 1}/{num_inference_steps} t={int(t)}: {(time.time() - t0) / (i + 1):.1f} s/step (device latents)")
            latent, audio = state.result((t_len, h, w))
            self.step_times.append(time.time() - t0)
            self.timings["preview_denoise_s"] = time.time() - t0
            self.timings["preview_s_per_step"] = self.timings["preview_denoise_s"] / num_inference_steps
            return latent, audio
        for i, t in enumerate(v_sched.timesteps):
            tv = latent[0].permute(1, 2, 3, 0).reshape(-1, c.z_dim)
            ta = audio[0]
            if self.batch_cfg:
                (vc, ac), (vu, au) = model.forward_cfg(pair, pair_rows, tv, ta, float(t))
            else:
                (vc, ac), (vu, au) = (model(s, r, tv, ta, float(t)) for s, r in zip(seqs, text_rows))
            v = vu + c.video_guidance * (vc - vu)
            a = au + c.audio_guidance * (ac - au)
            v = v.reshape(t_len, h, w, c.z_dim).permute(3, 0, 1, 2).unsqueeze(0)
            latent = v_sched.step(v, t, latent, return_dict=False)[0]
            audio = a_sched.step(a.unsqueeze(0), t, audio, return_dict=False)[0]
            if DIAG:  # per-step health: non-finite values, magnitudes, MoE routed pairs (top-6 -> ~6 per token)
                moes = [m for m in (getattr(l.mlp, "moe_mlp", None) for l in model.block.layers) if m is not None]
                pairs = [m.stats[-1][3] for m in moes if m.stats][:: max(1, len(moes) // 6)]
                logger.info(f"diag step {i + 1}: nonfinite vc/vu/latent {int((~vc.isfinite()).sum())}/"
                            f"{int((~vu.isfinite()).sum())}/{int((~latent.isfinite()).sum())}, std vc {vc.float().std():.3f} "
                            f"vu {vu.float().std():.3f} latent {latent.std():.3f} absmax {latent.abs().max():.2f}, "
                            f"MoE pairs (every 6th layer) {pairs}")  # fmt: skip
                from models.tt_dit.models.transformers.magi2 import transformer_magi2 as _tm  # a30's NANWATCH

                if i < 3:
                    _tm.nanwatch_report(f"step {i + 1}")
                    _tm.canary_report(f"step {i + 1}")
                else:
                    _tm.NAN_WATCH["on"] = False
                    _tm.NAN_WATCH["items"] = []
                    _tm.CANARY["on"] = False
            self.step_times.append(time.time() - t0)
            logger.info(f"step {i + 1}/{num_inference_steps} t={int(t)}: {(time.time() - t0) / (i + 1):.1f} s/step")
        model.release_trace()
        self.timings["preview_denoise_s"] = time.time() - t0
        self.timings["preview_s_per_step"] = self.timings["preview_denoise_s"] / num_inference_steps
        return latent, audio

    # ------------------------------------------------------------ refiner (opt-in)

    def load_refiner(self, cache_dir: str | None = None) -> None:
        """The refiner DiT from `cache_dir` (Magi2RefinerTransformer.save_cache) when complete, else from
        `<checkpoint>/refiner` (writing the cache when `cache_dir` is given)."""
        from ...models.transformers.magi2.transformer_magi2_refiner import Magi2RefinerTransformer

        t0 = time.time()
        self.refiner = Magi2RefinerTransformer(self.layout)
        cached = cache_dir is not None and Magi2RefinerTransformer.cache_exists(cache_dir)
        if cached:
            self.refiner.load_cache(cache_dir)
        else:
            self.refiner.load_checkpoint(os.path.join(self.checkpoint_dir, "refiner"))
        self.timings["refiner_load_s"] = time.time() - t0
        logger.info(f"refiner DiT loaded in {self.timings['refiner_load_s']:.0f} s ({'cache' if cached else 'checkpoint'})")
        if cache_dir is not None and not cached:
            t0 = time.time()
            self.refiner.save_cache(cache_dir)
            logger.info(f"refiner DiT cache written to {cache_dir} in {time.time() - t0:.0f} s")
        if os.environ.get("MAGI2_LOW_PRECISION", "0") == "1":  # the lossy configuration (a45; lossless default)
            self.refiner.set_low_precision(**self.refiner.low_precision_env())

    def refiner_latent_shape(self, preview_t: int) -> tuple[int, int, int]:
        rc = self.refiner_config
        return 2 * preview_t - 1, rc.height // rc.vae_stride[1], rc.width // rc.vae_stride[2]

    def refine(self, latent: torch.Tensor, text: torch.Tensor, null_text: torch.Tensor, *, seed: int,
               num_inference_steps: int | None = None) -> torch.Tensor:  # fmt: skip
        """`Magi2InferenceEngine.evaluate_magi2_refiner_with_latent` with the shipped config: the preview latent
        (1, 48, T, h, w) upsampled trilinearly (align_corners) to (2T - 1, 68, 120), noised to the ZeroSNR level at
        index 220, then 5 UniPC steps (shift 5) with CFG 2 against the negative prompt; no audio tokens (audio noise
        scale -1). Returns the refined latent (1, 48, 2T - 1, 68, 120), fp32 on host."""
        rc, model = self.refiner_config, self.refiner
        steps = num_inference_steps or rc.num_inference_steps
        thw = self.refiner_latent_shape(latent.shape[2])
        x = torch.nn.functional.interpolate(latent.float(), size=thw, mode="trilinear", align_corners=True)
        if rc.noise_value != 0:
            gen = torch.Generator().manual_seed(seed + 1)
            sigma = zero_snr_sigmas()[rc.noise_value]
            x = x * sigma + torch.randn(x.shape, generator=gen) * (1 - sigma**2) ** 0.5
        seqs = [model.sequence(thw, t.shape[0]) for t in (text, null_text)]
        text_rows = [model.prepare_text(s, t) for s, t in zip(seqs, (text, null_text))]
        logger.info(f"refiner: latent {tuple(x.shape)}, {seqs[0].n} / {seqs[1].n} tokens, "
                    f"{seqs[0].rows.rows_per_shard} rows per device")  # fmt: skip
        sched = flow_unipc_scheduler(rc.shift)
        set_flow_timesteps(sched, steps, rc.shift)
        z = self.config.z_dim
        t0 = time.time()
        for i, t in enumerate(sched.timesteps):
            tokens = x[0].permute(1, 2, 3, 0).reshape(-1, z)
            vc, vu = (model(s, r, tokens) for s, r in zip(seqs, text_rows))
            v = vu + rc.video_guidance * (vc - vu)
            v = v.reshape(*thw, z).permute(3, 0, 1, 2).unsqueeze(0)
            x = sched.step(v, t, x, return_dict=False)[0]
            logger.info(f"refiner step {i + 1}/{steps} t={int(t)}: {(time.time() - t0) / (i + 1):.1f} s/step")
        self.timings["refiner_denoise_s"] = time.time() - t0
        self.timings["refiner_s_per_step"] = self.timings["refiner_denoise_s"] / steps
        return x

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
        if os.environ.get("MAGI2_VAE_FAST_POST", "1") == "1":
            return self._decode_video_fast(z, n, first, step, overlap, pad, t0)
        if n == first:
            chunks = [self.vae(z, is_first_chunk=True)]
        else:
            chunks = [self.vae(z[:, :, : first + 1], is_first_chunk=True)[:, :, :-overlap]]
            for i in range(first, n, step):
                last = i + step == n
                out = self.vae(z[:, :, i - 1 : (i + step if last else i + step + 1)], is_first_chunk=False)
                chunks.append(out[:, :, overlap:] if last else out[:, :, overlap:-overlap])
        t1 = time.time()
        video = torch.cat(chunks, dim=2)
        if pad:
            video = video[:, :, : -pad * 4]
        video = video[0].float().mul(0.5).add(0.5).clamp(0, 1)
        video = video.permute(1, 2, 3, 0).mul(255).numpy().astype(np.uint8)
        self.timings["vae_post_s"] = time.time() - t1
        self.timings["vae_decode_s"] = time.time() - t0
        return video

    def _decode_video_fast(self, z, n, first, step, overlap, pad, t0) -> np.ndarray:
        """decode_video with MAGI2_VAE_FAST_POST=1: the same decoder calls, each chunk's raw bf16 output turned into
        its uint8 frames (frames_uint8, same arithmetic: bit-identical) on a host thread while the next chunk
        decodes, written into one preallocated array (no float32 copies of the whole clip)."""
        from concurrent.futures import ThreadPoolExecutor

        from ...models.vae.vae_turbo_magi2 import frames_uint8

        calls = []  # (latent slice, first chunk, kept output frames lo, hi relative to the chunk output)
        if n == first:
            calls.append((z, True, 0, 4 * n - 3))
        else:
            calls.append((z[:, :, : first + 1], True, 0, 4 * (first + 1) - 3 - overlap))
            for i in range(first, n, step):
                last = i + step == n
                zc = z[:, :, i - 1 : (i + step if last else i + step + 1)]
                calls.append((zc, False, overlap, 4 * zc.shape[2] - (0 if last else overlap)))
        total = sum(hi - lo for _, _, lo, hi in calls)
        p = self.vae.patch_size
        h, w = z.shape[3] * 8 * p, z.shape[4] * 8 * p
        video = torch.empty(total, h, w, self.vae.out_channels, dtype=torch.uint8)
        post_wait, off, futures = 0.0, 0, []
        # MAGI2_VAE_POST_SPLIT: each chunk's uint8 conversion split into that many frame groups on a second pool
        # (the host side can bound the pipelined decode once the device is fast)
        split = int(os.environ.get("MAGI2_VAE_POST_SPLIT", "8"))  # 3.6 -> 3.1 s wall, identical (254363, functional)
        frame_pool = ThreadPoolExecutor(max_workers=max(1, split)) if split > 1 else None
        with ThreadPoolExecutor(max_workers=2) as pool:
            trim = os.environ.get("MAGI2_VAE_TRIM_OUT", "1") == "1"  # download only the kept frames
            # MAGI2_VAE_PIPELINE=1: non-blocking reads; chunk i's download finishes on a host thread while chunk
            # i + 1 is dispatched (kept frames only, row pages)
            pipelined = os.environ.get("MAGI2_VAE_PIPELINE", "1") == "1"  # 7.1 -> 3.5 s, identical (job 254104)
            finishes = []

            def post(finish, out):
                if getattr(finish, "u8", False):  # MAGI2_VAE_DEVICE_U8: uint8 shards, copied into place
                    finish.into(out, frame_pool)
                    return
                y = finish()
                if frame_pool is None:
                    frames_uint8(y, out, p)
                    return
                n = y.shape[1]
                bounds = [round(i * n / split) for i in range(split + 1)]
                parts = [frame_pool.submit(frames_uint8, y[:, a:b], out[a:b], p)
                         for a, b in zip(bounds, bounds[1:]) if b > a]  # fmt: skip
                for f in parts:
                    f.result()

            for zc, is_first, lo, hi in calls:
                if pipelined:
                    finish = self.vae.start_async(zc, is_first_chunk=is_first, keep=(lo, hi))
                    finishes.append(finish)
                    futures.append(pool.submit(post, finish, video[off : off + hi - lo]))
                    off += hi - lo
                    continue
                if trim:
                    y = self.vae(zc, is_first_chunk=is_first, raw=True, keep=(lo, hi))
                else:
                    y = self.vae(zc, is_first_chunk=is_first, raw=True)[:, lo:hi]
                futures.append(pool.submit(frames_uint8, y, video[off : off + hi - lo], p))
                off += hi - lo
            t1 = time.time()
            self.timings["vae_dispatch_s"] = t1 - t0
            if os.environ.get("MAGI2_VAE_SYNC_TIME") == "1":  # when the device finishes (vs the host post)
                ttnn.synchronize_device(self.mesh_device)
                self.timings["vae_device_done_s"] = time.time() - t0
            for f in futures:
                f.result()
            post_wait = time.time() - t1
        if frame_pool is not None:
            frame_pool.shutdown()
        if pad:
            video = video[: -pad * 4]
        self.timings["vae_post_s"] = post_wait
        self.timings["vae_decode_s"] = time.time() - t0
        return video.numpy()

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
        # MAGI2_AUDIO_CHUNKED (default 1): on the whole mesh, the clip split over the devices in overlapping time
        # windows (OobleckDecoder.forward_chunked, bit-identical, 18.9 -> 3.0 s at 10 s, job 253894); 0: one chip.
        self.audio_chunked = os.environ.get("MAGI2_AUDIO_CHUNKED", "1") == "1"
        if self.audio_chunked:
            chip = self.mesh_device
        else:
            chip = self.mesh_device.create_submesh(ttnn.MeshShape(1, 1))
            self.mesh_device.quiesce_devices()  # the submesh holds the command queues from here (see encode_prompts)
        self.audio_chip = chip
        # fp32 convs with the hi/lo operand split (lossless default); the low-precision configuration drops the split
        # (MAGI2_AUDIO_SPLIT overrides: kernel | off)
        lp = os.environ.get("MAGI2_LOW_PRECISION", "0") == "1"
        split = os.environ.get("MAGI2_AUDIO_SPLIT", "off" if lp else "kernel")
        self.audio_decoder = OobleckDecoder(mesh_device=chip, split_mode=split, **{k: cfg[k] for k in keys if k in cfg})
        prefix = "pretransform.model.decoder."
        state = {k[len(prefix) :]: v.float() for k, v in load_file(os.path.join(d, "model.safetensors")).items()
                 if k.startswith(prefix)}  # fmt: skip
        self.audio_decoder.load_torch_state_dict(state)

    def decode_audio(self, audio_latent: torch.Tensor) -> np.ndarray:
        """(1, A, 64) latent -> float32 (samples, 2) at `audio_sample_rate`, time-stretched by 441 / 512 as
        `inference_engine.decode_audio` does (rescale mean 0, std 1)."""
        from scipy.signal import resample

        t0 = time.time()
        lat = audio_latent[0].T.unsqueeze(0).float()
        if getattr(self, "audio_chunked", False):
            halo = int(os.environ.get("MAGI2_AUDIO_HALO", 10))  # 10 and 16 both bit-identical (job 254104)
            wave = self.audio_decoder.forward_chunked(lat, halo=halo)  # (1, 2, A * 2048)
        else:
            wave = self.audio_decoder(lat)
        audio = wave[0].T.numpy()
        if not getattr(self, "audio_chunked", False):
            self.audio_chip.quiesce_devices()
        self.timings["audio_decode_s"] = time.time() - t0
        t0 = time.time()
        audio = resample(audio, int(audio.shape[0] * 441 / 512)).astype(np.float32)
        self.timings["audio_resample_s"] = time.time() - t0
        return audio

    # ------------------------------------------------------------ end to end

    def __call__(self, prompt: str, *, seconds: float = 10.0, width: int = 896, height: int = 512,
                 num_inference_steps: int | None = None, seed: int = 42, decode_audio: bool = True,
                 refine: bool = False) -> dict:  # fmt: skip
        """prompt -> {"video": uint8 (T, H, W, 3) at `fps`, "fps", "video_latent", "audio_latent"[, "audio" float32
        (samples, 2), "audio_sample_rate"]}. `refine`: run the 1088x1920 refiner on the preview latent (opt-in; the
        output is then 1920x1088 at twice the frame rate, `preview_latent` holds the preview's)."""
        steps = num_inference_steps or self.config.num_inference_steps
        text, null_text = self.encode_prompts([prompt, NEGATIVE_PROMPT])
        if self.transformer is None:
            self.load_transformer()
        latent, audio = self.sample(text, null_text, seconds=seconds, width=width, height=height,
                                    num_inference_steps=steps, seed=seed)  # fmt: skip
        fps, preview_latent = self.config.fps, None
        if refine:
            self.transformer.deallocate_weights()
            if self.refiner is None:
                self.load_refiner()
            preview_latent, latent = latent, self.refine(latent, text, null_text, seed=seed)
            fps = 2 * self.config.fps
        if self.vae is None:
            self.load_vae()
        video = self.decode_video(latent)
        result = {"video": video, "fps": fps, "video_latent": latent, "audio_latent": audio}
        if preview_latent is not None:
            result["preview_latent"] = preview_latent
        if decode_audio:
            if getattr(self, "audio_decoder", None) is None:
                self.load_audio_decoder()
            result["audio"], result["audio_sample_rate"] = self.decode_audio(audio), self.audio_sample_rate
        return result
