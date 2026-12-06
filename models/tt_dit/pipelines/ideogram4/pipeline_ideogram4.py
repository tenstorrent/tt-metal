# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ideogram 4.0 text-to-image inference pipeline.

Faithful port of the reference ``pipeline_ideogram4.py`` orchestration, composing
the already-verified tt_dit components:
  * text encoder  — encoders.qwen3vl.Qwen3VlTextEncoder (13-layer tap)
  * denoiser      — models.transformers.transformer_ideogram4.Ideogram4Transformer
                    (a conditional and an unconditional instance — asymmetric CFG)
  * VAE decoder   — models.vae.vae_ideogram4.Ideogram4VAEDecoder
  * sampler       — pipelines.ideogram4.sampler.Ideogram4Sampler

The sequence packing, the per-step CFG blend (v = gw*v_cond + (1-gw)*v_uncond),
the Euler update and the decode (per-channel latent denorm -> 2x2 unpatch -> VAE)
mirror the reference exactly. The encoder's features never leave the device: the
conditional net's text projection runs once per prompt, on the text slots only,
and its rows are gathered into the sequence. The image latent is sharded on
sequence for SP and the wrapper is per-token, so the denoise loop is SP/TP-ready.
"""

from __future__ import annotations

import os

import torch

import ttnn

from ...models.vae.vae_ideogram4 import Ideogram4VAEDecoder
from ...reference.ideogram4.latent_norm import get_latent_norm
from ...utils import tensor
from ...utils.padding import get_padded_vision_seq_len
from ...utils.tensor import bf16_tensor
from ...utils.tracing import Tracer
from .sampler import PRESETS, Ideogram4Sampler


def unpatchify_latent(z: torch.Tensor, *, grid_h: int, grid_w: int, patch: int) -> torch.Tensor:
    """[B, grid_h*grid_w, patch*patch*ae_ch] -> [B, ae_ch, grid_h*patch, grid_w*patch] (NCHW).

    Matches the reference Ideogram4Pipeline._decode unpatch.
    """
    b = z.shape[0]
    ae_channels = z.shape[-1] // (patch * patch)
    z = z.view(b, grid_h, grid_w, patch, patch, ae_channels)
    z = z.permute(0, 5, 1, 3, 2, 4).contiguous()
    return z.view(b, ae_channels, grid_h * patch, grid_w * patch)


def interleave_layer_taps(taps: list[torch.Tensor]) -> torch.Tensor:
    """Assemble the L Qwen3-VL per-layer taps (each ``[B, n, D]``) into ``[B, n, D*L]`` in
    FEATURE-MAJOR order: ``out[..., f*L + l] = taps[l][..., f]`` (each feature's L layer-values
    contiguous). This is the vendor Ideogram 4.0 layout the ``llm_cond_proj``/``llm_cond_norm``
    weights were trained for -- confirmed by coherent, prompt-accurate generation with the real
    fp8 checkpoint (a layer-major ``l*D + f`` order scrambles the trained projection into noise).
    Kept as a standalone helper so a host unit test can lock the order against regression.
    """
    b, n = taps[0].shape[0], taps[0].shape[1]
    return torch.stack(taps, dim=0).permute(1, 2, 3, 0).reshape(b, n, -1)


def interleave_layer_taps_device(taps: list[ttnn.Tensor]) -> ttnn.Tensor:
    """``interleave_layer_taps`` on device, for batch 1: the L taps (each ``[1, n, D]``) -> ``[1, n, D*L]``."""
    n, d = taps[0].shape[1], taps[0].shape[2]
    return ttnn.reshape(ttnn.stack(taps, dim=-1), (1, n, d * len(taps)))


class Ideogram4DecodeStage:
    """The pipeline's decode tail: per-channel latent denorm -> 2x2 unpatch -> VAE decode.

    Split out because it is the pipeline-specific NEW device computation (the denoise
    loop reuses the verified sampler + transformer, the encode reuses the verified
    Qwen3-VL encoder). ``latent_shift``/``latent_scale`` are the per-channel
    (128 = 32 ae-channels x 2x2 patch) constants from the reference latent_norm.
    """

    def __init__(self, vae_decoder: Ideogram4VAEDecoder, *, mesh_device: ttnn.MeshDevice, patch: int = 2) -> None:
        self.vae_decoder = vae_decoder
        self.mesh_device = mesh_device
        self.patch = patch
        shift, scale = get_latent_norm()  # each [128]
        self.latent_shift = bf16_tensor(shift.view(1, 1, -1), device=mesh_device)
        self.latent_scale = bf16_tensor(scale.view(1, 1, -1), device=mesh_device)

    def decode(self, z: ttnn.Tensor, *, grid_h: int, grid_w: int) -> torch.Tensor:
        """z: [B, grid_h*grid_w, 128] denoised latent (device). Returns [B,3,H,W] in [-1,1] (torch)."""
        z = z * self.latent_scale + self.latent_shift  # per-channel denorm (device)

        z_torch = tensor.to_torch(z, mesh_axes=[None, None, None])
        z_nchw = unpatchify_latent(z_torch, grid_h=grid_h, grid_w=grid_w, patch=self.patch)

        # Feed replicated NHWC: post_quant_conv is replicated; the decoder conv_in shards
        # channels via out_mesh_axis. Works for TP=1 and TP>1. Output is replicated
        # (VAEDecoder vae_all_gathers before conv_out), so take device 0's tensor.
        tt_z = bf16_tensor(z_nchw.permute(0, 2, 3, 1), device=self.mesh_device)  # NCHW -> NHWC, replicated
        decoded = self.vae_decoder(tt_z)
        return ttnn.to_torch(ttnn.get_device_tensors(decoded)[0]).permute(0, 3, 1, 2)  # NHWC -> NCHW


def cfg_blend(v_cond: ttnn.Tensor, v_uncond: ttnn.Tensor, guidance_weight) -> ttnn.Tensor:
    """Asymmetric-CFG velocity blend v = gw*v_cond + (1-gw)*v_uncond, via ttnn.lerp
    (matches pipelines/cfg.py and Wan2.2). guidance_weight is a float or 1-element tensor."""
    return ttnn.lerp(v_uncond, v_cond, guidance_weight)


__all__ = [
    "Ideogram4DecodeStage",
    "Ideogram4Sampler",
    "cfg_blend",
    "interleave_layer_taps",
    "interleave_layer_taps_device",
    "unpatchify_latent",
]


# =============================================================================
# Full pipeline class. Follows the tt_dit pipeline mold (PipelineAPIMixin +
# Ideogram4PipelineConfig + create_pipeline), like the Flux1/QwenImage pipelines.
#
# CFG is run SEQUENTIALLY on the full submesh (cfg-parallel factor 1): the
# conditional pass (text+image) and unconditional pass (image-only) are distinct
# distilled nets, so giving each pass the whole mesh beats splitting it. Everything
# is device-resident (encoder + cond + uncond transformers + VAE); no dynamic offload.
# =============================================================================

import gc as _gc
import hashlib
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass

import transformers as _tf
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL as _AutoencoderKL
from huggingface_hub import snapshot_download
from loguru import logger as _dq_log
from PIL import Image
from safetensors.torch import load_file as _load_file
from safetensors.torch import save_file as _save_file

from ...encoders.qwen3vl.model_qwen3vl import Qwen3VlTextEncoder, create_rope_tensors
from ...models.transformers.transformer_ideogram4 import Ideogram4Transformer, rope_halfsplit_to_interleaved
from ...parallel.config import DiTParallelConfig, EncoderParallelConfig, VAEParallelConfig
from ...parallel.manager import CCLManager
from ...reference.ideogram4 import modeling_ideogram4
from ...reference.ideogram4.constants import IMAGE_POSITION_OFFSET, QWEN3_VL_ACTIVATION_LAYERS
from ...reference.ideogram4.dequant import dequant_fp8_state_dict
from ..cfg import create_submeshes
from ..events import DenoiseStep, PipelineEventCallback, SectionEnd, SectionStart, null_callback
from ..pipeline_api import PipelineAPIMixin
from . import policy

# Opt-out switch for the bf16 dequant cache (default on). Dequantizing the fp8
# checkpoints (encoder + 2 transformers) dominates pipeline build time; caching the
# bf16 result makes subsequent builds skip both the fp8 load and the dequant. Set
# IDEOGRAM4_DEQUANT_CACHE=0 to force a fresh dequant.
_DEQUANT_CACHE = os.environ.get("IDEOGRAM4_DEQUANT_CACHE", "1") != "0"


def _dequant_cache_path(path: str) -> str:
    """Where the bf16 copy of ``path`` is cached: under TT_DIT_CACHE_DIR (default ~/.cache/tt-dit),
    never beside the source, which may be a shared or read-only HuggingFace cache. Keyed by the
    source's resolved path, so files with the same name in different checkpoints do not collide."""
    root = os.environ.get("TT_DIT_CACHE_DIR") or os.path.expanduser("~/.cache/tt-dit")
    source = os.path.realpath(path)
    digest = hashlib.sha256(source.encode()).hexdigest()[:16]
    return os.path.join(root, "ideogram4", "dequant", f"{digest}-{os.path.basename(source)}")


def _dq(path):
    """Load + dequantize an fp8 checkpoint to bf16, caching the bf16 result on disk.

    The cache file (see ``_dequant_cache_path``) is validated against the source's size+mtime
    (stamped into the safetensors metadata), so it is transparently rebuilt if the source
    weights change. Cache write failures fall back to in-memory dequant without erroring.
    """
    if not _DEQUANT_CACHE:
        return dequant_fp8_state_dict(_load_file(path))

    cache_path = _dequant_cache_path(path)
    try:
        st = os.stat(path)
        stamp = f"{st.st_size}:{int(st.st_mtime)}"
    except OSError:
        return dequant_fp8_state_dict(_load_file(path))

    if os.path.exists(cache_path):
        try:
            with __import__("safetensors").safe_open(cache_path, framework="pt") as f:
                meta = f.metadata() or {}
            if meta.get("src_stamp") == stamp:
                _dq_log.info(f"dequant cache HIT: {cache_path}")
                return _load_file(cache_path)
            _dq_log.info(f"dequant cache STALE (src changed), rebuilding: {cache_path}")
        except Exception as e:  # noqa: BLE001 - corrupt/old cache -> rebuild
            _dq_log.warning(f"dequant cache unreadable ({e}); rebuilding: {cache_path}")

    sd = dequant_fp8_state_dict(_load_file(path))
    try:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        tmp = cache_path + ".tmp"
        _save_file(sd, tmp, metadata={"src_stamp": stamp})
        os.replace(tmp, cache_path)
        _dq_log.info(f"dequant cache WROTE: {cache_path}")
    except Exception as e:  # noqa: BLE001 - non-fatal: keep going with in-memory sd
        _dq_log.warning(f"dequant cache write failed ({e}); using in-memory dequant")
    return sd


MAX_TEXT_TOKENS = policy.IDEOGRAM4_MAX_TEXT_TOKENS

# The AdaLN tables hold this many steps whatever the preset, so they keep one shape, and so one
# address that the step traces read, when a request with another preset refills them.
_MAX_STEPS = max(params.num_steps for params in PRESETS.values())

SERVING_SIZES = policy.IDEOGRAM4_SERVING_SIZES

# SP shards the sequence across the ring; each per-device shard must be tile-aligned, i.e. the
# padded length is a multiple of tile_size * sp_factor. This is exactly the shared tt_dit helper
# get_padded_vision_seq_len(N, num_devices) (ring SDPA pads+masks any partial tail internally).

_DEFAULT_WEIGHTS_DIR = os.environ.get("IDEOGRAM4_WEIGHTS")
_DEFAULT_QWEN_REPO = "Qwen/Qwen3-VL-8B-Instruct"
_WEIGHTS_SUBFOLDERS = ("text_encoder", "tokenizer", "transformer", "unconditional_transformer", "vae")


def _resolve_weights_dir(weights: str) -> str:
    """A local directory as is, or a HuggingFace repo id snapshot-downloaded (cached)."""
    if os.path.isdir(weights):
        return weights
    _dq_log.info(f"Resolving HuggingFace repo {weights} (auto-download if missing)")
    return snapshot_download(repo_id=weights, allow_patterns=[f"{sub}/*" for sub in _WEIGHTS_SUBFOLDERS])


# Per-mesh-shape parallelism presets (Blackhole). Ideogram is always cfg-parallel factor 1
# (both distilled nets resident on the full mesh, sequential CFG); tp/sp are (factor, mesh_axis).
_PRESETS: dict[tuple[int, ...], dict] = {
    # BH loudbox 2x4 (mesh-shape convention shared with the other BH pipelines): SP4 (axis 1) x
    # TP2 (axis 0). SP takes the size-4 axis since Ideogram is SP-heavy (full-mesh sequential CFG).
    # The trace region its default resolutions need is unmeasured.
    (2, 4): {"tp": (2, 0), "sp": (4, 1), "num_links": 2, "topology": ttnn.Topology.Linear},
    # BH Galaxy 4x8, 2D torus Ring: TP4 (axis 0) x SP8 (axis 1). The four kept step traces of its
    # default resolutions (the four 2K serving sizes) allocate 14.3 MB in each of the 8 DRAM banks;
    # the fused matmul + reduce-scatter in ff2 doubled them from 7.1 MB. trace_region_size is what the
    # mesh must be opened with for them: 128 MB (16 MB per bank, 89% used).
    (4, 8): {
        "tp": (4, 0),
        "sp": (8, 1),
        "num_links": 2,
        "topology": ttnn.Topology.Ring,
        "trace_region_size": 128_000_000,
    },
}


def _preset(mesh_shape) -> dict:
    preset = _PRESETS.get(tuple(mesh_shape))
    if preset is None:
        raise ValueError(f"no Ideogram4 parallelism preset for mesh shape {tuple(mesh_shape)}; known: {list(_PRESETS)}")
    return preset


def required_trace_region_size(mesh_shape) -> int:
    """The ``trace_region_size`` (bytes) to open a mesh of this shape with, so that the step traces of
    its default resolutions fit; 0 when unmeasured."""
    return _preset(mesh_shape).get("trace_region_size", 0)


def _check_trace_region(mesh_device: ttnn.MeshDevice, mesh_shape, sizes: Sequence[tuple[int, int]]) -> None:
    """Raise before any device work if warming ``sizes`` would overflow the mesh's trace region.

    Only the mesh's default resolutions have a measured requirement, so the check applies when
    ``sizes`` includes one of them; other sizes are left to ttnn's own check at capture. A trace
    region of 0 (ttnn's dynamic trace allocation in DRAM) is not checked.
    """
    defaults = policy.served_resolutions(mesh_shape)
    if not any(tuple(size) in defaults for size in sizes):
        return
    need = required_trace_region_size(mesh_shape)
    view = ttnn.get_memory_view(mesh_device, ttnn.BufferType.TRACE)
    # Each bank reserves trace_region_size / num_banks, rounded up to whole trace pages.
    reserved = view.total_bytes_per_bank * view.num_banks
    if 0 < reserved < need:
        msg = (
            f"Ideogram4: the mesh reserves {reserved / 1e6:.0f} MB of trace region, but warming {list(sizes)} "
            f"needs {need / 1e6:.0f} MB; open the mesh with trace_region_size >= {need} "
            f"(required_trace_region_size({tuple(mesh_shape)}))"
        )
        raise ValueError(msg)


@dataclass(frozen=True, kw_only=True)
class Ideogram4PipelineConfig:
    """Ideogram 4.0 pipeline configuration, mirroring the Flux1/QwenImage config dataclasses."""

    topology: ttnn.Topology
    num_links: int
    dit_parallel_config: DiTParallelConfig
    encoder_parallel_config: EncoderParallelConfig
    vae_parallel_config: VAEParallelConfig
    height: int
    width: int
    resolutions: tuple[tuple[int, int], ...]
    weights_dir: str
    qwen_repo: str

    @classmethod
    def default(
        cls,
        *,
        mesh_shape: ttnn.MeshShape,
        topology: ttnn.Topology | None = None,
        num_links: int | None = None,
        height: int | None = None,
        width: int | None = None,
        resolutions: Sequence[tuple[int, int]] | None = None,
        weights_dir: str = _DEFAULT_WEIGHTS_DIR,
        qwen_repo: str = _DEFAULT_QWEN_REPO,
    ) -> Ideogram4PipelineConfig:
        """The preset for ``mesh_shape``. ``resolutions`` are the (width, height) sizes the pipeline
        warms at load; by default ``policy.served_resolutions(mesh_shape)``.
        ``height`` and ``width`` are the size of a call that names none: by default the first
        resolution, as in Wan, or 512x512 when there are no resolutions."""
        preset = _preset(mesh_shape)
        if resolutions is None:
            resolutions = policy.served_resolutions(mesh_shape)
        if height is None and width is None and resolutions:
            width, height = resolutions[0]
        height = 512 if height is None else height
        width = 512 if width is None else width
        tp, sp = preset["tp"], preset["sp"]
        return cls(
            topology=topology if topology is not None else preset["topology"],
            num_links=num_links if num_links is not None else preset["num_links"],
            # cfg-parallel factor 1: never split cond/uncond across submeshes (asymmetric nets).
            dit_parallel_config=DiTParallelConfig.from_tuples(cfg=(1, 0), sp=sp, tp=tp),
            encoder_parallel_config=EncoderParallelConfig.from_tuple(tp),
            vae_parallel_config=VAEParallelConfig.from_tuple(tp),
            height=height,
            width=width,
            resolutions=tuple((int(w), int(h)) for w, h in resolutions),
            weights_dir=weights_dir,
            qwen_repo=qwen_repo,
        )


@dataclass(kw_only=True)
class _SizeState:
    """Device state of one warmed (width, height), allocated before any trace capture."""

    grid_h: int
    grid_w: int
    num_img: int
    padded_len: int
    # The latent, updated in place by every step. Without an unconditional net it is the net's input as is,
    # [1, L, in_ch] SP-sharded with zero rows past num_img; with one, [1, num_img, in_ch] replicated.
    z: ttnn.Tensor
    cos: ttnn.Tensor  # [1, 1, L, head_dim] SP-sharded, prompt-independent
    sin: ttnn.Tensor
    img_mask: ttnn.Tensor  # [1, L, 1] SP-sharded
    idx: ttnn.Tensor  # [1, L] uint32 SP-sharded image indicator
    text_index: ttnn.Tensor  # [1, L] uint32 SP-sharded: text slot of each row, MAX_TEXT_TOKENS off the text
    cond_embed: ttnn.Tensor  # [1, L, emb_dim] SP-sharded, rewritten in place by every request
    # The unconditional net takes no text, so it runs on the image rows alone, padded to uncond_len.
    # None of these exist without an unconditional net.
    uncond_len: int | None
    uncond_cos: ttnn.Tensor | None  # [1, 1, uncond_len, head_dim] SP-sharded
    uncond_sin: ttnn.Tensor | None
    uncond_img_mask: ttnn.Tensor | None  # [1, uncond_len, 1] SP-sharded
    uncond_embed: ttnn.Tensor | None  # [1, uncond_len, emb_dim] SP-sharded, prompt-independent
    uncond_logical_n: ttnn.Tensor
    tracer: Tracer | None = None


class Ideogram4Pipeline(PipelineAPIMixin):
    """Ideogram 4.0 text-to-image pipeline (device-resident, sequential asymmetric CFG).

    Fits the tt_dit pipeline mold (PipelineAPIMixin, Ideogram4PipelineConfig, create_pipeline,
    event callbacks, PIL output). Ideogram's cond/uncond are distinct distilled nets, so — unlike
    the cfg-parallel Flux/QwenImage pipelines — both stay resident on the full mesh and run
    sequentially, and CFG is blended on-device (cfg_blend) rather than across submeshes.
    """

    # A sequence length every request pads to instead of its own, set while a warm-up request runs.
    _force_pad_to: int | None = None

    # Image tokens of the largest size an eager request may ask for, 4096x4096.
    _MAX_IMAGE_TOKENS = (4096 // 16) ** 2

    def __init__(self, *, device: ttnn.MeshDevice, config: Ideogram4PipelineConfig, run_warmup: bool = True) -> None:
        # The program-cache entries each section of the last request added; zero for a warmed request.
        self.last_program_cache_misses: dict[str, int] = {}
        self._section_entries: dict[str, int] = {}
        if run_warmup and config.resolutions:
            # Before loading the weights, so a server with too small a trace region fails fast.
            _check_trace_region(device, device.shape, config.resolutions)
        self._config = config
        dit_pc = config.dit_parallel_config
        # Single full-mesh submesh (cfg-parallel factor 1): both the conditional and
        # unconditional distilled nets are resident on the whole mesh and run sequentially,
        # so cfg is never split across submeshes. create_submeshes sizes the submesh to
        # sp_factor x tp_factor, which for cfg=1 is the whole device.
        (self.mesh_device,) = create_submeshes(device, dit_pc)
        mesh_device = self.mesh_device
        tp_axis = dit_pc.tensor_parallel.mesh_axis
        tp_factor = dit_pc.tensor_parallel.factor
        self.tp_axis = tp_axis
        self.tp_factor = tp_factor
        # SP shards the sequence (ring/all-gather attention) across the non-TP axis; it is the
        # hi-res win (4k/16k tok) where activations dominate. Derived from the mesh-shape preset.
        self.sp_axis = dit_pc.sequence_parallel.mesh_axis
        self.sp_factor = dit_pc.sequence_parallel.factor
        # The padding rows of the constant-length sequence are masked only by ring SDPA's logical_n.
        assert self.sp_factor > 1, "Ideogram4Pipeline requires sequence parallelism (sp_factor > 1)"
        self.topology = config.topology
        if not config.weights_dir:
            raise ValueError(
                "Ideogram4 weights not set: pass weights_dir=... to create_pipeline or set the "
                "IDEOGRAM4_WEIGHTS environment variable to the fp8 checkpoint dir or HuggingFace repo id."
            )
        weights_dir = _resolve_weights_dir(config.weights_dir)
        self.weights_dir = weights_dir
        qwen_repo = config.qwen_repo
        self.model_config = modeling_ideogram4.Ideogram4Config()
        self.patch, self.ae = 2, 8
        cfg = self.model_config

        # The encoder and VAE run eagerly between step-trace replays, so they get their own CCL
        # manager: the traced transformers' semaphores and ping-pong buffers are never touched
        # outside their traces, and stay the same at every replay.
        ccl = CCLManager(mesh_device, num_links=config.num_links, topology=config.topology)
        self.ccl = ccl
        self.dit_ccl = CCLManager(mesh_device, num_links=config.num_links, topology=config.topology)
        self._image_processor = VaeImageProcessor(vae_scale_factor=self.patch * self.ae)
        from ...utils.padding import PaddingConfig

        padding_config = (
            PaddingConfig.from_tensor_parallel_factor(cfg.num_heads, cfg.emb_dim // cfg.num_heads, tp_factor)
            if cfg.num_heads % tp_factor != 0
            else None
        )

        # --- text encoder (TP=4) ---
        # Config only — the text-decoder fields live under Qwen3VLConfig.text_config. The real
        # encoder weights come from the Ideogram fp8 checkpoint below, so there is no need to
        # instantiate the 8B HF model just to read its config (which also random-inits the
        # language_model weights and spams a "newly initialized" warning).
        qcfg = _tf.AutoConfig.from_pretrained(qwen_repo).text_config
        enc_sd = self._load_encoder_state_dict(weights_dir)
        enc_sd = {k[len("language_model.") :]: v for k, v in enc_sd.items() if k.startswith("language_model.")}
        self.tokenizer = _tf.AutoTokenizer.from_pretrained(weights_dir, subfolder="tokenizer")
        self._enc_head_dim = qcfg.hidden_size // qcfg.num_attention_heads
        self._enc_mrope = qcfg.rope_scaling["mrope_section"]
        # transformers >=4.57 moved rope_theta to the top-level config; older versions
        # kept it inside rope_scaling. Accept both.
        self._enc_rope_theta = qcfg.rope_scaling.get("rope_theta") or qcfg.rope_theta
        self.encoder = Qwen3VlTextEncoder(
            vocab_size=qcfg.vocab_size,
            hidden_size=qcfg.hidden_size,
            intermediate_size=qcfg.intermediate_size,
            hidden_act="silu",
            num_hidden_layers=qcfg.num_hidden_layers,
            num_attention_heads=qcfg.num_attention_heads,
            num_key_value_heads=qcfg.num_key_value_heads,
            rms_norm_eps=qcfg.rms_norm_eps,
            rope_theta=self._enc_rope_theta,
            mrope_section=self._enc_mrope,
            activation_layers=QWEN3_VL_ACTIVATION_LAYERS,
            device=mesh_device,
            parallel_config=self._config.encoder_parallel_config,
            ccl_manager=ccl,
            # FSDP-shard encoder weights across the SP (non-TP) axis instead of replicating
            # them. The encoder runs once (outside the denoise loop), so the per-layer weight
            # all-gather overhead is negligible, while it frees ~(sp_factor-1)/sp_factor of the
            # encoder's resident DRAM during denoise (needed to fit 2048px at SP4xTP2).
            # Auto-disables when the non-TP axis is size 1 (e.g. the TP=4 (1,4) submesh).
            is_fsdp=True,
        )
        self.encoder.load_torch_state_dict(enc_sd)
        del enc_sd
        # The encoder always runs at MAX_TEXT_TOKENS, so its RoPE tables are a constant.
        enc_cos, enc_sin = create_rope_tensors(
            1, MAX_TEXT_TOKENS, None, self._enc_head_dim, self._enc_rope_theta, self._enc_mrope
        )
        self._enc_rope = (bf16_tensor(enc_cos, device=mesh_device), bf16_tensor(enc_sin, device=mesh_device))
        _gc.collect()

        # --- conditional + unconditional denoisers (TP=4, both resident) ---
        # On a Ring an eager step runs the transformers' dynamic-length programs, sized for the longest sequence.
        self._max_seq_len = self._max_sequence_length() if config.topology == ttnn.Topology.Ring else None

        def _build_dit(sub):
            sd = self._load_dit_state_dict(weights_dir, sub)
            m = Ideogram4Transformer(
                emb_dim=cfg.emb_dim,
                num_layers=cfg.num_layers,
                num_heads=cfg.num_heads,
                intermediate_size=cfg.intermediate_size,
                adaln_dim=cfg.adanln_dim,
                in_channels=cfg.in_channels,
                llm_features_dim=cfg.llm_features_dim,
                norm_eps=cfg.norm_eps,
                mesh_device=mesh_device,
                ccl_manager=self.dit_ccl,
                parallel_config=dit_pc,
                padding_config=padding_config,
                max_sequence_length=self._max_seq_len,
            )
            m.load_torch_state_dict(sd)
            del sd
            _gc.collect()
            return m

        self.cond = _build_dit("transformer")
        self.uncond = _build_dit("unconditional_transformer") if self._HAS_UNCOND else None

        # Serving state, filled by warmup(): per-size buffers and step trace, keyed by
        # (width, height). The conditional logical_n is written by every request; allocated here,
        # before any capture.
        self._sizes: dict[tuple[int, int], _SizeState] = {}
        self._cond_logical_n = self._logical_n(0, on_host=False)
        self._modulation_times: list[float] | None = None
        self.num_trace_captures = 0

        # --- VAE decoder (TP=4) ---
        vae_sd = _load_file(f"{weights_dir}/vae/diffusion_pytorch_model.safetensors")
        akl = _AutoencoderKL(
            in_channels=3,
            out_channels=3,
            latent_channels=cfg.in_channels // (self.patch * self.patch),
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            norm_num_groups=32,
        )
        # strict=False so the checkpoint-only bn.* keys don't error; but a real key-map drift that
        # leaves akl params at random init must NOT pass silently -> assert nothing else is missing.
        incompat = akl.load_state_dict({k: v for k, v in vae_sd.items() if not k.startswith("bn.")}, strict=False)
        leftover_missing = [k for k in incompat.missing_keys if not k.startswith("bn.")]
        assert not leftover_missing, f"VAE weights not loaded (key-map drift?): {leftover_missing[:8]}"
        akl = akl.to(torch.bfloat16).eval()
        vae = self._VAE_DECODER.from_torch(
            akl,
            mesh_device=mesh_device,
            parallel_config=self._config.vae_parallel_config,
            ccl_manager=ccl,
        )
        self.decode_stage = Ideogram4DecodeStage(vae, mesh_device=mesh_device, patch=self.patch)
        del akl, vae_sd
        _gc.collect()

        if run_warmup and config.resolutions:
            self.warmup(sizes=config.resolutions)

    @classmethod
    def create_pipeline(
        cls,
        *,
        mesh_device: ttnn.MeshDevice,
        height: int | None = None,
        width: int | None = None,
        weights_dir: str = _DEFAULT_WEIGHTS_DIR,
        qwen_repo: str = _DEFAULT_QWEN_REPO,
        topology: ttnn.Topology | None = None,
        num_links: int | None = None,
        resolutions: Sequence[tuple[int, int]] | None = None,
        run_warmup: bool = True,
    ) -> Ideogram4Pipeline:
        """Build the pipeline and, by default, warm it up to serve.

        ``resolutions`` ((width, height) pairs; default ``policy.served_resolutions(mesh_shape)``) are
        warmed at load with ``warmup``, which compiles every program of each size and captures and
        keeps its step trace, so no request at those sizes compiles or captures after this returns, and
        a request at any other size raises. The default is the four 2K ``SERVING_SIZES``; on a BH
        Galaxy (4x8) they need a mesh opened with ``trace_region_size`` >=
        ``required_trace_region_size(mesh_shape)`` (128 MB). A call that names no size runs at
        ``height`` x ``width``, by default the first resolution (512x512 without resolutions). ``run_warmup=False`` skips the warmup: then call ``warmup``
        yourself before traced requests, or run untraced at any size.
        """
        config = Ideogram4PipelineConfig.default(
            mesh_shape=mesh_device.shape,
            height=height,
            width=width,
            resolutions=resolutions,
            weights_dir=weights_dir,
            qwen_repo=qwen_repo,
            topology=topology,
            num_links=num_links,
        )
        return cls(device=mesh_device, config=config, run_warmup=run_warmup)

    @classmethod
    def from_pretrained(
        cls,
        mesh_device,
        weights_dir=_DEFAULT_WEIGHTS_DIR,
        *,
        tp_axis: int | None = None,  # accepted for back-compat; the mesh-shape preset is authoritative
        num_links: int | None = None,
        topology: ttnn.Topology | None = None,
        **kw,
    ):
        """Back-compat factory. Prefer create_pipeline; the tp_axis/num_links/topology now come
        from the mesh-shape preset (tp_axis is ignored, preset is authoritative). Like
        create_pipeline, it warms the configured resolutions unless ``run_warmup=False``."""
        return cls.create_pipeline(
            mesh_device=mesh_device, weights_dir=weights_dir, num_links=num_links, topology=topology, **kw
        )

    # A subclass for another checkpoint of the same architecture overrides these.
    _HAS_UNCOND = True
    _VAE_DECODER = Ideogram4VAEDecoder

    def _load_encoder_state_dict(self, weights_dir: str) -> dict[str, torch.Tensor]:
        return _dq(f"{weights_dir}/text_encoder/model.safetensors")

    def _load_dit_state_dict(self, weights_dir: str, sub: str) -> dict[str, torch.Tensor]:
        return _dq(f"{weights_dir}/{sub}/diffusion_pytorch_model.safetensors")

    def _make_sampler(self, preset: str, *, height: int, width: int) -> Ideogram4Sampler:
        return Ideogram4Sampler.from_preset(preset, height=height, width=width)

    def _tokenize(self, prompt: str):
        """Apply the chat template + tokenize -> [1, n_text] input ids. Single source of truth
        for token counting so ``count_text_tokens`` (pre-flight validation) and ``_encode``
        (the MAX_TEXT_TOKENS guard) always agree."""
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": [{"type": "text", "text": prompt}]}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    def count_text_tokens(self, prompt: str) -> int:
        """Number of text tokens the prompt produces, for pre-flight validation BEFORE a job is
        enqueued (so a server can reject an over-length prompt with an error code instead of
        letting _encode raise mid-generation). Same tokenization _encode uses."""
        return int(self._tokenize(prompt).shape[1])

    def _encode(self, prompt: str) -> tuple[ttnn.Tensor, int]:
        """Tokenize + run the device encoder -> interleaved llm_features of every text slot + n_text.

        CONSTANT-SHAPE: the token ids are padded to exactly ``MAX_TEXT_TOKENS`` and the
        encoder rope is built for that fixed length, so the encoder always sees the same
        shape regardless of prompt length (no per-length recompile / shape-keyed POBs).
        The Qwen3-VL encoder is CAUSAL (model_qwen3vl: is_causal=(attention_bias is None),
        and we pass attention_mask=None), so the real rows [0:n_text] are unaffected by the
        trailing pad, which ``_write_prompt`` masks out.

        The features stay on device: [1, MAX_TEXT_TOKENS, 53248], replicated across the mesh.
        """
        ids = self._tokenize(prompt)
        n_text = ids.shape[1]
        if n_text > MAX_TEXT_TOKENS:
            raise ValueError(
                f"prompt tokenizes to {n_text} text tokens; Ideogram 4 supports at most "
                f"{MAX_TEXT_TOKENS}. Matches the reference pipeline, which raises rather than truncating."
            )
        # Pad ids to the FIXED MAX_TEXT_TOKENS length (causal -> trailing pad is inert).
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0
        if n_text < MAX_TEXT_TOKENS:
            ids = torch.nn.functional.pad(ids, (0, MAX_TEXT_TOKENS - n_text), value=int(pad_id))
        tt_ids = ttnn.from_torch(ids, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh_device)
        taps = self.encoder.forward(tt_ids, attention_mask=None, pos_embeds=self._enc_rope)
        ttnn.deallocate(tt_ids)
        # taps: 13 x [1, MAX_TEXT_TOKENS, 4096], replicated across the whole mesh.
        features = interleave_layer_taps_device(taps)
        for t in taps:
            ttnn.deallocate(t)
        return features, n_text

    def _seq_dev(self, t: torch.Tensor, seq_dim: int) -> ttnn.Tensor:
        """bf16 device tensor sharded on the SP axis along ``seq_dim``."""
        return bf16_tensor(t, device=self.mesh_device, mesh_axis=self.sp_axis, shard_dim=seq_dim)

    def _embed_dev(self, t: torch.Tensor) -> ttnn.Tensor:
        """bf16 [1, L, emb_dim] device tensor in the transformers' cond_embed layout: sharded on the SP axis
        along the sequence and fractured on the TP axis along hidden."""
        return tensor.from_torch(t, device=self.mesh_device, mesh_axes=[None, self.sp_axis, self.tp_axis])

    def _idx_dev(self, t: torch.Tensor, seq_dim: int) -> ttnn.Tensor:
        """uint32 device tensor (embedding index) sharded on the SP axis. Row-major, the layout whose
        gathers can take their length at run time."""
        mesh_axes = [self.sp_axis if d == seq_dim else None for d in range(t.ndim)]
        return tensor.from_torch(
            t, device=self.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=mesh_axes
        )

    def _logical_n(self, n: int, *, on_host: bool) -> ttnn.Tensor:
        """Ring-SDPA ``logical_n`` as a [1,1,1,1] uint32 ROW_MAJOR replicated tensor. The kernels read
        it on device each dispatch, so they compile once per size for any prompt length, and a trace
        reads whatever value was last written into the buffer."""
        return tensor.from_torch(
            torch.tensor([n], dtype=torch.int64).reshape(1, 1, 1, 1),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[None, None, None, None],
            on_host=on_host,
        )

    def _host_repl(self, t: torch.Tensor) -> ttnn.Tensor:
        """bf16 HOST tensor replicated across the mesh. A tracer copies it into its captured slot."""
        return tensor.from_torch(
            t.to(torch.bfloat16),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_axes=[None] * t.ndim,
            on_host=True,
        )

    def _step_inputs(self, z: ttnn.Tensor, i: int, gw: float, smt: float) -> tuple:
        """The per-step arguments of a size's step function: the resident latent (updated in place,
        so its address never changes and the tracer skips the copy), then as host tensors the step's
        row ``i`` of the AdaLN tables and the two scalars guidance weight and step size ``s - t``."""
        step_index = tensor.from_torch(
            torch.tensor([[i]], dtype=torch.int32),
            device=self.mesh_device,
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_axes=[None, None],
            on_host=True,
        )
        return (
            z,
            step_index,
            self._host_repl(torch.tensor([[[float(gw)]]])),
            self._host_repl(torch.tensor([[[float(smt)]]])),
        )

    # ------------------------------------------------------------------------------------------
    # Per-size state. A request's sequence has the constant layout [image | text | pad] of length
    # L = get_padded_vision_seq_len(num_img + MAX_TEXT_TOKENS, sp_factor), the same for any prompt.
    # The unconditional net's sequence is its first uncond_len rows, the image and its padding.
    # Everything that depends only on the size (positions -> cos/sin, image mask, embedding indices,
    # the unconditional net's conditioning, the unconditional logical_n, the latent buffer) is built
    # once per size; the prompt only changes the conditional net's conditioning and logical_n, which
    # every request writes in place into buffers allocated before any trace capture.
    # ------------------------------------------------------------------------------------------

    def _padded_len(self, num_img: int) -> int:
        padded = get_padded_vision_seq_len(num_img + MAX_TEXT_TOKENS, self.sp_factor)
        if self._force_pad_to is None:
            return padded
        if padded > self._force_pad_to:
            raise ValueError(f"forced sequence length {self._force_pad_to} is shorter than the request's {padded}")
        return self._force_pad_to

    def _max_sequence_length(self) -> int:
        return get_padded_vision_seq_len(self._MAX_IMAGE_TOKENS + MAX_TEXT_TOKENS, self.sp_factor)

    def _position_ids(self, grid_h: int, grid_w: int, L: int) -> torch.Tensor:
        num_img = grid_h * grid_w
        pos = torch.zeros(1, L, 3, dtype=torch.long)
        hh = torch.arange(grid_h).repeat_interleave(grid_w)
        ww = torch.arange(grid_w).repeat(grid_h)
        pos[:, :num_img, 0] = IMAGE_POSITION_OFFSET
        pos[:, :num_img, 1] = IMAGE_POSITION_OFFSET + hh
        pos[:, :num_img, 2] = IMAGE_POSITION_OFFSET + ww
        # Every row after the image takes text position 0, 1, 2, ... whether it holds text or
        # padding. The real text rows keep the positions the reference gives them, and the padding
        # rows, which logical_n masks out of attention and whose outputs are never read, no longer
        # depend on the prompt length, so cos/sin are a per-size constant.
        pos[:, num_img:] = torch.arange(L - num_img).unsqueeze(-1).expand(-1, 3)
        return pos

    def _build_size_state(self, width: int, height: int) -> _SizeState:
        cfg = self.model_config
        grid_h, grid_w = height // (self.patch * self.ae), width // (self.patch * self.ae)
        num_img = grid_h * grid_w
        L = self._padded_len(num_img)
        pos = self._position_ids(grid_h, grid_w, L)

        head_dim = cfg.emb_dim // cfg.num_heads
        rope = modeling_ideogram4.Ideogram4MRoPE(
            head_dim=head_dim, base=cfg.rope_theta, mrope_section=cfg.mrope_section
        )
        cos, sin = rope(pos)
        # Denoiser uses interleaved RoPE (rotary_embedding_llama); permute cos/sin to match.
        cos4, sin4 = rope_halfsplit_to_interleaved(
            cos.unsqueeze(1).to(torch.bfloat16), sin.unsqueeze(1).to(torch.bfloat16), head_dim
        )  # [1, 1, L, head_dim]
        is_img = torch.arange(L).unsqueeze(0) < num_img  # [1, L]
        idx = self._idx_dev(is_img.to(torch.int32), 1)
        uncond = dict.fromkeys(("uncond_len", "uncond_cos", "uncond_sin", "uncond_img_mask", "uncond_embed"))
        if self.uncond is not None:
            uncond_len = get_padded_vision_seq_len(num_img, self.sp_factor)
            uncond_idx = self._idx_dev(is_img[:, :uncond_len].to(torch.int32), 1)
            uncond = {
                "uncond_len": uncond_len,
                "uncond_cos": self._seq_dev(cos4[:, :, :uncond_len], 2),
                "uncond_sin": self._seq_dev(sin4[:, :, :uncond_len], 2),
                "uncond_img_mask": self._seq_dev(is_img[:, :uncond_len].float().unsqueeze(-1), 1),
                "uncond_embed": self.uncond.embed_image_indicator(uncond_idx),
            }
            ttnn.deallocate(uncond_idx)
        text_index = torch.full((1, L), MAX_TEXT_TOKENS, dtype=torch.int32)
        text_index[:, num_img : num_img + MAX_TEXT_TOKENS] = torch.arange(MAX_TEXT_TOKENS)
        return _SizeState(
            grid_h=grid_h,
            grid_w=grid_w,
            num_img=num_img,
            padded_len=L,
            z=tensor.from_torch(
                torch.zeros(1, num_img if self.uncond is not None else L, cfg.in_channels),
                device=self.mesh_device,
                mesh_axes=self._latent_mesh_axes(),
            ),
            cos=self._seq_dev(cos4, 2),
            sin=self._seq_dev(sin4, 2),
            img_mask=self._seq_dev(is_img.float().unsqueeze(-1), 1),
            idx=idx,
            text_index=self._idx_dev(text_index, 1),
            cond_embed=self._embed_dev(torch.zeros(1, L, cfg.emb_dim)),
            **uncond,
            uncond_logical_n=self._logical_n(num_img, on_host=False),
        )

    def _latent_mesh_axes(self) -> list[int | None]:
        return [None, self.sp_axis if self.uncond is None else None, None]

    def _write_latent(self, st: _SizeState, z: torch.Tensor) -> None:
        """Copy the latent [1, num_img, in_channels] from the host into ``st.z``."""
        if self.uncond is None:
            z = torch.nn.functional.pad(z, (0, 0, 0, st.padded_len - st.num_img))
        host = tensor.from_torch(
            z.to(torch.bfloat16),
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_axes=self._latent_mesh_axes(),
            on_host=True,
        )
        ttnn.copy_host_to_device_tensor(host, st.z)

    def _read_latent(self, st: _SizeState) -> torch.Tensor:
        """``st.z``'s image rows on the host, [1, num_img, in_channels]."""
        return tensor.to_torch(st.z, mesh_axes=self._latent_mesh_axes())[:, : st.num_img]

    def _decode_input(self, st: _SizeState) -> ttnn.Tensor:
        """The latent the decoder takes, [1, num_img, in_channels] replicated."""
        if self.uncond is not None:
            return st.z
        return tensor.from_torch(self._read_latent(st), device=self.mesh_device, mesh_axes=[None, None, None])

    def _text_table(self, llm_features: ttnn.Tensor, n_text: int) -> ttnn.Tensor:
        """Project the MAX_TEXT_TOKENS text slots and append a zero row -> the row-major
        [MAX_TEXT_TOKENS + 1, emb_dim / tp] table ``_write_prompt`` gathers from. Same shape for any
        prompt and any size."""
        llm_mask = torch.zeros(1, MAX_TEXT_TOKENS, 1)
        llm_mask[:, :n_text] = 1
        text = self.cond.embed_text(llm_features, bf16_tensor(llm_mask, device=self.mesh_device))
        table = ttnn.pad(text, [(0, 0), (0, 1), (0, 0)], value=0.0)
        return ttnn.reshape(ttnn.to_layout(table, ttnn.ROW_MAJOR_LAYOUT), (MAX_TEXT_TOKENS + 1, text.shape[-1]))

    def _write_prompt(self, st: _SizeState, llm_features: ttnn.Tensor, n_text: int, *, traced: bool) -> None:
        """Write one prompt's conditioning into the buffers the step trace reads, in place.

        The text is projected once here, on the MAX_TEXT_TOKENS text slots, rather than by every
        step on every row of the sequence. Its rows are then gathered into sequence order through
        ``st.text_index``, which points every row off the text at an appended zero row. Unless
        ``traced``, the gathers take the row count at run time, so their programs serve every length.
        """
        table = self._text_table(llm_features, n_text)
        rows = ttnn.embedding(st.text_index, table, layout=ttnn.TILE_LAYOUT, runtime_rows=not traced)
        ttnn.add(rows, self.cond.embed_image_indicator(st.idx, runtime_rows=not traced), output_tensor=st.cond_embed)
        ttnn.copy_host_to_device_tensor(self._logical_n(st.num_img + n_text, on_host=True), self._cond_logical_n)

    def _prepare_modulation(self, sampler: Ideogram4Sampler) -> None:
        """Fill both nets' AdaLN tables for the sampler's schedule, row i for loop index i, unless
        they already hold it. The rows past the schedule's last step are never read."""
        times = [sampler.times_for_step(i)[0] for i in range(sampler.num_steps)]
        if times == self._modulation_times:
            return
        t = torch.zeros(_MAX_STEPS)
        t[: len(times)] = torch.tensor(times)
        t_sin = Ideogram4Transformer.sinusoidal_embedding(t, self.model_config.emb_dim)
        t_sin = bf16_tensor(t_sin.unsqueeze(0), device=self.mesh_device)
        self.cond.prepare_modulation(t_sin)
        if self.uncond is not None:
            self.uncond.prepare_modulation(t_sin)
        self._modulation_times = times

    def _step_fn(self, st: _SizeState, *, traced: bool):
        """The whole denoising step of one size, captured as one trace: build each net's input from z
        on device, both transformer forwards, the gather of their image rows, the CFG blend, and the
        Euler update, written back into z in place. Without an unconditional net z is the net's input and
        the step changes no tensor's shape. ``traced`` selects the transformers' per-length programs,
        which a trace needs, over their dynamic-length ones."""

        def cond_velocity(x, step_index):
            return self.cond(
                x=x,
                cond_embed=st.cond_embed,
                step_index=step_index,
                cos=st.cos,
                sin=st.sin,
                output_image_mask=st.img_mask,
                spatial_sequence_length=self._cond_logical_n,
                traced=traced,
            )

        if self.uncond is None:

            def single_net_step_fn(z_dev, step_index, gw, smt):
                # Euler update z <- z + v * (s - t); the image mask keeps the rows past the image at zero.
                ttnn.add(z_dev, cond_velocity(z_dev, step_index) * smt * st.img_mask, output_tensor=z_dev)
                return z_dev

            return single_net_step_fn

        def sp_input(z_dev, length):
            # The model masks every non-image row of x to 0, so padding z with zeros and SP-sharding it
            # on device gives the transformer input.
            x = ttnn.pad(z_dev, [(0, 0), (0, length - st.num_img), (0, 0)], value=0.0)
            return ttnn.mesh_partition(x, dim=1, cluster_axis=self.sp_axis)

        def image_rows(v):
            # The two nets shard sequences of different lengths, so their velocities are gathered
            # before the blend. Image tokens are at the FRONT [0:num_img].
            v = self.dit_ccl.all_gather_persistent_buffer(v, dim=1, mesh_axis=self.sp_axis)
            return ttnn.slice(v, [0, 0, 0], [1, st.num_img, self.model_config.in_channels])

        def step_fn(z_dev, step_index, gw, smt):
            v_cond = cond_velocity(sp_input(z_dev, st.padded_len), step_index)
            v_uncond = self.uncond(
                x=sp_input(z_dev, st.uncond_len),
                cond_embed=st.uncond_embed,
                step_index=step_index,
                cos=st.uncond_cos,
                sin=st.uncond_sin,
                output_image_mask=st.uncond_img_mask,
                spatial_sequence_length=st.uncond_logical_n,
                traced=traced,
            )
            v = cfg_blend(image_rows(v_cond), image_rows(v_uncond), gw)
            # Euler update z <- z + v * (s - t), as Ideogram4Sampler.step, with the step size a device
            # tensor so one trace serves every step and preset. Not a fused addcmul: its single rounding
            # changes z by an ulp, which the guidance-7 blend amplifies into a different image.
            ttnn.copy(z_dev + v * smt, z_dev)
            return z_dev

        return step_fn

    def _free_size_state(self, st: _SizeState) -> None:
        for t in (
            st.z,
            st.cos,
            st.sin,
            st.img_mask,
            st.idx,
            st.text_index,
            st.cond_embed,
            st.uncond_cos,
            st.uncond_sin,
            st.uncond_img_mask,
            st.uncond_embed,
            st.uncond_logical_n,
        ):
            if t is not None:
                ttnn.deallocate(t)

    def _start_section(self, on_event: PipelineEventCallback, name: str) -> None:
        self._section_entries[name] = self.mesh_device.num_program_cache_entries()
        on_event(SectionStart(name))

    def _end_section(self, on_event: PipelineEventCallback, name: str) -> None:
        on_event(SectionEnd(name))
        added = self.mesh_device.num_program_cache_entries() - self._section_entries.pop(name)
        self.last_program_cache_misses[name] = added

    def _check_size(self, width: int, height: int) -> None:
        # The latent grid is (height, width) // (patch*ae); a non-divisible size would silently
        # floor (e.g. 513 -> a 512px image), so reject it up front with a clear error.
        vae_patch = self.patch * self.ae
        if height % vae_patch != 0 or width % vae_patch != 0:
            raise ValueError(f"height and width must be multiples of {vae_patch} (patch*ae); got {height}x{width}")
        # Before any device work, rather than after the denoising loop.
        self.decode_stage.vae_decoder.check_output_size(width, height)

    @property
    def resolutions(self) -> tuple[tuple[int, int], ...]:
        """The (width, height) sizes a traced call may ask for: the warmed ones (``warmed_sizes``).

        Unlike Wan's ``resolutions`` (the configured sizes), these are the sizes actually warmed: empty
        after ``run_warmup=False`` until ``warmup`` runs, and they grow with each ``warmup`` call.
        """
        return self.warmed_sizes

    @property
    def warmed_sizes(self) -> tuple[tuple[int, int], ...]:
        """The (width, height) sizes ``warmup`` prepared, in warmup order."""
        return tuple(self._sizes)

    @torch.no_grad()
    def warmup(self, sizes: Sequence[tuple[int, int]] | None = None) -> None:
        """Prepare the pipeline to serve ``sizes`` ((width, height) pairs; default the configured size).

        Runs in two phases so that no buffer that must outlive a trace is allocated after one is
        captured (a trace replay may overwrite memory allocated after its capture):

        1. Eager, at every size: compiles every program a request runs (encoder, text projection,
           both transformers, the step, the VAE decode), prepares the Conv2d weights of each VAE
           size, allocates every CCL buffer, and builds the per-size constants and the per-request
           buffers the step reads.
        2. Captures one denoising-step trace per size, kept until ``release_traces``.

        Afterwards a request at a warmed size compiles nothing, captures nothing and keeps no new
        device allocation; a request at any other size raises. Calling it again re-captures every
        trace, adding the new sizes.
        """
        if sizes is None:
            sizes = [(self._config.width, self._config.height)]
        sizes = [(int(w), int(h)) for w, h in sizes]
        for w, h in sizes:
            self._check_size(w, h)
        # Every warmed size's trace is re-captured, not only the new ones.
        _check_trace_region(self.mesh_device, self.mesh_device.shape, [*self._sizes, *sizes])

        # No trace may be live while phase 1 allocates.
        self.release_traces()

        llm_features, n_text = self._encode("warmup")
        for size in sizes:
            if size in self._sizes:
                continue
            _dq_log.info(f"Ideogram4 warmup: eager run at {size[0]}x{size[1]}")
            st = self._build_size_state(*size)
            self._sizes[size] = st
            self._write_prompt(st, llm_features, n_text, traced=True)
            self._prepare_modulation(Ideogram4Sampler.from_preset("V4_TURBO_12", height=size[1], width=size[0]))
            self._step_fn(st, traced=True)(
                *(a if a is st.z else a.to(self.mesh_device) for a in self._step_inputs(st.z, 0, 3.0, 0.0))
            )
            self.decode_stage.decode(self._decode_input(st), grid_h=st.grid_h, grid_w=st.grid_w)
            ttnn.synchronize_device(self.mesh_device)
        ttnn.deallocate(llm_features)

        for size, st in self._sizes.items():
            _dq_log.info(f"Ideogram4 warmup: capturing the step trace at {size[0]}x{size[1]}")
            st.tracer = Tracer(
                self._step_fn(st, traced=True), device=self.mesh_device, prep_run=False, clone_prep_inputs=False
            )
            st.tracer(*self._step_inputs(st.z, 0, 3.0, 0.0), tracer_execute_on_capture=False)
            self.num_trace_captures += 1
        ttnn.synchronize_device(self.mesh_device)

    @torch.no_grad()
    def __call__(
        self,
        *,
        prompts: Sequence[str],
        negative_prompts: Sequence[str] | None = None,
        num_inference_steps: int | None = None,
        seed: int = 0,
        traced: bool = True,
        height: int | None = None,
        width: int | None = None,
        preset: str = "V4_TURBO_12",
        guidance_scale: float | None = None,
        on_event: PipelineEventCallback | None = None,
        latents: torch.Tensor | None = None,
    ) -> list[Image.Image]:
        """Generate one image.

        ``traced=True`` replays the step trace ``warmup`` captured for the size and raises for a size
        that was not warmed up. ``traced=False`` runs the step eagerly: at a warmed size it uses the
        warmed buffers; before any warmup it works at any size, with buffers freed afterwards.
        """
        on_event = on_event if on_event is not None else null_callback
        assert len(prompts) == 1, "Ideogram4 pipeline generates one image per call"
        prompt = prompts[0]
        # Ideogram's unconditional pass is an intrinsically-unconditional distilled net, so a
        # user-supplied negative prompt has no effect; accept it for API parity but ignore it.
        if negative_prompts and any(negative_prompts):
            _dq_log.warning("Ideogram4 ignores negative_prompts (its unconditional net takes no text)")
        height = height if height is not None else self._config.height
        width = width if width is not None else self._config.width
        self._check_size(width, height)

        cfg = self.model_config
        dev = self.mesh_device
        st = self._sizes.get((width, height))
        if st is None and (traced or self._sizes):
            # After warmup, building a size's buffers or compiling its programs would allocate while
            # the kept traces are live, which their replays may overwrite.
            raise ValueError(
                f"size {width}x{height} was not warmed up; warmed sizes are {list(self._sizes)}. "
                f"Call warmup(sizes=[...]) with every size to serve before the first request."
            )
        temporary = st is None
        self.last_program_cache_misses = {}
        # A warmed size runs its per-length programs, eagerly too: compiling or allocating while its
        # traces are live could corrupt them. Any other size runs the dynamic-length ones if served.
        static = traced or not temporary or self._max_seq_len is None
        if not static:
            seq_len = self._padded_len((height // (self.patch * self.ae)) * (width // (self.patch * self.ae)))
            if seq_len > self._max_seq_len:
                raise ValueError(f"the sequence of {seq_len} tokens is longer than the {self._max_seq_len} served")
        # An eager request at an unwarmed size caches CCL buffer pairs keyed on its sequence length;
        # free the ones it adds. Warmed sizes keep theirs, which their traces replay. The dynamic-length
        # step of a single net adds only pairs sized for every length, which later requests reuse.
        ccl_scope = ExitStack()
        if temporary:
            if self.uncond is not None or self._max_seq_len is None:
                ccl_scope.enter_context(self.dit_ccl.transient_ping_pong_buffers())
            ccl_scope.enter_context(self.ccl.transient_ping_pong_buffers())
        with ccl_scope:
            if temporary:
                st = self._build_size_state(width, height)
                ccl_scope.callback(self._free_size_state, st)

            sampler = self._make_sampler(preset, height=height, width=width)
            if num_inference_steps is not None and num_inference_steps != sampler.num_steps:
                _dq_log.warning(
                    f"num_inference_steps={num_inference_steps} ignored; preset {preset} fixes "
                    f"{sampler.num_steps} steps (distilled guidance schedule)"
                )
            if guidance_scale is not None:
                _dq_log.warning(
                    f"guidance_scale={guidance_scale} OVERRIDES preset {preset}'s distilled per-step "
                    f"guidance schedule at every step (the model was distilled for that schedule; a "
                    f"constant override may degrade quality)"
                )
            # Initial noise: caller-supplied latents (e.g. one CPU-drawn tensor shared across runs, so
            # only the prompt varies), else drawn from the per-call seed via an explicit generator so z
            # is reproducible regardless of any other RNG use between here and now.
            if latents is not None:
                expected = (1, st.num_img, cfg.in_channels)
                if tuple(latents.shape) != expected:
                    raise ValueError(f"latents shape {tuple(latents.shape)} != {expected} for {height}x{width}")
                z = latents.detach().to(device="cpu", dtype=torch.float32).clone()
            else:
                z = torch.randn(
                    1, st.num_img, cfg.in_channels, dtype=torch.float32, generator=torch.Generator().manual_seed(seed)
                )

            on_event(SectionStart("total"))
            self._start_section(on_event, "encoder")
            llm_features, n_text = self._encode(prompt)
            self._write_prompt(st, llm_features, n_text, traced=static)
            ttnn.deallocate(llm_features)
            ttnn.synchronize_device(dev)
            self._end_section(on_event, "encoder")

            # The latent stays resident in st.z for the whole loop: written once here, then updated in
            # place by every step, and read once for decode.
            self._write_latent(st, z)
            self._prepare_modulation(sampler)
            step_fn = None if traced else self._step_fn(st, traced=static)
            self.step_trace = []
            _verbose = getattr(self, "_verbose_steps", False)
            self._start_section(on_event, "denoising")
            for n, i in enumerate(reversed(range(sampler.num_steps))):
                on_event(SectionStart(f"denoising_step_{n}"))
                t_val, s_val = sampler.times_for_step(i)
                gw = sampler.guidance_weight(i) if guidance_scale is None else guidance_scale
                args = self._step_inputs(st.z, i, gw, s_val - t_val)
                if traced:
                    st.tracer(*args)
                else:
                    step_fn(*(a if a is st.z else a.to(dev) for a in args))

                z_std = float(self._read_latent(st).float().std()) if _verbose else 0.0
                self.step_trace.append((t_val, s_val, gw, 0.0, z_std, 0.0))
                if _verbose:
                    _dq_log.info(
                        f"  step {n + 1}/{sampler.num_steps}: t={t_val:.4f} s={s_val:.4f} gw={gw:.0f} z_std={z_std:.4f}"
                    )
                on_event(DenoiseStep(step=n, total=sampler.num_steps, sigma=t_val))
                on_event(SectionEnd(f"denoising_step_{n}"))
            ttnn.synchronize_device(dev)
            self._end_section(on_event, "denoising")

            self._start_section(on_event, "vae")
            z_decode = self._decode_input(st)
            if z_decode is not st.z:
                ccl_scope.callback(ttnn.deallocate, z_decode)
            decoded = self.decode_stage.decode(z_decode, grid_h=st.grid_h, grid_w=st.grid_w)
        # [-1,1] float [B,3,H,W] -> list[PIL.Image] (VaeImageProcessor denorm+clamp), matching
        # the Flux1/QwenImage pipelines' return contract.
        images = self._image_processor.postprocess(decoded.float(), output_type="pil")
        self._end_section(on_event, "vae")
        on_event(SectionEnd("total"))
        return images
