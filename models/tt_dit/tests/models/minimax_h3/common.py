# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the MiniMax-H3 bringup tests."""

import json
import math
import os

import numpy as np
import pytest
import torch
from PIL import Image

import ttnn
from models.common.utility_functions import is_blackhole

from ....pipelines.minimax_h3.packing import MINIMAX_H3_FPS
from ....pipelines.minimax_h3.packing_ref2va import MINIMAX_H3_QWEN_VIDEO_SAMPLE_FPS, MiniMaxH3Reference
from ....pipelines.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline
from ....pipelines.minimax_h3.weights_minimax_h3 import WeightsNotFoundError, resolve_weights_dir
from ....utils.tensor import from_torch
from ....utils.test import (
    REQ_EXACT,
    line_params_8k_req_exact_devices,
    line_params_req_exact_devices,
    preset_row,
    ring_params_4k_req_exact_devices,
    ring_params_8k_req_exact_devices,
    ring_params_req_exact_devices,
)

# Fixed VAE work units: encoder (17, 256, 256) tiles, decoder (7, 16, 16) latent chunks.
TILE = 256
CLIP_FRAMES = 17
LATENT_TILE = 16
DECODE_LATENT_FRAMES = 7


def weights_subdir(subfolder: str) -> str | None:
    """That partition's directory, resolving (and with TT_DIT_ALLOW_HF_DOWNLOAD=1 fetching) the
    snapshot. `None` when it cannot be resolved, which callers turn into a skip."""
    try:
        base = resolve_weights_dir(subfolder)
    except WeightsNotFoundError:
        return None
    candidate = os.path.join(str(base), subfolder)
    return candidate if os.path.isfile(os.path.join(candidate, "config.json")) else None


def load_config(weights_dir: str) -> dict:
    return {
        k: v
        for k, v in json.loads(open(os.path.join(weights_dir, "config.json")).read()).items()
        if not k.startswith("_")
    }


def _reference_class(name: str):
    pytest.importorskip("diffusers", reason="pinned diffusers reference not installed")
    from diffusers.models.autoencoders import autoencoder_kl_minimax_h3 as ref

    return getattr(ref, name)


def random_encoder_state(config: dict) -> dict:
    cls = _reference_class("MiniMaxH3VideoEncoder3d")
    module = cls(
        in_channels=3,
        out_channels=2 * config["latent_channels"],
        block_out_channels=tuple(config["block_out_channels"]),
        layers_per_block=config["layers_per_block"],
        spatial_downsample_factors=tuple(config["spatial_downsample_factors"]),
        temporal_downsample_factors=tuple(config["temporal_downsample_factors"]),
        norm_num_groups=config["norm_num_groups"],
        norm_eps=config["norm_eps"],
        spatial_padding_mode=config["spatial_padding_mode"],
    )
    return dict(module.state_dict())


def random_decoder_state(config: dict, *, num_layers: int | None = None) -> dict:
    cls = _reference_class("MiniMaxH3VideoViTDecoder3d")
    module = cls(
        in_channels=config["latent_channels"],
        out_channels=config["out_channels"],
        patch_size=16,
        patch_size_t=4,
        num_layers=config["decoder_num_layers"] if num_layers is None else num_layers,
        num_attention_heads=config["decoder_num_attention_heads"],
        attention_head_dim=config["decoder_attention_head_dim"],
        num_register_tokens=config["decoder_num_register_tokens"],
        ffn_mult=config["decoder_ffn_mult"],
        rope_theta=config["decoder_rope_theta"],
        rope_dim_ratio=config["decoder_rope_dim_ratio"],
        norm_eps=config["decoder_norm_eps"],
    )
    return dict(module.state_dict())


def psnr(reference: torch.Tensor, test: torch.Tensor) -> float:
    """PSNR in dB, with the peak taken from the reference's own range."""
    mse = torch.mean((reference.float() - test.float()) ** 2).item()
    if mse == 0.0:
        return float("inf")
    peak = reference.abs().max().item()
    return float("inf") if peak == 0.0 else 20.0 * math.log10(peak) - 10.0 * math.log10(mse)


def create_fractal_image(
    width: int, height: int, *, zoom: float = 1.0, center: tuple[float, float] = (-0.5, 0.0)
) -> Image.Image:
    """Mandelbrot I2V seed: content the model would never generate, so a pipeline that ignores the keyframe cannot pass."""
    half = 1.5 / zoom
    real = np.linspace(center[0] - half, center[0] + half, width)
    imag = np.linspace(center[1] - half, center[1] + half, height)
    c = real[None, :] + 1j * imag[:, None]
    z = np.zeros_like(c)
    img = np.zeros(c.shape, dtype=np.uint8)
    for i in range(32):
        z = z * z + c
        img[(img == 0) & (np.abs(z) > 2)] = 255 - 8 * i
    return Image.fromarray(np.dstack((img, np.roll(img, width // 10, 1), np.roll(img, height // 10, 0))), "RGB")


# The audio VAE's rate: a reference at this rate is conditioned on without resampling.
AUDIO_VAE_SAMPLE_RATE = 32000


def create_test_tone(duration_s: float, sample_rate: int = AUDIO_VAE_SAMPLE_RATE) -> tuple[torch.Tensor, int]:
    """Stereo `(2, samples)` soundtrack of two slowly sweeping sines, so the channels differ and it is never silence."""
    t = torch.arange(round(duration_s * sample_rate), dtype=torch.float64) / sample_rate
    sweep = 20.0 * t * t / duration_s
    left = torch.sin(2 * math.pi * (220.0 * t + sweep))
    right = torch.sin(2 * math.pi * (330.0 * t - sweep))
    return (0.25 * torch.stack([left, right])).float(), sample_rate


def create_fractal_video(
    width: int, height: int, duration_s: float, *, with_audio: bool = True, fps: int = MINIMAX_H3_FPS
) -> MiniMaxH3Reference:
    """Mandelbrot zoom clip: one distinct keyframe per frame the conditioner samples at 2 fps, held between samples."""
    hold = round(fps / MINIMAX_H3_QWEN_VIDEO_SAMPLE_FPS)
    keyframes = [
        np.asarray(create_fractal_image(width, height, zoom=1.1**k, center=(-0.75, 0.1)))
        for k in range(math.ceil(MINIMAX_H3_QWEN_VIDEO_SAMPLE_FPS * duration_s))
    ]
    frames = np.repeat(np.stack(keyframes), hold, axis=0)
    num_frames = round(duration_s * fps)
    frames = np.concatenate([frames, np.repeat(frames[-1:], max(0, num_frames - len(frames)), axis=0)])[:num_frames]
    if not with_audio:
        return MiniMaxH3Reference(video=frames, fps=fps)
    waveform, sample_rate = create_test_tone(duration_s)
    return MiniMaxH3Reference(video=frames, fps=fps, audio=waveform, sample_rate=sample_rate)


# The mesh shapes MiniMax-H3 is tuned for, named individually and composed into a list -- the shape
# `ltx_mesh_params.py` uses. Both carry `require_exact_physical_num_devices`, so exactly one runs on
# any given cluster and the other skips.
#
# The fabric must be FABRIC_1D_RING: `CCLManager` runs ring collectives, and on a line fabric one
# cannot resolve a forwarding direction (`TT_FATAL fabric.cpp:174 forwarding_direction.has_value()`).
# 4x32 additionally takes the 8 KB router payload, matching Wan's 4x32 rows, and a trace region for
# the quad's `trace_denoise`; the region is only reserved, so 4x8 pays nothing but address space.
# The trace region holds one denoise capture per `bucket_ladder` rung resident at once.
_L1_SMALL = 65536
_ring = {**ring_params_req_exact_devices, "l1_small_size": _L1_SMALL}
_ring_8k = {**ring_params_8k_req_exact_devices, "l1_small_size": _L1_SMALL}
_ring_8k_trace = {**ring_params_8k_req_exact_devices, "trace_region_size": 1_175_000_000, "l1_small_size": _L1_SMALL}
# Opt-in: both 4x8 rows match a 32-device Blackhole cluster; the line row is a comparison point.
_line_8k = {**line_params_8k_req_exact_devices, "l1_small_size": _L1_SMALL}
_LINE_OPT_IN = pytest.mark.skipif(
    os.environ.get("MINIMAX_H3_LINE_FABRIC") != "1", reason="set MINIMAX_H3_LINE_FABRIC=1 to run the line-fabric row"
)

# Wormhole has 1.5 MB L1/core against Blackhole's larger budget, so the 64 KB reservation the
# Blackhole meshes use leaves too little for the DiT's static circular buffers. Its fabric also caps
# the router payload below 8 KB (conftest skips an 8 KB request on wormhole_b0), hence 4 KB.
_L1_SMALL_WH = 32768
_ring_4k = {**ring_params_4k_req_exact_devices, "l1_small_size": _L1_SMALL_WH}

# Both 4x8 rows ask for 32 devices, so `require_exact_physical_num_devices` cannot tell them apart the
# way it separates 4x8 from 4x32 -- only the arch can. Without these marks a Wormhole cluster would also
# collect the Blackhole row and open it with the wrong L1-small and payload.
_BH_ONLY = pytest.mark.skipif(not is_blackhole(), reason="Blackhole-only mesh configuration")
_WH_ONLY = pytest.mark.skipif(is_blackhole(), reason="Wormhole-only mesh configuration")

# Component tests that open the mesh without a pipeline config.
MESH_4X8_OPS = pytest.param((4, 8), _ring_8k, id="4x8", marks=_BH_ONLY)

MESH_4X8_RING = preset_row(MiniMaxH3Pipeline, (4, 8), device=REQ_EXACT, id="4x8", marks=[_BH_ONLY])
MESH_4X8_LINE = preset_row(
    MiniMaxH3Pipeline,
    (4, 8),
    device=line_params_req_exact_devices,
    config={"topology": ttnn.Topology.Linear},
    id="4x8_line",
    marks=[_BH_ONLY, _LINE_OPT_IN],
)
MESH_4X32_RING = preset_row(
    MiniMaxH3Pipeline,
    (4, 32),
    device={**REQ_EXACT, "trace_region_size": None},
    config={"trace_denoise": False},
    id="4x32",
    marks=[_BH_ONLY],
)
MESH_4X32_RING_TRACED = preset_row(MiniMaxH3Pipeline, (4, 32), device=REQ_EXACT, id="4x32_TRACED", marks=[_BH_ONLY])
MESH_4X8_RING_WH = preset_row(MiniMaxH3Pipeline, (4, 8), device=REQ_EXACT, id="4x8_WH", marks=[_WH_ONLY])

GALAXY_MESHES = [MESH_4X8_RING, MESH_4X8_LINE, MESH_4X32_RING_TRACED, MESH_4X8_RING_WH]

# ref2va's taps=3 video VAE encoder clashes with an L1 small pool larger than 16 KB.
REF2VA_DEVICE = {**REQ_EXACT, "l1_small_size": 16384}

# The same rows for ref2va.
REF2VA_GALAXY_MESHES = [
    preset_row(MiniMaxH3Pipeline, (4, 8), device=REF2VA_DEVICE, config={"task": "ref2va"}, id="4x8", marks=[_BH_ONLY]),
    preset_row(
        MiniMaxH3Pipeline,
        (4, 8),
        device={**REF2VA_DEVICE, **line_params_req_exact_devices},
        config={"task": "ref2va", "topology": ttnn.Topology.Linear},
        id="4x8_line",
        marks=[_BH_ONLY, _LINE_OPT_IN],
    ),
    preset_row(
        MiniMaxH3Pipeline, (4, 32), device=REF2VA_DEVICE, config={"task": "ref2va"}, id="4x32_TRACED", marks=[_BH_ONLY]
    ),
    preset_row(
        MiniMaxH3Pipeline, (4, 8), device=REF2VA_DEVICE, config={"task": "ref2va"}, id="4x8_WH", marks=[_WH_ONLY]
    ),
]


def fabric_topology(mesh_device) -> ttnn.Topology:
    """CCL topology for the open fabric: a ring collective on a `FABRIC_1D` line has no forwarding direction."""
    return (
        ttnn.Topology.Linear
        if ttnn.get_fabric_config(mesh_device) == ttnn.FabricConfig.FABRIC_1D
        else ttnn.Topology.Ring
    )


def randomize_norm_weights(module: torch.nn.Module, *, scale: float = 0.5) -> torch.nn.Module:
    """Randomize every `nn.RMSNorm` affine in place, BEFORE taking `state_dict`: all-ones norms make norm-weight loading invisible to PCC."""
    for submodule in module.modules():
        if isinstance(submodule, torch.nn.RMSNorm) and submodule.weight is not None:
            submodule.weight.data = 1.0 + scale * torch.randn_like(submodule.weight.data)
    return module


# ---- transformer test fixtures, shared by the correctness and perf tests so they cannot drift ----

# The transformer tests take the axes explicitly: TP stays on axis 0 at factor 4 and SP absorbs the
# rest, so 4x8 -> 4x32 moves only `sp_factor`, which every test body derives from `mesh_device.shape`.
# `device_params` travels inside the tuple because the router payload differs per shape; crossing them
# independently would pair a 4x8 mesh with the 4x32 router config.
GALAXY_RING = pytest.mark.parametrize(
    ("mesh_device", "sp_axis", "tp_axis", "num_links", "device_params", "topology", "is_fsdp"),
    [
        # 4x8 takes the 8 KB router payload like 4x32: sp_sim runs on it emulate the 4x32 machine,
        # and the exp ring SDPA's fabric all-gather packs 4 tiles per packet only at 8 KB.
        pytest.param(
            (4, 8), 1, 0, 2, _ring_8k, ttnn.Topology.Ring, False, id="4x8sp1tp0nl2_ring_is_fsdp0", marks=_BH_ONLY
        ),
        pytest.param(
            (4, 32),
            1,
            0,
            2,
            _ring_8k_trace,
            ttnn.Topology.Ring,
            False,
            id="4x32sp1tp0nl2_ring_is_fsdp0",
            marks=_BH_ONLY,
        ),
        # Wormhole Galaxy, mirroring `MESH_4X8_RING_WH` and `_PRESETS_WH`: 4 links and the 4 KB router
        # payload the WH meshes open with, on the 8x9 compute grid (against Blackhole's 12x10). Every
        # blocking the model carries was swept on Blackhole, so this row is what measures the gap.
        #
        # Both FSDP settings are listed because the pipeline's default is still open: fsdp1 is what a
        # 12 GB part actually runs at 10 s and 15 s, fsdp0 is the comparison point that separates the
        # per-layer weight all-gather from the matmul cost.
        pytest.param(
            (4, 8), 1, 0, 4, _ring_4k, ttnn.Topology.Ring, False, id="4x8sp1tp0nl4_ring_is_fsdp0", marks=_WH_ONLY
        ),
        pytest.param(
            (4, 8), 1, 0, 4, _ring_4k, ttnn.Topology.Ring, True, id="4x8sp1tp0nl4_ring_is_fsdp1", marks=_WH_ONLY
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

# The ring rows plus the opt-in line-fabric row.
GALAXY_RING_AND_LINE = pytest.mark.parametrize(
    GALAXY_RING.args[0],
    [
        *GALAXY_RING.args[1],
        pytest.param(
            (4, 8),
            1,
            0,
            2,
            _line_8k,
            ttnn.Topology.Linear,
            False,
            id="4x8sp1tp0nl2_line_is_fsdp0",
            marks=[_BH_ONLY, _LINE_OPT_IN],
        ),
    ],
    indirect=["mesh_device", "device_params"],
)

REAL_BLOCK_CONFIG = dict(
    hidden_size=5376,
    num_attention_heads=56,
    attention_head_dim=128,
    ffn_dim=14336,
    time_embed_dim=2688,
    norm_eps=1e-5,
    qk_norm_eps=1e-5,
)
ROPE_FREQ_DIM = 16
ROPE_THETA = 10000.0

# Omni benchmark prefixes of the REF2VA-M 10 s and REF2VA-H 15 s requests.
REF2VA_M_10S_SEGMENTS = (
    6, 1010, 6, 1010, 6, 1010, 17, 1010, 6, 1010, 17, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 123, 3024, 162, 12096,
    402, 32256, 1370,
)  # fmt: skip
REF2VA_H_15S_SEGMENTS = (
    6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 12, 1010, 6, 1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6,
    1010, 12, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 6, 1010, 1533, 97776, 2330,
)  # fmt: skip
# The same requests with their last reference video as a VSA region and the target appended: full segments.
REF2VA_M_10S_REGIONS = (*REF2VA_M_10S_SEGMENTS[:-2], (32, 24, 42), REF2VA_M_10S_SEGMENTS[-1], (72, 24, 42))
REF2VA_H_15S_REGIONS = (*REF2VA_H_15S_SEGMENTS[:-2], (97, 24, 42), REF2VA_H_15S_SEGMENTS[-1], (107, 24, 42))

TT_BLOCK_CONFIG = dict(
    hidden_size=REAL_BLOCK_CONFIG["hidden_size"],
    num_heads=REAL_BLOCK_CONFIG["num_attention_heads"],
    head_dim=REAL_BLOCK_CONFIG["attention_head_dim"],
    ffn_dim=REAL_BLOCK_CONFIG["ffn_dim"],
    time_embed_dim=REAL_BLOCK_CONFIG["time_embed_dim"],
    norm_eps=REAL_BLOCK_CONFIG["norm_eps"],
    qk_norm_eps=REAL_BLOCK_CONFIG["qk_norm_eps"],
)

# Reference token tags: 0 video, 1 text, 2 audio.
TAG_VIDEO, TAG_TEXT, TAG_AUDIO = 0, 1, 2


def packed_layout(
    num_text: int,
    num_audio: int,
    num_video: int,
    grid_hw: tuple[int, int] = (8, 8),
    padded_len: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build one packed layout `(position_ids, token_tags, timestep_indices)`: text, audio, video rows over two timesteps, zero-padded to `padded_len`."""
    grid_h, grid_w = grid_hw
    frame = grid_h * grid_w
    assert num_video % frame == 0, "num_video must fill whole (h, w) frames"
    grid_t = num_video // frame
    assert grid_t >= 2, "need at least one conditioning frame and one target frame"

    tags = torch.cat(
        [
            torch.full((num_text,), TAG_TEXT, dtype=torch.long),
            torch.full((num_audio,), TAG_AUDIO, dtype=torch.long),
            torch.full((num_video,), TAG_VIDEO, dtype=torch.long),
        ]
    )
    timestep_indices = torch.cat(
        [
            torch.zeros(num_text, dtype=torch.long),
            torch.ones(num_audio, dtype=torch.long),
            torch.zeros(frame, dtype=torch.long),
            torch.ones(num_video - frame, dtype=torch.long),
        ]
    )

    vt, vh, vw = torch.meshgrid(torch.arange(grid_t), torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
    video_pos = torch.stack([vt.reshape(-1), vh.reshape(-1), vw.reshape(-1)], dim=-1)

    def clock_pos(n: int) -> torch.Tensor:
        return torch.stack([torch.arange(n), torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.long)], -1)

    position_ids = torch.cat([clock_pos(num_text), clock_pos(num_audio), video_pos], dim=0)

    if padded_len is not None:
        pad = padded_len - position_ids.shape[0]
        if pad:
            position_ids = torch.cat([position_ids, torch.zeros((pad, 3), dtype=position_ids.dtype)])
            tags = torch.cat([tags, torch.zeros(pad, dtype=tags.dtype)])
            timestep_indices = torch.cat([timestep_indices, torch.zeros(pad, dtype=timestep_indices.dtype)])
    return position_ids, tags, timestep_indices


def upload_rope(rope_cos: torch.Tensor, rope_sin: torch.Tensor, *, mesh_device, sp_axis: int):
    """Upload prepared `(cos, sin)` tables: fp32, fractured on SP along the sequence, replicated on TP."""

    def _upload(table: torch.Tensor) -> ttnn.Tensor:
        return from_torch(
            table.reshape(1, 1, *table.shape),
            device=mesh_device,
            dtype=ttnn.float32,
            mesh_axes=[..., sp_axis, None],
        )

    return _upload(rope_cos), _upload(rope_sin)


def format_host_times(host_ms: dict[str, float]) -> str:
    """One line per step and the total."""
    lines = [f"  {name:<26} {ms:10.3f} ms" for name, ms in host_ms.items()]
    lines.append(f"  {'total':<26} {sum(host_ms.values()):10.3f} ms")
    return "\n".join(lines)


def grid_position_ids(seq_len: int) -> torch.Tensor:
    """A (t, h, w) grid covering `seq_len` rows: 768p-like 48x84 frames, t-major, truncated."""
    grid_h, grid_w = 48, 84
    grid_t = -(-seq_len // (grid_h * grid_w))
    coords = torch.meshgrid(torch.arange(grid_t), torch.arange(grid_h), torch.arange(grid_w), indexing="ij")
    return torch.stack([c.reshape(-1) for c in coords], dim=-1)[:seq_len]


def build_visual_encoder(config: dict, mesh_device, num_frames: int, **overrides):
    from ....models.vae.minimax_h3.encoder_minimax_h3 import MiniMaxH3Encoder3d

    kwargs = dict(
        num_frames=num_frames,
        height=TILE,
        width=TILE,
        in_channels=3,
        out_channels=2 * config["latent_channels"],
        block_out_channels=tuple(config["block_out_channels"]),
        layers_per_block=config["layers_per_block"],
        spatial_downsample_factors=tuple(config["spatial_downsample_factors"]),
        temporal_downsample_factors=tuple(config["temporal_downsample_factors"]),
        mesh_device=mesh_device,
    )
    kwargs.update(overrides)
    return MiniMaxH3Encoder3d(**kwargs)


def build_visual_decoder(config: dict, mesh_device, **overrides):
    from ....models.vae.minimax_h3.decoder_minimax_h3 import MiniMaxH3ViTDecoder3d

    kwargs = dict(
        num_frames=DECODE_LATENT_FRAMES,
        height=LATENT_TILE,
        width=LATENT_TILE,
        in_channels=config["latent_channels"],
        out_channels=config["out_channels"],
        patch_size=16,
        patch_size_t=4,
        num_layers=config["decoder_num_layers"],
        num_heads=config["decoder_num_attention_heads"],
        head_dim=config["decoder_attention_head_dim"],
        num_register_tokens=config["decoder_num_register_tokens"],
        ffn_mult=config["decoder_ffn_mult"],
        rope_theta=config["decoder_rope_theta"],
        rope_dim_ratio=config["decoder_rope_dim_ratio"],
        eps=config["decoder_norm_eps"],
        mesh_device=mesh_device,
    )
    kwargs.update(overrides)
    return MiniMaxH3ViTDecoder3d(**kwargs)


def build_audio_decoder(config: dict, mesh_device, **overrides):
    from ....models.audio_vae.minimax_h3.decoder_minimax_h3_audio import MiniMaxH3AudioDecoder

    kwargs = dict(
        latent_channels=config["latent_channels"],
        latent_dim=config["latent_dim"],
        decoder_dim=config["decoder_dim"],
        decoder_rates=tuple(config["decoder_rates"]),
        decoder_kernel_sizes=tuple(config["decoder_kernel_sizes"]),
        resblock_kernel_sizes=tuple(config["resblock_kernel_sizes"]),
        resblock_dilation_sizes=tuple(tuple(d) for d in config["resblock_dilation_sizes"]),
        mesh_device=mesh_device,
    )
    kwargs.update(overrides)
    return MiniMaxH3AudioDecoder(**kwargs)


CONDITIONER_SUBFOLDER = "text_encoder"


def conditioner_checkpoint_dir(patterns: list[str]) -> str:
    """Resolve the conditioner directory from $MINIMAX_H3_MODEL_PATH; a missing checkpoint skips.

    `patterns` are the shard patterns the test needs present (validation only, nothing is fetched).
    """
    import glob

    try:
        root = str(resolve_weights_dir(CONDITIONER_SUBFOLDER))
    except WeightsNotFoundError as error:
        pytest.skip(str(error))
    missing = [pattern for pattern in patterns if not glob.glob(os.path.join(root, pattern))]
    if missing:
        pytest.skip(f"MiniMax-H3 conditioner checkpoint at {root} is missing {missing}")
    return os.path.join(root, CONDITIONER_SUBFOLDER)


def load_reference_conditioner(path: str):
    """Load the conditioner with load-info checked: a silently partial load would pass parity while testing the fresh init."""
    import transformers

    hf, info = transformers.Qwen3VLForConditionalGeneration.from_pretrained(
        path, dtype=torch.bfloat16, output_loading_info=True
    )
    bad = {k: sorted(info[k])[:5] for k in ("missing_keys", "unexpected_keys", "mismatched_keys") if info[k]}
    assert not bad, f"conditioner load key mismatch: {bad}"
    return hf
