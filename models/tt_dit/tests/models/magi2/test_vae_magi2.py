# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""MAGI-2 VAE modules on device vs the MAGI-2 reference modules, imported unmodified from $MAGI2_CODE
(SandAI-org/MAGI-2-preview @ f68a0f9; stubs listed in reference_shim_vae_magi2.py).

- TurboVAED video decoder (`turbo_vaed.TurboVAEDDecoder3d`, config TurboV3-Wan22-TinyShallow_7_7): two up blocks and
  the whole decoder on small latents with the real chunk lengths (8 latent frames first chunk, 9 middle chunk), bf16;
  the pipeline's output path (uint8 on device, pipelined reads of the kept frames, shards written on host) against
  the decoder's float output on the 4x8 mesh, bit-identical.
- Stable Audio Open Oobleck decoder (`sa_audio_vae.OobleckDecoder`): whole decoder, 16 and 33 latent frames on one
  chip, and split over the 4x8 mesh in time as the pipeline runs it; fp32 as upstream, asserted at the bf16 bars
  (ttnn's fp32 conv3d is not fp32-exact).
- Wan2.2 VAE encoder on one frame (`vae2_2.WanVAE_.encode`, i2v reference image): reuse check of tt_dit's
  `WanVaeEncoder2D(is_residual=True)` with a MAGI -> diffusers state-dict adapter, on the mesh, image size and device
  parameters of FIBO's in-tree test of that encoder (4x8 Galaxy, VAE submesh, 1024x1024). bf16-only encoder, lowered
  bars PCC 0.9998 / RMSE 2 %.

Weights are random and seeded, scaled like trained weights (std 1 / sqrt(fan_in)); the same state dict goes to both
sides.

Run: MAGI2_CODE=<magi2-code> pytest models/tt_dit/tests/models/magi2/test_vae_magi2.py (Blackhole Galaxy).
"""

from __future__ import annotations

import functools
import math
import re

import pytest
import torch
from loguru import logger

import ttnn
from models.tt_dit.models.audio_vae.oobleck_magi2 import OobleckDecoder
from models.tt_dit.models.vae.vae_turbo_magi2 import TurboVAEDDecoder, TurboVAEDUpBlock3D
from models.tt_dit.models.vae.vae_wan_2d import WanVaeEncoder2D, _patchify
from models.tt_dit.parallel.config import ParallelFactor, VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.pipelines.cfg import submesh_shape
from models.tt_dit.pipelines.fibo.pipeline_fibo import FiboPipelineConfig
from models.tt_dit.tests.models.magi2.reference_shim_vae_magi2 import import_reference
from models.tt_dit.utils import tensor
from models.tt_dit.utils.check import assert_quality
from models.tt_dit.utils.test import line_params_req_exact_devices

# Accuracy bars: bf16 modules PCC 0.9999 / RMSE 1 % of the reference's std; the floor (PCC 0.9998 / 2 %) only where a
# measurement shows the bf16 bar cannot be met.
BF16_PCC, BF16_RMSE = 0.9999, 0.01
FLOOR_PCC, FLOOR_RMSE = 0.9998, 0.02

# conv3d and the encoder's avg_pool2d reserve L1_SMALL.
ONE_CHIP = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [pytest.param((1, 1), {"l1_small_size": 32768}, id="1x1")], indirect=True
)
# The pipeline's whole mesh (the VAE's halo exchange runs over the fabric).
GALAXY_PARAMS = {**line_params_req_exact_devices, "l1_small_size": 32768}
GALAXY = pytest.mark.parametrize(
    ("mesh_device", "device_params"), [pytest.param((4, 8), GALAXY_PARAMS, id="4x8")], indirect=True
)

# sand-ai/MAGI-2-preview turbo_vae.json (TurboV3-Wan22-TinyShallow_7_7), keys the decoder reads.
TURBO_VAE_CONFIG = {
    "latent_channels": 48,
    "out_channels": 3,
    "decoder_block_out_channels": [64, 128, 256, 512],
    "decoder_layers_per_block": [2, 2, 2, 3, 3],
    "decoder_spatio_temporal_scaling": [False, True, True, True],
    "decoder_spatio_only": [False, True, False, False],
    "decoder_is_dw_conv": [False, False, False, False, False],
    "decoder_dw_kernel_size": 5,
    "decoder_causal": False,
    "patch_size": 2,
    "patch_size_t": 1,
    "resnet_norm_eps": 1e-06,
    "use_unpatchify": True,
}

# Stable Audio Open 1.0 pretransform decoder.
OOBLECK_CONFIG = {
    "out_channels": 2,
    "channels": 128,
    "latent_dim": 64,
    "c_mults": [1, 2, 4, 8, 16],
    "strides": [2, 4, 4, 8, 8],
    "final_tanh": False,
}

# Wan2.2 VAE as MAGI-2 builds it (vae2_2.Wan2_2_VAE defaults: c_dim 160, z_dim 48).
WAN22_ENCODER = {"dim": 160, "z_dim": 48, "dim_mult": [1, 2, 4, 4], "num_res_blocks": 2}
WAN22_TEMPORAL_DOWNSAMPLE = [False, True, True]


def _init_weights(module: torch.nn.Module, seed: int) -> None:
    """Seeded weights: convs std 1 / sqrt(fan_in), biases std 0.05, RMSNorm gains 1 +- 0.1, SnakeBeta log alpha / log
    beta std 0.3. Also overwrites zero-initialised reference layers (the Wan attention projection) so every path
    carries signal."""
    gen = torch.Generator().manual_seed(seed)
    randn = lambda shape: torch.randn(shape, generator=gen)
    with torch.no_grad():
        for m in module.modules():
            params = dict(m.named_parameters(recurse=False))
            if isinstance(m, torch.nn.ConvTranspose1d):
                fan_in = m.in_channels * m.kernel_size[0] / m.stride[0]
            elif isinstance(m, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d)):
                fan_in = m.in_channels // m.groups * math.prod(m.kernel_size)
            else:
                fan_in = None
            # weight_g after weight_v: it is set from the new v.
            for name in sorted(params, key=lambda n: n == "weight_g"):
                p = params[name]
                if name in ("weight", "weight_v") and fan_in is not None:
                    p.copy_(randn(p.shape) / math.sqrt(fan_in))
                elif name == "weight_g":
                    v = params["weight_v"]
                    p.copy_(v.flatten(1).norm(dim=1).view_as(p) * (1 + 0.05 * randn(p.shape)))
                elif name == "bias":
                    p.copy_(0.05 * randn(p.shape))
                elif name == "gamma":
                    p.copy_(1 + 0.1 * randn(p.shape))
                elif name in ("alpha", "beta"):
                    p.copy_(0.3 * randn(p.shape))
                else:
                    raise ValueError(f"no initialisation rule for {type(m).__name__}.{name}")


def _vae_parallel(mesh_device: ttnn.MeshDevice) -> dict:
    mesh_shape = tuple(mesh_device.shape)
    parallel_config = VaeHWParallelConfig(
        height_parallel=ParallelFactor(factor=mesh_shape[0], mesh_axis=0),
        width_parallel=ParallelFactor(factor=mesh_shape[1], mesh_axis=1),
    )
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    return {"mesh_device": mesh_device, "parallel_config": parallel_config, "ccl_manager": ccl_manager}


def _bthwc_mesh_axes(parallel_config: VaeHWParallelConfig) -> list[int | None]:
    return [None, None, parallel_config.height_parallel.mesh_axis, parallel_config.width_parallel.mesh_axis, None]


# ---------------------------------------------------------------- TurboVAED video decoder


@functools.cache
def _turbo_reference() -> torch.nn.Module:
    turbo_vaed = import_reference("turbo_vaed")
    c = TURBO_VAE_CONFIG
    ref = turbo_vaed.TurboVAEDDecoder3d(
        in_channels=c["latent_channels"],
        out_channels=c["out_channels"],
        block_out_channels=tuple(c["decoder_block_out_channels"]),
        spatio_temporal_scaling=tuple(c["decoder_spatio_temporal_scaling"]),
        layers_per_block=tuple(c["decoder_layers_per_block"]),
        patch_size=c["patch_size"],
        patch_size_t=c["patch_size_t"],
        resnet_norm_eps=c["resnet_norm_eps"],
        is_causal=c["decoder_causal"],
        decoder_is_dw_conv=tuple(c["decoder_is_dw_conv"]),
        decoder_dw_kernel_size=c["decoder_dw_kernel_size"],
        spatio_only=tuple(c["decoder_spatio_only"]),
        use_unpatchify=c["use_unpatchify"],
    ).eval()
    _init_weights(ref, seed=11)
    return ref


def _turbo_up_block_args(index: int) -> dict:
    """TurboVAEDUpBlock3D arguments of the decoder's up_blocks[index] (the reference reverses the config lists)."""
    c = TURBO_VAE_CONFIG
    widths = list(reversed(c["decoder_block_out_channels"]))
    layers = list(reversed(c["decoder_layers_per_block"]))
    scaling = list(reversed(c["decoder_spatio_temporal_scaling"]))
    only = list(reversed(c["decoder_spatio_only"]))
    return {
        "in_channels": widths[max(index - 1, 0)],
        "out_channels": widths[index],
        "num_layers": layers[index + 1],
        "eps": c["resnet_norm_eps"],
        "upsample": ("2d" if only[index] else "3d") if scaling[index] else None,
    }


@ONE_CHIP
@pytest.mark.parametrize(
    ("block", "frames_h_w", "is_first_chunk"),
    [
        pytest.param(1, (3, 16, 16), True, id="up1-512to256-upsample3d-first-chunk-3x16x16"),
        pytest.param(1, (3, 16, 16), False, id="up1-512to256-upsample3d-later-chunk-3x16x16"),
        pytest.param(2, (5, 16, 16), True, id="up2-256to128-upsample2d-5x16x16"),
    ],
)
@pytest.mark.timeout(300)
def test_turbo_vaed_up_block(mesh_device, block, frames_h_w, is_first_chunk):
    """One up block: channel-changing ResNet block (RMSNorm shortcut), upsampler, ResNet blocks with ReLU."""
    args = _turbo_up_block_args(block)
    ref = _turbo_reference().up_blocks[block]
    parallel = _vae_parallel(mesh_device)
    mesh_axes = _bthwc_mesh_axes(parallel["parallel_config"])

    tt_block = TurboVAEDUpBlock3D(**args, **parallel)
    tt_block.load_torch_state_dict(ref.state_dict())

    gen = torch.Generator().manual_seed(12)
    t, h, w = frames_h_w
    x = torch.randn(1, args["in_channels"], t, h, w, generator=gen)
    with torch.no_grad():
        expected = ref(x, is_first_chunk=is_first_chunk)

    x_tt = tensor.from_torch(
        x.permute(0, 2, 3, 4, 1), device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=mesh_axes
    )
    out_tt, _, _ = tt_block(x_tt, is_first_chunk, h, w)
    out = tensor.to_torch(out_tt, mesh_axes=mesh_axes)[..., : args["out_channels"]].float().permute(0, 4, 1, 2, 3)

    assert out.shape == expected.shape
    assert_quality(expected, out, pcc=BF16_PCC, relative_rmse=BF16_RMSE)


@ONE_CHIP
@pytest.mark.parametrize(
    ("latent_t_h_w", "is_first_chunk"),
    [
        # Production first chunk: first_chunk_size 7 + 1 right-context frame.
        pytest.param((8, 8, 8), True, id="first-chunk-8x8x8"),
        # Production middle chunk: step 7 + 1 left + 1 right context frame.
        pytest.param((9, 8, 8), False, id="middle-chunk-9x8x8"),
        # Non-square, W not a multiple of the tile.
        pytest.param((8, 6, 10), True, id="first-chunk-8x6x10"),
    ],
)
@pytest.mark.timeout(600)
def test_turbo_vaed_decoder(mesh_device, latent_t_h_w, is_first_chunk):
    """Whole decoder, every stage: conv_in, 3 mid ResNet blocks, up blocks with upsample3d, upsample3d, upsample2d and
    none, RMSNorm + SiLU, conv_out, unpatchify 2. bf16."""
    ref = _turbo_reference()
    tt_decoder = TurboVAEDDecoder.from_config(TURBO_VAE_CONFIG, **_vae_parallel(mesh_device))
    tt_decoder.load_torch_state_dict(ref.state_dict())

    gen = torch.Generator().manual_seed(13)
    t, h, w = latent_t_h_w
    z = torch.randn(1, TURBO_VAE_CONFIG["latent_channels"], t, h, w, generator=gen)
    with torch.no_grad():
        expected = ref(z, is_first_chunk=is_first_chunk)
    frames = 4 * t - 3 if is_first_chunk else 4 * t
    assert tuple(expected.shape) == (1, 3, frames, 16 * h, 16 * w), expected.shape

    out = tt_decoder(z, is_first_chunk=is_first_chunk)

    # The floor: ~30 bf16 convs in a chain. Each up block alone is 0.99998 / 0.7 %; the whole decoder measured
    # 0.99990 / 1.43 % at all three shapes.
    assert out.shape == expected.shape
    assert_quality(expected, out, pcc=FLOOR_PCC, relative_rmse=FLOOR_RMSE)


@GALAXY
@pytest.mark.timeout(600)
def test_turbo_vaed_async_frames(mesh_device):
    """The pipeline's output path (start_async: uint8 on device, non-blocking read of the kept frames, each device's
    shard unpatchified into the frames on host threads) against the decoder's float output turned into uint8 on host,
    on the 4x8 mesh at the test clip's latent (4 x 32 x 56, the 896x512 preview of 1 s): bit-identical."""
    from concurrent.futures import ThreadPoolExecutor

    tt_decoder = TurboVAEDDecoder.from_config(TURBO_VAE_CONFIG, **_vae_parallel(mesh_device))
    tt_decoder.load_torch_state_dict(_turbo_reference().state_dict())
    z = torch.randn(1, TURBO_VAE_CONFIG["latent_channels"], 4, 32, 56, generator=torch.Generator().manual_seed(14))

    expected = tt_decoder(z, is_first_chunk=True)[0].permute(1, 2, 3, 0).mul(0.5).add(0.5).clamp(0, 1).mul(255)
    expected = expected.to(torch.uint8)[2:11]
    out = torch.zeros_like(expected)
    finish = tt_decoder.start_async(z, is_first_chunk=True, keep=(2, 11))
    with ThreadPoolExecutor(max_workers=4) as pool:
        finish(out, pool)
    assert torch.equal(out, expected), f"{int((out != expected).sum())} of {out.numel()} values differ"


@pytest.mark.parametrize(
    ("mesh_device", "device_params"), [pytest.param((4, 8), {"l1_small_size": 32768}, id="4x8")], indirect=True
)
@pytest.mark.timeout(300)
def test_frames_uint8_device_exhaustive(mesh_device):
    """frames_uint8_device on every finite bf16 value (and both zeros, subnormals) against the host conversion
    ((y * 0.5 + 0.5).clamp(0, 1) * 255 in fp32, truncated): bit-identical on each of the decoder's 32 chips (input
    replicated). The conversion is elementwise, so this covers any decoder output. Then shard_frames_into (unpatchify
    of a uint8 shard) against the host unpatchify of a random raw output."""
    from models.tt_dit.models.vae.vae_turbo_magi2 import _unpatchify, frames_uint8_device, shard_frames_into

    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    y = bits.view(torch.bfloat16)
    y = y[y.isfinite()]
    n = y.numel()
    shape = (1, 2, 136, 240)  # (B, T, h, w * 12) as start_async reshapes the decoder output, 65280 values
    flat = torch.zeros(math.prod(shape), dtype=torch.bfloat16)
    flat[:n] = y
    x = flat.view(shape)
    expected = x.float().mul(0.5).add(0.5).clamp(0, 1).mul(255).to(torch.uint8)

    x_tt = ttnn.from_torch(x, device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16)
    out_tt = frames_uint8_device(x_tt)
    outs = ttnn.to_torch(out_tt, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))
    assert outs.dtype == torch.uint8 and outs.shape[0] == mesh_device.get_num_devices(), (outs.dtype, outs.shape)
    for d in range(outs.shape[0]):
        out = outs[d].reshape(-1)[:n]
        bad = (out != expected.view(-1)[:n]).nonzero().flatten()
        if bad.numel():
            idx = bad[:16]
            logger.error(f"chip {d}: mismatch at {bad.numel()} of {n}: y {y[idx].tolist()} device {out[idx].tolist()} "
                         f"host {expected.view(-1)[idx].tolist()}")  # fmt: skip
        assert bad.numel() == 0
    logger.info(f"frames_uint8_device identical to the host on all {n} finite bf16 values, {outs.shape[0]} chips")

    gen = torch.Generator().manual_seed(5)
    raw = (torch.randn(1, 3, 6, 5, 12, generator=gen) * 0.7).to(torch.bfloat16)  # (B, T, h, w, C p p)
    u8 = raw.float().mul(0.5).add(0.5).clamp(0, 1).mul(255).to(torch.uint8)
    ref = _unpatchify(u8.permute(0, 4, 1, 2, 3), 2)[0].permute(1, 2, 3, 0)  # (T, H, W, C)
    shard = u8.reshape(1, 3, 6, 60)
    got = torch.zeros_like(ref)
    shard_frames_into(shard[:, :, :3], got, 0, 0, 3, 5, 3, 2)  # two row shards, as two devices
    shard_frames_into(shard[:, :, 3:], got, 3, 0, 3, 5, 3, 2)
    assert torch.equal(got, ref)


# ---------------------------------------------------------------- Stable Audio Open (Oobleck) decoder


@pytest.mark.parametrize(
    ("mesh_device", "device_params", "frames"),
    [
        pytest.param((1, 1), {"l1_small_size": 32768}, 16, id="1x1-16-latent-frames"),
        pytest.param((1, 1), {"l1_small_size": 32768}, 33, id="1x1-33-latent-frames"),
        pytest.param((4, 8), GALAXY_PARAMS, 64, id="4x8-64-latent-frames"),
    ],
    indirect=["mesh_device", "device_params"],
)
@pytest.mark.timeout(600)
def test_oobleck_decoder(mesh_device, frames):
    """(1, 64, frames) latent -> (1, 2, 2048 frames) waveform, fp32 (upstream decodes in fp32); on the mesh also the
    time-split decode the pipeline runs (forward_chunked)."""
    sa_audio_vae = import_reference("sa_audio_vae")
    ref = sa_audio_vae.OobleckDecoder(use_snake=True, **OOBLECK_CONFIG).eval()
    _init_weights(ref, seed=21)
    # With unit-gain residual branches the activation std doubles per residual unit (15 units: ~100x), and
    # sin(alpha x) of a large x turns fp32 rounding into O(1) errors. Trained residual branches are small next to the
    # skip; scale each branch's last conv so the activations stay O(1).
    with torch.no_grad():
        for m in ref.modules():
            if isinstance(m, sa_audio_vae.ResidualUnit):
                m.layers[3].weight_g.mul_(0.25)

    tt_decoder = OobleckDecoder(mesh_device=mesh_device, **OOBLECK_CONFIG)
    tt_decoder.load_torch_state_dict(ref.state_dict())

    gen = torch.Generator().manual_seed(22)
    latent = torch.randn(1, OOBLECK_CONFIG["latent_dim"], frames, generator=gen)

    with torch.no_grad():
        expected = ref(latent)
    out = tt_decoder(latent)
    logger.info(f"reference waveform std {expected.std():.3e}, max |x| {expected.abs().max():.3e}")
    # The bf16 bars: ttnn's fp32 conv3d is not fp32-exact (~11-bit multiply without the hi/lo split, see
    # oobleck_magi2.py).
    assert out.shape == expected.shape
    assert_quality(expected, out, pcc=BF16_PCC, relative_rmse=BF16_RMSE)
    if mesh_device.get_num_devices() > 1:  # the pipeline's path: the clip split over the devices in time
        chunked = tt_decoder.forward_chunked(latent)
        assert chunked.shape == expected.shape
        assert_quality(expected, chunked, pcc=BF16_PCC, relative_rmse=BF16_RMSE)


# ---------------------------------------------------------------- Wan2.2 VAE encoder, one frame (i2v)


def _wan_encoder_state_to_diffusers(state: dict[str, torch.Tensor], *, num_res_blocks: int) -> dict[str, torch.Tensor]:
    """Original Wan2.2 VAE keys (MAGI's vae2_2.py) -> diffusers AutoencoderKLWan keys, which WanVaeEncoder2D loads.
    The decoder and post-quant conv are dropped."""
    resblock = (
        ("residual.0.", "norm1."),
        ("residual.2.", "conv1."),
        ("residual.3.", "norm2."),
        ("residual.6.", "conv2."),
        ("shortcut.", "conv_shortcut."),
    )
    top = (
        (r"^conv1\.", "quant_conv."),
        (r"^encoder\.conv1\.", "encoder.conv_in."),
        (r"^encoder\.head\.0\.", "encoder.norm_out."),
        (r"^encoder\.head\.2\.", "encoder.conv_out."),
        (r"^encoder\.middle\.0\.", "encoder.mid_block.resnets.0."),
        (r"^encoder\.middle\.1\.", "encoder.mid_block.attentions.0."),
        (r"^encoder\.middle\.2\.", "encoder.mid_block.resnets.1."),
    )
    down = lambda m: f"encoder.down_blocks.{m[1]}." + (
        f"resnets.{m[2]}." if int(m[2]) < num_res_blocks else "downsampler."
    )

    out = {}
    for key, value in state.items():
        if key.startswith(("decoder.", "conv2.")):
            continue
        for pattern, repl in top:
            key = re.sub(pattern, repl, key)
        key = re.sub(r"^encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.", down, key)
        for src, dst in resblock:
            key = key.replace(f".{src}", f".{dst}")
        out[key] = value
    return out


# As models/tt_dit/tests/models/fibo/test_vae_fibo.py::test_vae_encoder, the in-tree test of WanVaeEncoder2D
# (is_residual=True): Galaxy mesh, its device parameters, the VAE submesh and parallel config of the FIBO pipeline, and
# 1024x1024. The encoder hung on a (1, 1) mesh at 128x128.
@pytest.mark.parametrize("mesh_device", [pytest.param((4, 8), id="4x8")], indirect=True)
@pytest.mark.parametrize(
    "device_params",
    [{**line_params_req_exact_devices, "l1_small_size": 32768, "trace_region_size": 8000000}],
    indirect=True,
)
@pytest.mark.parametrize(("height", "width"), [pytest.param(1024, 1024, id="1-frame-1024x1024")])
# method="thread": a signal cannot interrupt a device wait; the thread method ends the process on a hang.
@pytest.mark.timeout(600, method="thread")
def test_wan22_encoder_single_frame(mesh_device, height, width):
    """i2v reference image -> latent mean (1, 48, h/16, w/16), before MAGI's mean/std normalisation."""
    vae2_2 = import_reference("vae2_2")
    # The decoder is unused by encode(); dec_dim 32 keeps it small.
    ref = vae2_2.WanVAE_(
        dec_dim=32, attn_scales=[], temporal_downsample=WAN22_TEMPORAL_DOWNSAMPLE, dropout=0.0, **WAN22_ENCODER
    ).eval()
    _init_weights(ref, seed=31)

    config = FiboPipelineConfig.default(mesh_shape=mesh_device.shape, edit=False)
    vae_device = mesh_device.create_submesh(submesh_shape(config.dit_parallel_config))
    parallel = {
        "parallel_config": config.vae_parallel_config,
        "ccl_manager": CCLManager(vae_device, num_links=config.num_links, topology=config.topology),
    }
    pc = parallel["parallel_config"]
    mesh_device = vae_device
    tt_encoder = WanVaeEncoder2D(
        base_dim=WAN22_ENCODER["dim"],
        z_dim=WAN22_ENCODER["z_dim"],
        dim_mult=WAN22_ENCODER["dim_mult"],
        num_res_blocks=WAN22_ENCODER["num_res_blocks"],
        temperal_downsample=WAN22_TEMPORAL_DOWNSAMPLE,
        in_channels=12,
        is_residual=True,
        parallel_config=pc,
        device=mesh_device,
        ccl_manager=parallel["ccl_manager"],
    )
    tt_encoder.load_torch_state_dict(
        _wan_encoder_state_to_diffusers(ref.state_dict(), num_res_blocks=WAN22_ENCODER["num_res_blocks"])
    )

    gen = torch.Generator().manual_seed(32)
    image = torch.rand(1, 3, 1, height, width, generator=gen) * 2 - 1
    with torch.no_grad():
        expected = ref.encode(image, scale=[0.0, 1.0])[:, :, 0]

    mesh_axes = [None, pc.height_parallel.mesh_axis, pc.width_parallel.mesh_axis, None]
    x_tt = tensor.from_torch(
        _patchify(image[:, :, 0], patch_size=2), device=mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_axes=mesh_axes
    )
    out = tensor.to_torch(tt_encoder.forward(x_tt), mesh_axes=mesh_axes).float().permute(0, 3, 1, 2)

    # The floor: the in-tree encoder is bf16-only (bf16 norm and conv islands); measured PCC 0.999854 / RMSE 1.71 %
    # at 1024x1024 against the fp32 reference.
    assert out.shape == expected.shape
    assert_quality(expected, out, pcc=FLOOR_PCC, relative_rmse=FLOOR_RMSE)
