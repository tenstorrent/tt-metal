# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# =============================================================================
# Ideogram 4.0 pipeline glue. The denoise loop (CFG blend + Euler) is covered by
# the sampler + transformer tests and the text encode by the encoder test; this
# verifies the pipeline-specific NEW device computation:
#   * the decode tail: per-channel latent denorm -> 2x2 unpatch -> VAE decode,
#     end-to-end on device vs a torch reference (latent_norm + diffusers
#     AutoencoderKL.decode);
#   * the asymmetric-CFG velocity blend v = gw*v_cond + (1-gw)*v_uncond.
# =============================================================================

import pytest
import torch
from diffusers.models.autoencoders.autoencoder_kl import AutoencoderKL
from loguru import logger

import ttnn

from ....models.vae.vae_flux2 import Flux2VaeDecoder
from ....models.vae.vae_ideogram4 import Ideogram4VAEDecoder
from ....parallel.config import Flux2VaeParallelConfig, ParallelFactor, VAEParallelConfig
from ....parallel.manager import CCLManager
from ....pipelines.ideogram4.pipeline_ideogram4 import (
    Ideogram4DecodeStage,
    Ideogram4SizeFreeDecodeStage,
    cfg_blend,
    interleave_layer_taps,
    unpatchify_latent,
)
from ....reference.ideogram4.constants import QWEN3_VL_ACTIVATION_LAYERS
from ....reference.ideogram4.latent_norm import get_latent_norm
from ....utils import tensor
from ....utils.check import assert_quality
from ....utils.tensor import bf16_tensor
from ....utils.test import line_params, ring_params

Z_CHANNELS = 32
PATCH = 2


def test_llm_tap_interleave_feature_major() -> None:
    """Host-only: lock the 13-layer Qwen tap assembly to FEATURE-MAJOR (out[..., f*L + l] =
    taps[l][..., f]). This is the vendor order the real llm_cond_proj weights expect; a layer-major
    flip would silently scramble conditioning. Marks each tap l with the constant l so the index
    mapping is checkable without weights/device."""
    layers = len(QWEN3_VL_ACTIVATION_LAYERS)  # 13
    d, n = 4, 3  # tiny feature dim + seq for a fast host check
    taps = [torch.full((1, n, d), float(l)) for l in range(layers)]  # tap l is all-l
    out = interleave_layer_taps(taps)

    assert out.shape == (1, n, d * layers)
    # feature-major: the value at flat index f*layers + l must be tap l's marker (l)
    for f in range(d):
        for l in range(layers):
            assert out[0, 0, f * layers + l].item() == float(l), f"interleave not feature-major at f={f}, l={l}"


def _build_akl(torch_dtype):
    return (
        AutoencoderKL(
            in_channels=3,
            out_channels=3,
            latent_channels=Z_CHANNELS,
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            block_out_channels=(128, 256, 512, 512),
            layers_per_block=2,
            norm_num_groups=32,
        )
        .to(torch_dtype)
        .eval()
    )


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{"l1_small_size": 32768}], indirect=True)
@pytest.mark.parametrize(("grid_h", "grid_w"), [(16, 16)], ids=["256px"])
def test_pipeline_decode(*, mesh_device: ttnn.MeshDevice, grid_h: int, grid_w: int) -> None:
    """Decode tail end-to-end (latent denorm + 2x2 unpatch + VAE) vs torch reference."""
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16
    tokens = grid_h * grid_w

    akl = _build_akl(torch_dtype)
    parallel_config = VAEParallelConfig(tensor_parallel=ParallelFactor(factor=1, mesh_axis=1))
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    vae = Ideogram4VAEDecoder.from_torch(
        akl, mesh_device=mesh_device, parallel_config=parallel_config, ccl_manager=ccl_manager
    )
    stage = Ideogram4DecodeStage(vae, mesh_device=mesh_device, patch=PATCH)

    z = torch.randn(1, tokens, PATCH * PATCH * Z_CHANNELS, dtype=torch.float32)  # patchified latent

    # torch reference: denorm -> unpatch -> diffusers decode
    shift, scale = get_latent_norm()
    z_dn = (z * scale + shift).to(torch_dtype)
    z_nchw = unpatchify_latent(z_dn, grid_h=grid_h, grid_w=grid_w, patch=PATCH)
    with torch.no_grad():
        ref = akl.decode(z_nchw).sample

    out = stage.decode(bf16_tensor(z, device=mesh_device), grid_h=grid_h, grid_w=grid_w)

    logger.info(f"ideogram4 pipeline decode: {tokens} tokens -> image {grid_h*PATCH*8}x{grid_w*PATCH*8}")
    assert_quality(ref.float(), out.float(), pcc=0.99)


@pytest.mark.parametrize(
    ("mesh_device", "device_params"),
    [((2, 4), {**line_params, "l1_small_size": 65536}), ((4, 8), {**ring_params, "l1_small_size": 65536})],
    ids=["2x4", "4x8"],
    indirect=True,
)
def test_pipeline_decode_size_free(*, mesh_device: ttnn.MeshDevice) -> None:
    """Compares the size-independent decode stage (FLUX.2's decoder of the same autoencoder) with the
    torch reference at two sizes in a row, and checks that the second size builds no program."""
    torch.manual_seed(0)
    torch_dtype = torch.bfloat16
    akl = _build_akl(torch_dtype)
    shape = tuple(mesh_device.shape)
    h_axis = 1 if shape[1] >= shape[0] else 0
    ccl_manager = CCLManager(mesh_device, topology=ttnn.Topology.Linear)
    vae = Flux2VaeDecoder(
        z_channels=Z_CHANNELS,
        device=mesh_device,
        parallel_config=Flux2VaeParallelConfig.from_axes(mesh_device, h_axis=h_axis, w_axis=1 - h_axis),
        ccl_manager=ccl_manager,
    )
    bn = PATCH * PATCH * Z_CHANNELS
    vae.load_torch_state_dict(
        {**akl.state_dict(), "bn.running_mean": torch.zeros(bn), "bn.running_var": torch.ones(bn)}
    )
    stage = Ideogram4SizeFreeDecodeStage(vae, mesh_device=mesh_device, ccl_manager=ccl_manager, patch=PATCH)
    shift, scale = get_latent_norm()

    entries = []
    for grid_h, grid_w in [(32, 32), (24, 40)]:
        tokens = grid_h * grid_w
        z = torch.randn(1, tokens, PATCH * PATCH * Z_CHANNELS, dtype=torch.float32)
        z_nchw = unpatchify_latent((z * scale + shift).to(torch_dtype), grid_h=grid_h, grid_w=grid_w, patch=PATCH)
        with torch.no_grad():
            ref = akl.decode(z_nchw).sample.clamp(-1, 1)

        out = stage.decode(bf16_tensor(z, device=mesh_device), grid_h=grid_h, grid_w=grid_w)
        entries.append(mesh_device.num_program_cache_entries())

        logger.info(f"ideogram4 size-free decode: image {grid_h*PATCH*8}x{grid_w*PATCH*8}")
        assert out.shape == ref.shape
        assert_quality(ref.float(), out.float(), pcc=0.99)
    assert entries[1] == entries[0], f"the second size built {entries[1] - entries[0]} programs"


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
@pytest.mark.parametrize("device_params", [{}], indirect=True)
def test_pipeline_cfg_blend(*, mesh_device: ttnn.MeshDevice) -> None:
    """Asymmetric CFG: v = gw*v_cond + (1-gw)*v_uncond on device vs torch."""
    torch.manual_seed(0)
    gw = 7.0
    v_cond = torch.randn(1, 4096, 128, dtype=torch.float32)
    v_uncond = torch.randn(1, 4096, 128, dtype=torch.float32)
    ref = gw * v_cond + (1.0 - gw) * v_uncond

    out = cfg_blend(bf16_tensor(v_cond, device=mesh_device), bf16_tensor(v_uncond, device=mesh_device), gw)
    out_torch = tensor.to_torch(out, mesh_axes=[None, None, None])

    logger.info("ideogram4 pipeline CFG blend")
    assert_quality(ref, out_torch, pcc=0.999)
