# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""FLUX 3 Klein VAE on a Galaxy against the torch VAE: the decoder at each served size, and the reference encoder on
references of many shapes. After the pipeline's warm-up encodes, the warmed shapes and any shape from
MIN_ZERO_PROGRAM_SIDE (720 px) per side compile nothing; a smaller shape compiles on its first encode only."""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch
from loguru import logger
from PIL import Image

import ttnn

from ....models.vae.vae_flux3_klein import PATCH, SCALE, SUBFOLDER, WARMUP_REFERENCE_SIZES, Flux3KleinVae
from ....parallel.manager import CCLManager
from ....pipelines.flux3_klein.pipeline_flux3_klein import prepare_multi_reference, prepare_reference
from ....pipelines.flux3_klein.weights_flux3_klein import resolve_weights_dir
from ....utils import tensor
from ....utils.test import ring_params_8k

# (width, height) before prepare_reference: the smallest reference, rows that split over the devices and rows that do
# not, wide and tall 4 MP ones, and small ones the warm-up does not run. From MIN_ZERO_PROGRAM_SIDE per side a
# reference builds no programs, even on its first encode; a smaller one may build them on its first encode only (the
# group norm's grid follows the rows per device below its shared range: 256 x 256 builds 4, 512 x 384 builds 3).
REFERENCE_SIZES = (
    (64, 64),
    (1000, 750),
    (1024, 1024),
    (1280, 960),
    (720, 1280),
    (720, 720),
    (2048, 2048),
    (2720, 1536),
    (1530, 2720),
    (2560, 1600),
    (128, 64),
    (256, 256),
    (512, 384),
)
# (width, height) before prepare_multi_reference, which has no minimum side: a reference below the warmed 64x64
MULTI_REFERENCE_SIZES = ((16, 16),)
DECODE_SIZES = (1024, 2048)
MIN_ZERO_PROGRAM_SIDE = 720
SP_AXIS = 1
# Rows past the image's in a decode state, as the DiT pads its sequence to whole tiles per device
SP_PADDING_ROWS = 8 * 32


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.corrcoef(torch.stack([a.float().flatten(), b.float().flatten()]))[0, 1].item()


def _pattern(width: int, height: int) -> Image.Image:
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    rgb = np.stack([x / width, y / height, 0.5 + 0.5 * np.sin(x / 7.0) * np.cos(y / 11.0)], axis=-1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


@pytest.fixture
def klein_vae(mesh_device: ttnn.MeshDevice):
    from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2

    snapshot = resolve_weights_dir("distilled")
    ccl = CCLManager(mesh_device=mesh_device, num_links=2, topology=ttnn.Topology.Ring)
    vae = Flux3KleinVae(
        snapshot, device=mesh_device, ccl_manager=ccl, dit_ccl_manager=ccl, dit_sp_axis=SP_AXIS, sizes=DECODE_SIZES
    )
    yield vae, AutoencoderKLFlux2.from_pretrained(str(snapshot), subfolder=SUBFOLDER).eval()
    vae.deallocate_weights()


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [{**ring_params_8k, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_vae_reference_encode(*, mesh_device: ttnn.MeshDevice, klein_vae) -> None:
    vae, torch_vae = klein_vae
    for size in WARMUP_REFERENCE_SIZES:
        vae.encode(Image.new("RGB", size))
    failures = []
    for size in WARMUP_REFERENCE_SIZES:
        programs = mesh_device.num_program_cache_entries()
        vae.encode(Image.new("RGB", size))
        if new_programs := mesh_device.num_program_cache_entries() - programs:
            failures.append(f"warmed {size}: {new_programs} new programs")

    cases = [(size, prepare_reference) for size in REFERENCE_SIZES]
    cases += [(size, prepare_multi_reference) for size in MULTI_REFERENCE_SIZES]
    for size, prepare in cases:
        image = prepare(_pattern(*size))
        ttnn.synchronize_device(mesh_device)
        programs = mesh_device.num_program_cache_entries()
        t0 = time.perf_counter()
        tokens = vae.encode(image)
        ttnn.synchronize_device(mesh_device)
        seconds = time.perf_counter() - t0
        first_use = mesh_device.num_program_cache_entries() - programs
        vae.encode(image)
        new_programs = mesh_device.num_program_cache_entries() - programs - first_use

        x = torch.from_numpy(np.asarray(image)).float().permute(2, 0, 1)[None] / 127.5 - 1.0
        with torch.no_grad():
            mean = torch_vae.encode(x).latent_dist.mean.permute(0, 2, 3, 1)
        b, h, w, c = mean.shape
        expected = mean.reshape(b, h // PATCH, PATCH, w // PATCH, PATCH, c).permute(0, 1, 3, 5, 2, 4)
        expected = (expected.flatten(3).flatten(1, 2)[0] - vae._bn_mean) / vae._bn_std
        assert tokens.shape == expected.shape
        pcc = _pcc(tokens, expected)
        tag = f"{size} -> {image.size}"
        logger.info(
            f"ENCODE {tag}: first use {first_use}, then new programs {new_programs}, pcc {pcc:.5f}, encode {seconds:.3f} s"
        )
        if first_use and min(image.size) >= MIN_ZERO_PROGRAM_SIDE:
            failures.append(f"{tag}: {first_use} new programs on the first encode")
        if new_programs:
            failures.append(f"{tag}: {new_programs} new programs on the second encode")
        if pcc < 0.995:
            failures.append(f"{tag}: pcc {pcc:.5f} vs the torch encoder")
    assert not failures, "\n".join(failures)


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [{**ring_params_8k, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
def test_vae_decode(*, mesh_device: ttnn.MeshDevice, klein_vae, expect_error) -> None:
    vae, torch_vae = klein_vae
    torch.manual_seed(0)
    failures = []
    for size in DECODE_SIZES:
        side = size // (SCALE * PATCH)
        latents = torch.randn(1, side * side, 128)
        state = tensor.from_torch(latents, device=mesh_device, dtype=ttnn.float32, mesh_axes=[None, SP_AXIS, None])
        vae.decode(state, size=size)
        ttnn.synchronize_device(mesh_device)
        programs = mesh_device.num_program_cache_entries()
        t0 = time.perf_counter()
        out = vae.decode(state, size=size)
        ttnn.synchronize_device(mesh_device)
        seconds = time.perf_counter() - t0
        new_programs = mesh_device.num_program_cache_entries() - programs
        image = tensor.to_torch(out, mesh_axes=[None, vae.h_axis, vae.w_axis, None])

        z = latents * vae._bn_std + vae._bn_mean
        z = z.reshape(1, side, side, -1, PATCH, PATCH).permute(0, 3, 1, 4, 2, 5).reshape(1, -1, side * 2, side * 2)
        with torch.no_grad():
            expected = torch_vae.decode(z).sample.permute(0, 2, 3, 1)
        assert image.shape == expected.shape == (1, size, size, 3)
        pcc = _pcc(image, expected)
        logger.info(f"DECODE {size}: new programs {new_programs}, pcc {pcc:.5f}, decode {seconds:.3f} s")
        if new_programs:
            failures.append(f"{size}: {new_programs} new programs on the second decode")
        if pcc < 0.99:
            failures.append(f"{size}: pcc {pcc:.5f} vs the torch decoder")

    # A state that carries the DiT's sequence-parallel padding rows after the image's decodes to the same image.
    padded = torch.cat([latents, torch.randn(1, SP_PADDING_ROWS, latents.shape[2])], dim=1)
    state = tensor.from_torch(padded, device=mesh_device, dtype=ttnn.float32, mesh_axes=[None, SP_AXIS, None])
    padded_image = tensor.to_torch(vae.decode(state, size=size), mesh_axes=[None, vae.h_axis, vae.w_axis, None])
    if not torch.equal(padded_image, image):
        failures.append(f"{size}: the state with {SP_PADDING_ROWS} padding rows decodes to a different image")
    # A size whose latent patches do not split over the mesh is refused.
    with expect_error(ValueError, "do not split over"):
        vae.decode(state, size=size + SCALE * PATCH)
    assert not failures, "\n".join(failures)
