# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Ming-Image VAE decoder (AutoencoderKLQwenImage, RGBA) on a 4x8 Blackhole Galaxy, in the pipeline's layout, against
the diffusers decoder in fp32 (MING_REFERENCE/cpu-vae): a real image encoded by the reference encoder and a
unit-normal latent, as scaled latents [1, 16, n, n]. Gated on the decoded image (all 4 channels); the uint8 pixel
difference and the warm decode time are reported.
"""

from __future__ import annotations

import json
import time

import pytest
from loguru import logger

import ttnn
from models.tt_dit.models.vae.vae_ming_image import MingVaeDecoderAdapter
from models.tt_dit.parallel.config import VaeHWParallelConfig
from models.tt_dit.parallel.manager import CCLManager
from models.tt_dit.tests.models.ming_image.common import (
    DEVICE_PARAMS,
    MESH_SHAPE,
    SP_AXIS,
    TP_AXIS,
    Checks,
    load,
    reference_dir,
    weights_dir,
)
from models.tt_dit.utils import tensor as tensor_utils


@pytest.mark.parametrize(("mesh_device", "device_params"), [(MESH_SHAPE, DEVICE_PARAMS)], indirect=True, ids=["4x8"])
@pytest.mark.parametrize("latent_size", [256, 128], ids=["2048px", "1024px"])
def test_vae_decoder(mesh_device: ttnn.MeshDevice, latent_size: int) -> None:
    ref = reference_dir("cpu-vae")
    files = {e["name"] for e in json.loads((ref / "manifest.json").read_text())["entries"]}
    cases = [c for c in ("image", "randn") if f"{c}_{latent_size}_image" in files]
    assert cases, f"no reference decodes for latent size {latent_size} in {ref}"
    checks = Checks(f"vae_{8 * latent_size}px")

    vae = MingVaeDecoderAdapter(
        vae_dir=weights_dir() / "vae",
        parallel_config=VaeHWParallelConfig.from_axes(mesh_device, h_axis=TP_AXIS, w_axis=SP_AXIS),
        ccl_manager=CCLManager(mesh_device, num_links=2, topology=ttnn.Topology.Linear),
    )
    for case in cases:
        latents = load(ref, f"{case}_{latent_size}_latents").float()
        expected = load(ref, f"{case}_{latent_size}_image").float()
        out = vae.decode(latents)
        assert out.shape == expected.shape, f"{out.shape} != {expected.shape}"
        checks(case, expected, out, rrmse=0.15)  # the bar of the Ideogram 4 VAE test
        u8 = lambda x: ((x / 2 + 0.5).clamp(0, 1) * 255).round()  # noqa: E731
        diff = (u8(expected) - u8(out)).abs()
        logger.info(f"{case}: uint8 pixels mean abs diff {diff.mean().item():.4f}, max {diff.max().item():.0f}")

    latents = load(ref, f"{cases[0]}_{latent_size}_latents").float()
    tt_latents = tensor_utils.from_torch(
        latents.permute(0, 2, 3, 1), device=mesh_device, dtype=ttnn.float32, mesh_axes=vae.latents_mesh_axes
    )
    times = []
    for _ in range(2):
        ttnn.synchronize_device(mesh_device)
        t = time.time()
        vae.decode_device(tt_latents)
        ttnn.synchronize_device(mesh_device)
        times.append(time.time() - t)
    logger.info(f"VAE decode {8 * latent_size}px: warm {min(times) * 1000:.1f} ms (device in, device out)")
    checks.finish()
