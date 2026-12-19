# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Time the FLUX 3 Klein VAE decoder alone on a Wormhole Galaxy: real weights, a random latent of each served size,
one warmup decode then timed warm decodes."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn

from ....pipelines.flux3_klein.pipeline_flux3_klein import Flux3KleinPipeline
from ....utils import tensor
from ....utils.test import ring_params_4k, ring_params_8k

# KLEIN_FABRIC_8K=1 runs at Blackhole's 8 KB fabric packets, to profile the same test there.
RING_PARAMS = ring_params_8k if os.environ.get("KLEIN_FABRIC_8K") else ring_params_4k

RUNS = int(os.environ.get("KLEIN_VAE_RUNS", "3"))
LATENT_CHANNELS = 128
LATENT_SCALE = 16


@pytest.mark.timeout(3600)
@pytest.mark.parametrize("device_params", [{**RING_PARAMS, "l1_small_size": 65536}], indirect=True)
@pytest.mark.parametrize("mesh_device", [(4, 8)], indirect=True)
@pytest.mark.parametrize("size", [1024, 2048, 4096])
def test_vae_decode_wh(*, mesh_device: ttnn.MeshDevice, size: int) -> None:
    pipeline = Flux3KleinPipeline.create(mesh_device, models=("distilled",))
    vae, sp_axis = pipeline._vae, pipeline._sp_axis
    rows = (size // LATENT_SCALE) ** 2
    latent = torch.randn(1, rows, LATENT_CHANNELS, generator=torch.Generator().manual_seed(0))
    state = tensor.from_torch(latent, device=mesh_device, dtype=ttnn.float32, mesh_axes=[None, sp_axis, None])

    def decode(save: str | None = None) -> float:
        t0 = time.time()
        out = vae.decode(state, size=size)
        ttnn.synchronize_device(mesh_device)
        elapsed = time.time() - t0
        if save:
            torch.save(ttnn.to_torch(ttnn.get_device_tensors(out)[0]).float(), save)
        ttnn.deallocate(out)
        return elapsed

    logger.info(f"{size}: warmup decode {decode(os.environ.get('KLEIN_VAE_SAVE')):.3f} s")
    times = [decode() for _ in range(RUNS)]
    logger.info(f"RESULT vae decode {size}x{size}: median {statistics.median(times):.3f} s (runs {times})")
    ttnn.deallocate(state)
    pipeline.close()
