# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn

from ....pipelines.wan.pipeline_wan_i2v import interleave_model_input, latent_scatter_matrix, scatter_condition
from ....utils.tensor import from_torch, to_torch

NUM_PATCHES = 4  # Wan 2.2's patch size (1, 2, 2)
Z_DIM = 16
COND_CHANNELS = 20  # the 4 mask channels and the 16 of the encoded image
CHANNELS = Z_DIM + COND_CHANNELS


@pytest.mark.parametrize("mesh_device", [(1, 1)], indirect=True)
def test_interleave_model_input(*, mesh_device: ttnn.MeshDevice) -> None:
    """Checks that the I2V model input built with a 0/1 matrix matmul exactly equals the concat of
    each patch's latent and condition channels, and that all sequence lengths share programs."""
    torch.manual_seed(0)
    scatter = from_torch(latent_scatter_matrix(NUM_PATCHES, Z_DIM, CHANNELS), device=mesh_device)
    compute_kernel_config = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    entries = []
    for n in (3264, 1024, 8160):
        latents = torch.randn(1, 1, n, NUM_PATCHES * Z_DIM)
        cond = torch.randn(1, 1, n, NUM_PATCHES * COND_CHANNELS)

        out = interleave_model_input(
            from_torch(latents, device=mesh_device, dtype=ttnn.float32),
            from_torch(scatter_condition(cond, NUM_PATCHES, Z_DIM), device=mesh_device),
            scatter,
            mesh_device=mesh_device,
            compute_kernel_config=compute_kernel_config,
        )

        expected = torch.cat(
            [
                latents.bfloat16().unflatten(-1, (NUM_PATCHES, Z_DIM)),
                cond.bfloat16().unflatten(-1, (NUM_PATCHES, COND_CHANNELS)),
            ],
            dim=-1,
        ).flatten(-2)
        assert torch.equal(to_torch(out).bfloat16(), expected), f"mismatch at {n} rows"
        entries.append(mesh_device.num_program_cache_entries())

    assert entries[1:] == entries[:1] * (len(entries) - 1), f"program cache entries after each length: {entries}"
