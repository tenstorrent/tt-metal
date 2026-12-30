# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Patch_Embed` against the reference `patch_embed`, on the window-ordered, padded rows
`host_prep.prepare_host_inputs` builds for the model."""

from __future__ import annotations

import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    assert_quality,
    one_chip_config,
    ChipRows,
    P150,
    SIMULATOR,
    random_patches,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_IMAGES,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import compute_kernel_config
from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.tt.patch_embed import TT_Patch_Embed

RELATIVE_RMSE = 0.005


def check_patch_embed(mesh_device, config, reference, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`ChipRows`)."""
    tt = TT_Patch_Embed(
        one_chip_config(config),
        mesh_device=mesh_device,
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    tt.load_torch_state_dict(reference.vision_tower.patch_embed.state_dict())

    pixels, grid_thws = random_patches(config, grid)
    ((t, h, w),) = grid
    with torch.no_grad():
        golden = reference.vision_tower.patch_embed(pixels.to(torch.bfloat16), grid_thws)
    golden = host_prep.to_window_order(golden, t, h, w, config.merge_kernel_size)

    host = host_prep.prepare_host_inputs(config, tt.pos_emb_weight, pixels, grid_thws, bucket.padded_length)
    rows = ChipRows(t * h * w, bucket.padded_length)
    patches = rows.shard(host["patches"], mesh_device, layout=ttnn.ROW_MAJOR_LAYOUT)
    out = tt(patches, rows.shard(host["pos_emb"], mesh_device, ttnn.float32), bucket.op_configs)
    assert_quality(rows.real_rows(golden), rows.gather(out, mesh_device), relative_rmse=RELATIVE_RMSE)


@P150
@SYNTHETIC
@BUCKET_IMAGES
def test_patch_embed(mesh_device, config, reference, bucket, size):
    check_patch_embed(mesh_device, config, reference, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_patch_embed_small(mesh_device, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_patch_embed(mesh_device, config, reference, SIMULATOR_BUCKET, SIMULATOR_GRID)
