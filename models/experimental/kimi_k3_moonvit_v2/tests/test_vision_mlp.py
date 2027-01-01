# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Vision_MLP` against the reference `blocks[layer].mlp`, which runs on the CPU."""

from __future__ import annotations

import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    REAL,
    SAMPLED_LAYERS,
    random_tensor,
    assert_quality,
    one_chip_config,
    P150,
    SIMULATOR,
    ChipRows,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_PATCH_COUNTS,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import linear_kernel_config
from models.experimental.kimi_k3_moonvit_v2.tt.vision_mlp import TT_Vision_MLP

RELATIVE_RMSE = 0.005


def check_vision_mlp(mesh_device, config, reference, layer, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`ChipRows`)."""
    linear_config = linear_kernel_config(mesh_device)
    tt = TT_Vision_MLP(one_chip_config(config), mesh_device=mesh_device, compute_kernel_config=linear_config)
    tt.load_torch_state_dict(reference.vision_tower.encoder.blocks[layer].mlp.state_dict())

    ((_, h, w),) = grid
    rows = ChipRows(h * w, bucket.padded_length)
    x = random_tensor(h * w, config.hidden_size)
    with torch.no_grad():
        golden = reference.vision_tower.encoder.blocks[layer].mlp(rows.real_rows(x))

    # The MLP reads its norm's output from L1 (vision_block.py).
    out = tt(ttnn.to_memory_config(rows.shard(x, mesh_device), ttnn.L1_MEMORY_CONFIG), bucket.op_configs)
    assert_quality(golden, rows.gather(out, mesh_device), relative_rmse=RELATIVE_RMSE)


@P150
@SYNTHETIC
@REAL
@SAMPLED_LAYERS
@BUCKET_PATCH_COUNTS
def test_vision_mlp(mesh_device, config, reference, bucket, size, layer):
    check_vision_mlp(mesh_device, config, reference, layer, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_vision_mlp_small(mesh_device, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_vision_mlp(mesh_device, config, reference, 0, SIMULATOR_BUCKET, SIMULATOR_GRID)
