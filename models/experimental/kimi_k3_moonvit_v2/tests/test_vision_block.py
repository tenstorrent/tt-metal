# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Vision_Block` against each reference block (`ring_layer.check_ring_layer`). The block's
input is the fp32 residual stream."""

from __future__ import annotations

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import CI, REAL, RING, SAMPLED_LAYERS, SYNTHETIC
from models.experimental.kimi_k3_moonvit_v2.tests.ring_layer import check_ring_layer
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_ATTENTION_GRIDS,
    BUCKET_IMAGES_ON_EVERY_CHIP,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.vision_block import TT_Vision_Block

RELATIVE_RMSE = 0.006


def check_vision_block(mesh_device, config, reference, layer, bucket, grid, **kwargs) -> None:
    check_ring_layer(
        mesh_device,
        config,
        reference,
        layer,
        bucket,
        grid,
        tt_class=TT_Vision_Block,
        reference_call=lambda block, x, cu_seqlens, max_seqlen, rope: block(
            x, cu_seqlens, max_seqlen, rope_freqs_cis=rope
        ),
        input_dtype=ttnn.float32,
        input_memory_config=bucket.op_configs.memory_configs.residual,
        relative_rmse=RELATIVE_RMSE,
        **kwargs,
    )


@RING
@SYNTHETIC
@REAL
@SAMPLED_LAYERS
@BUCKET_ATTENTION_GRIDS
def test_vision_block(mesh_device, config, reference, bucket, grid, layer):
    check_vision_block(mesh_device, config, reference, layer, bucket, grid, real_rows_from_each_chip=False)


@CI
@RING
@SYNTHETIC
@REAL
@SAMPLED_LAYERS
@BUCKET_IMAGES_ON_EVERY_CHIP
def test_vision_block_real_rows_from_each_chip(mesh_device, config, reference, bucket, size, layer):
    """The ring in each bucket, on an image with real rows on every chip."""
    check_vision_block(
        mesh_device,
        config,
        reference,
        layer,
        bucket,
        bucket_grid(bucket, size),
        real_rows_from_each_chip=True,
    )
