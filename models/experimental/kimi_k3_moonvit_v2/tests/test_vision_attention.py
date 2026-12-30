# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: `TT_Vision_Attention` (ring attention over the 4-chip ring) against the reference
`blocks[layer].attention_qkvpacked` (`ring_layer.check_ring_layer`)."""

from __future__ import annotations

from models.experimental.kimi_k3_moonvit_v2.tests.common import CI, REAL, RING, SAMPLED_LAYERS, SYNTHETIC
from models.experimental.kimi_k3_moonvit_v2.tests.ring_layer import check_ring_layer
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    ATTENTION_GRIDS,
    BUCKET_IMAGES_ON_EVERY_CHIP,
    EACH_BUCKET,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import linear_kernel_config
from models.experimental.kimi_k3_moonvit_v2.tt.vision_attention import TT_Vision_Attention

RELATIVE_RMSE = 0.05


def check_vision_attention(mesh_device, config, reference, layer, bucket, grid, **kwargs) -> None:
    check_ring_layer(
        mesh_device,
        config,
        reference,
        layer,
        bucket,
        grid,
        tt_class=TT_Vision_Attention,
        reference_call=lambda block, *args: block.attention_qkvpacked(*args),
        state_prefixes=("wqkv.", "wo."),
        kernel_config=linear_kernel_config,
        relative_rmse=RELATIVE_RMSE,
        **kwargs,
    )


# In the medium and longest buckets ATTENTION_GRIDS fit in chip 0's rows, so chips 1-3 hold only padding there;
# `test_vision_attention_real_rows_from_each_chip` puts real rows on every chip.
@RING
@SYNTHETIC
@REAL
@SAMPLED_LAYERS
@EACH_BUCKET
@ATTENTION_GRIDS
def test_vision_attention(mesh_device, config, reference, bucket, grid, layer):
    check_vision_attention(mesh_device, config, reference, layer, bucket, grid, real_rows_from_each_chip=False)


@CI
@RING
@SYNTHETIC
@REAL
@SAMPLED_LAYERS
@BUCKET_IMAGES_ON_EVERY_CHIP
def test_vision_attention_real_rows_from_each_chip(mesh_device, config, reference, bucket, size, layer):
    """The ring in each bucket, on an image with real rows on every chip."""
    check_vision_attention(
        mesh_device,
        config,
        reference,
        layer,
        bucket,
        bucket_grid(bucket, size),
        real_rows_from_each_chip=True,
    )
