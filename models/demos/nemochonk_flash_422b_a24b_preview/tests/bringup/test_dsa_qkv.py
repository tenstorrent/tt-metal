# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Check the actual host BFP8_B packing before running either DSA projection."""

import os

import pytest
import torch

import ttnn
from models.demos.nemochonk_flash_422b_a24b_preview.reference.model import NemoChonkReference
from models.demos.nemochonk_flash_422b_a24b_preview.tt.dsa_attention import qkv_columns
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig


def _stored(t):
    packed = ttnn.from_torch(t.contiguous(), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat8_b)
    assert packed.storage_type() == ttnn.StorageType.HOST
    return ttnn.to_torch(packed).float().as_subclass(torch.Tensor)


@pytest.mark.parametrize("layer", FlashConfig.DSA_LAYERS)
def test_qkv_shards_have_identical_weights(layer, request):
    ref = NemoChonkReference(
        {"paths.hf": os.environ["M5_CHECKPOINT"], "reference.weight_dtype": "bfloat16"}, layers=[layer]
    )
    request.addfinalizer(ref.ckpt.close)
    weights = [ref.w[layer][f"attention.{name}.weight"] for name in ("wq", "wv", "wk")]
    original = torch.cat(weights, dim=0).T
    rows = torch.cat([_stored(shard) for shard in original.chunk(4, dim=0)], dim=0)
    columns = [_stored(shard) for shard in qkv_columns(*weights).T.chunk(4, dim=1)]
    # Invert the two all-to-alls separately. Changing the packing axis
    # must not change which values share a BFP8_B exponent.
    restored = torch.cat([w[:, :2048] for w in columns] + [w[:, 2048:] for w in columns], dim=1)
    assert torch.equal(rows, restored)
    x = torch.randn(32, 5632, generator=torch.Generator().manual_seed(612 + layer), dtype=torch.bfloat16).float()
    local = [x @ w for w in columns]
    projected = torch.cat([out[:, :2048] for out in local] + [out[:, 2048:] for out in local], dim=1)
    for actual, expected in zip(projected.split([8192, 256, 256], dim=1), weights, strict=True):
        reference = x @ expected.T.float()
        assert (actual - reference).norm() / reference.norm() <= 0.10
