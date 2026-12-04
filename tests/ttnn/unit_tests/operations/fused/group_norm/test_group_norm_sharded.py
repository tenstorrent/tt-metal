# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
L1 BLOCK_SHARDED input, out of place and in place: even shards, ROW_MAJOR + TILE, bf16, weight / bias bf16 RM.

Covers the sharded geometry classes the kernels branch on:
  * TILE: the shard is the input ring (K = B), the output tiles are the output shard;
  * RM tile-wide slices (k = 1) and narrow slices (k = lcm(sw, 32) / sw = 2 / 4 sticks per virtual row);
  * N > 1 (gy / N shards per image, each image combines separately);
  * RM with K < B (tail resident, head re-tilized from the shard; the output shard is written tail-first);
  * the three model grids 8x8, 4x8, 4x4.
The output contract (BLOCK_SHARDED L1, identical shard spec, input layout, values; in place: the output is the
input's buffer) is checked by run_group_norm.
"""

import gc

import pytest
import torch
import ttnn

from tests.ttnn.unit_tests.operations.fused.group_norm.group_norm_test_utils import run_group_norm

pytestmark = pytest.mark.use_module_device

AXES = dict(
    dtype=ttnn.bfloat16,
    affine="gamma_beta",
    affine_dtype=ttnn.bfloat16,
    affine_layout=ttnn.ROW_MAJOR_LAYOUT,
    inplace=False,
)

CASES = [
    # (inputs, layout)
    pytest.param(((1, 1, 1024, 1280), 32, (8, 8)), ttnn.TILE_LAYOUT, id="tile_1024x1280_8x8"),
    pytest.param(((1, 1, 4096, 640), 32, (4, 8)), ttnn.TILE_LAYOUT, id="tile_4096x640_4x8"),
    pytest.param(((1, 1, 256, 640), 32, (4, 4)), ttnn.TILE_LAYOUT, id="tile_256x640_4x4"),
    pytest.param(((2, 1, 256, 1280), 32, (8, 8)), ttnn.TILE_LAYOUT, id="tile_2x256x1280_8x8"),
    pytest.param(((1, 1, 1024, 768), 32, (8, 8)), ttnn.TILE_LAYOUT, id="tile_1024x768_8x8"),
    pytest.param(((1, 1, 1024, 1280), 32, (8, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_1024x1280_8x8"),
    pytest.param(((1, 1, 4096, 320), 32, (8, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_4096x320_8x8_k4"),
    pytest.param(((1, 1, 4096, 384), 32, (8, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_4096x384_8x8_k2"),
    pytest.param(((1, 1, 4096, 960), 32, (8, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_4096x960_8x8_w15"),
    pytest.param(((2, 1, 1024, 640), 32, (4, 8)), ttnn.ROW_MAJOR_LAYOUT, id="rm_2x1024x640_4x8"),
    pytest.param(
        ((1, 1, 256, 640), 32, (4, 4)), ttnn.ROW_MAJOR_LAYOUT, id="rm_256x640_4x4", marks=pytest.mark.merge_gate
    ),
]


@pytest.mark.parametrize("inputs, layout", CASES)
def test_sharded_oop(device, inputs, layout):
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=layout, **AXES)


@pytest.mark.parametrize("inputs, layout", CASES)
def test_sharded_inplace(device, inputs, layout):
    """inplace=True: the result overwrites the input shard (TILE: tile i packed over tile i; RM: each chunk
    untilized over the rows it was tilized from)."""
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=layout, **{**AXES, "inplace": True})


# 8x8 RM shards too large for a resident ring with the default plan (Blackhole L1). The resident ring is as large as
# the shard, so the regime depends on how many shards share L1. In place: 20480x1280 keeps a partial tail (K = 9 of
# B = 16 chunks), 30720x1280 streams every chunk (K = 0). Out of place the output shard also takes L1: 20480x1280 no
# longer fits at all, and 12800x1280 keeps a partial tail (K = 5 of B = 10).
RM_PARTIAL = pytest.param(((1, 1, 20480, 1280), 32, (8, 8)), {"partial"}, id="partial")
RM_PARTIAL_OOP = pytest.param(((1, 1, 12800, 1280), 32, (8, 8)), {"partial"}, id="partial")
RM_STREAM = pytest.param(((1, 1, 30720, 1280), 32, (8, 8)), {"stream"}, id="stream_only")


def _run_rm_partial_residency(device, assert_inputs_regime, inputs, regime, inplace):
    # These shards take over half of each core's L1, so the previous case's output shard must be freed before this
    # case allocates its input.
    gc.collect()
    axes = {**AXES, "inplace": inplace}
    assert_inputs_regime(
        regime,
        inputs,
        dtype=axes["dtype"],
        layout=ttnn.ROW_MAJOR_LAYOUT,
        affine_dtype=axes["affine_dtype"],
        affine_layout=axes["affine_layout"],
        inplace=inplace,
    )
    torch.manual_seed(0)
    run_group_norm(inputs, device=device, layout=ttnn.ROW_MAJOR_LAYOUT, **axes)


@pytest.mark.parametrize("inputs, regime", [RM_PARTIAL_OOP])
def test_sharded_rm_partial_residency(device, assert_inputs_regime, inputs, regime):
    """RM with K < B: the head chunks are re-tilized from the shard in pass 2 and the output shard is written
    tail-first behind head-skip credits."""
    _run_rm_partial_residency(device, assert_inputs_regime, inputs, regime, inplace=False)


# Wormhole's L1 cannot hold the static CBs for the 1280-channel stream shard beside the 8x8 block shards;
# 1152 channels fits.
WH_INPLACE_INPUTS = {((1, 1, 30720, 1280), 32, (8, 8)): ((1, 1, 30720, 1152), 32, (8, 8))}


@pytest.mark.parametrize("inputs, regime", [RM_PARTIAL, RM_STREAM])
def test_sharded_rm_partial_residency_inplace(device, assert_inputs_regime, inputs, regime):
    """In place with K < B: the tail is written over rows tilized in pass 1, and each head chunk is re-tilized from
    the shard right before its rows are overwritten."""
    if device.arch() == ttnn.device.Arch.WORMHOLE_B0:
        inputs = WH_INPLACE_INPUTS.get(inputs, inputs)
    _run_rm_partial_residency(device, assert_inputs_regime, inputs, regime, inplace=True)
