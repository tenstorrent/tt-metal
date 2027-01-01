# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: each `Linear` of the model, built by its production module (block sizes, op, kernel
config, output dtype, output memory config and activation as in the model), against the reference `nn.Linear` at the row
count it sees in the model."""

from __future__ import annotations

from operator import attrgetter

import pytest
import torch
import torch.nn.functional as F

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    random_tensor,
    assert_quality,
    one_chip_config,
    ChipRows,
    P150,
    SIMULATOR,
    random_patches,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_PATCH_COUNTS,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tests import host_prep
from models.experimental.kimi_k3_moonvit_v2.tt.linear import Linear
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import compute_kernel_config, resolve_parallel
from models.experimental.kimi_k3_moonvit_v2.tt.patch_embed import TT_Patch_Embed
from models.experimental.kimi_k3_moonvit_v2.tt.projector import TT_Projector
from models.experimental.kimi_k3_moonvit_v2.tt.vision_block import TT_Vision_Block

# Per-layer linears, by their field of the bucket's `OpConfigs`: reference path under `vision_tower.encoder.blocks.0`
# and path in `TT_Vision_Block`. They see every patch.
ENCODER_LINEARS = {
    "wqkv": ("wqkv", "attention.wqkv"),
    "wo": ("wo", "attention.wo"),
    "mlp_fc0": ("mlp.fc0", "mlp.fc0"),
    "mlp_fc1": ("mlp.fc1", "mlp.fc1"),
}
EACH_ENCODER_LINEAR = pytest.mark.parametrize("name", ENCODER_LINEARS)
# Projector linears, by their field of the bucket's `OpConfigs`: reference path and path in `TT_Projector`. They see
# merged tokens, a quarter of the rows.
PROJECTOR_LINEARS = {
    "projector_fc0": ("mm_projector.proj.0", "fc0"),
    "projector_fc1": ("mm_projector.proj.2", "fc1"),
}
EACH_PROJECTOR_LINEAR = pytest.mark.parametrize("name", PROJECTOR_LINEARS)

# The linears' outputs, by their field of the bucket's `MemoryConfigs`.
OUTPUT_MEMORY_CONFIGS = {
    "wqkv": "qkv",
    "wo": "residual_updates",
    "mlp_fc0": "mlp_hidden",
    "mlp_fc1": "residual_updates",
    "projector_fc0": "projector_hidden",
    "projector_fc1": "projector_output",
}
# The inputs of wo and fc1, by their field of the bucket's `MemoryConfigs`. wqkv and fc0 read their norm's output from
# L1 in every bucket (vision_block.py).
ENCODER_INPUT_MEMORY_CONFIGS = {"wo": "merged_heads", "mlp_fc1": "mlp_hidden"}

RELATIVE_RMSE = 0.003
PATCH_EMBED_RELATIVE_RMSE = 0.004

# Reference GELU for each `Linear.activation_fn`.
_GELU_APPROXIMATION = {"gelu": "none", "gelu_tanh": "tanh"}


def check_linear(
    mesh_device, tt: Linear, torch_linear, rows: ChipRows, op_configs, name, input_memory_config: ttnn.MemoryConfig
) -> None:
    """`tt` is the production module's linear, `name` in `op_configs`, run with the bucket's blocks and output memory
    config; its activation, if any, is applied to the golden too. `input_memory_config` is where its input sits in the
    model."""
    tt.load_torch_state_dict(torch_linear.state_dict())

    x = random_tensor(rows.n, torch_linear.in_features)
    with torch.no_grad():
        golden = torch_linear(rows.real_rows(x))
        if tt.activation_fn is not None:
            golden = F.gelu(golden, approximate=_GELU_APPROXIMATION[tt.activation_fn])

    blocks = getattr(op_configs, name)
    memory_config = getattr(op_configs.memory_configs, OUTPUT_MEMORY_CONFIGS[name])
    out = tt(ttnn.to_memory_config(rows.shard(x, mesh_device), input_memory_config), blocks, memory_config)
    if tt.output_chunks is None:
        actual = rows.gather(out, mesh_device)
    else:
        # The output's columns in `output_chunks` tensors, in order (wqkv: q, k, v).
        actual = torch.cat([rows.gather(chunk, mesh_device) for chunk in out], dim=-1)
    assert_quality(golden, actual, relative_rmse=RELATIVE_RMSE)


def check_encoder_linear(mesh_device, config, reference, name, bucket, grid) -> None:
    """A linear of the first block. `grid` is padded to the bucket's length; one chip runs its quarter (`ChipRows`)."""
    reference_path, tt_path = ENCODER_LINEARS[name]
    tt_config = one_chip_config(config)
    block = TT_Vision_Block(
        tt_config,
        mesh_device=mesh_device,
        parallel=resolve_parallel(mesh_device, None, None, tt_config),
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    torch_linear = reference.vision_tower.encoder.blocks[0].get_submodule(reference_path)
    ((_, h, w),) = grid
    if name in ENCODER_INPUT_MEMORY_CONFIGS:
        input_memory_config = getattr(bucket.op_configs.memory_configs, ENCODER_INPUT_MEMORY_CONFIGS[name])
    else:
        input_memory_config = ttnn.L1_MEMORY_CONFIG
    rows = ChipRows(h * w, bucket.padded_length)
    linear = attrgetter(tt_path)(block)
    check_linear(mesh_device, linear, torch_linear, rows, bucket.op_configs, name, input_memory_config)


def check_projector_linear(mesh_device, config, reference, name, bucket, grid) -> None:
    """The merged tokens of `grid`, padded to a quarter of the bucket's length (its length after merging);
    one chip runs its quarter (`ChipRows`)."""
    reference_path, tt_path = PROJECTOR_LINEARS[name]
    projector = TT_Projector(
        one_chip_config(config),
        mesh_device=mesh_device,
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = ChipRows(h * w // config.merge_area, bucket.padded_length // config.merge_area)
    linear, torch_linear = attrgetter(tt_path)(projector), reference.get_submodule(reference_path)
    check_linear(mesh_device, linear, torch_linear, rows, bucket.op_configs, name, ttnn.DRAM_MEMORY_CONFIG)


def check_patch_embed_linear(mesh_device, config, reference, bucket, grid) -> None:
    """`patch_embed.proj`, loaded through `TT_Patch_Embed` (conv weight zero-padded to
    `padded_patch_dim`), on zero-padded patch rows, against the reference Conv2d. `grid` is padded to
    the bucket's length; one chip runs its quarter (`ChipRows`)."""
    tt = TT_Patch_Embed(
        one_chip_config(config),
        mesh_device=mesh_device,
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    tt.load_torch_state_dict(reference.vision_tower.patch_embed.state_dict())

    pixels, _ = random_patches(config, grid)
    pixels = pixels.to(torch.bfloat16)
    rows = ChipRows(pixels.shape[0], bucket.padded_length)
    with torch.no_grad():
        golden = reference.vision_tower.patch_embed.proj(rows.real_rows(pixels)).flatten(1)

    x = rows.shard(host_prep.patch_rows(config, pixels), mesh_device)
    out = tt.proj(x, bucket.op_configs.patch_embed, bucket.op_configs.memory_configs.patch_embed)
    assert_quality(golden, rows.gather(out, mesh_device), relative_rmse=PATCH_EMBED_RELATIVE_RMSE)


@P150
@SYNTHETIC
@BUCKET_PATCH_COUNTS
@EACH_ENCODER_LINEAR
def test_encoder_linear(mesh_device, config, reference, bucket, size, name):
    check_encoder_linear(mesh_device, config, reference, name, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
@EACH_ENCODER_LINEAR
def test_encoder_linear_small(mesh_device, config, reference, name):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_encoder_linear(mesh_device, config, reference, name, SIMULATOR_BUCKET, SIMULATOR_GRID)


@P150
@SYNTHETIC
@BUCKET_PATCH_COUNTS
@EACH_PROJECTOR_LINEAR
def test_projector_linear(mesh_device, config, reference, bucket, size, name):
    check_projector_linear(mesh_device, config, reference, name, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
@EACH_PROJECTOR_LINEAR
def test_projector_linear_small(mesh_device, config, reference, name):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_projector_linear(mesh_device, config, reference, name, SIMULATOR_BUCKET, SIMULATOR_GRID)


@P150
@SYNTHETIC
@BUCKET_PATCH_COUNTS
def test_patch_embed_linear(mesh_device, config, reference, bucket, size):
    check_patch_embed_linear(mesh_device, config, reference, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_patch_embed_linear_small(mesh_device, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_patch_embed_linear(mesh_device, config, reference, SIMULATOR_BUCKET, SIMULATOR_GRID)
