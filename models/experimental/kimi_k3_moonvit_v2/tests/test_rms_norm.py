# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: each `RMSNorm` of the model, built by its production module (output dtype and memory config as in
the model) and fed the dtype it reads there, from the memory config it reads it from, against its `nn.RMSNorm`
of the reference, at the row count it sees in the model.

The encoder norms have `eps=None`, which torch resolves to float32's epsilon, also for bf16 input; the
golden runs in bf16 and the TT norm uses the same value, `config.norm_eps`.
"""

from __future__ import annotations

import pytest
import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    one_chip_config,
    random_tensor,
    assert_quality,
    ChipRows,
    P150,
    SIMULATOR,
)
from models.experimental.kimi_k3_moonvit_v2.tests.grids import (
    BUCKET_PATCH_COUNTS,
    SIMULATOR_BUCKET,
    SIMULATOR_GRID,
    bucket_grid,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import compute_kernel_config, resolve_parallel
from models.experimental.kimi_k3_moonvit_v2.tt.projector import TT_Projector
from models.experimental.kimi_k3_moonvit_v2.tt.rms_norm import RMSNorm
from models.experimental.kimi_k3_moonvit_v2.tt.vision_block import TT_Vision_Block
from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Encoder

RELATIVE_RMSE = 0.01

# Per-layer norms, under `vision_tower.encoder.blocks.0`.
ENCODER_NORMS = pytest.mark.parametrize("name", ["norm0", "norm1"])
# Their inputs, by their field of the bucket's `MemoryConfigs`.
ENCODER_NORM_INPUTS = {"norm0": "residual", "norm1": "post_attention_residual"}


def check_rms_norm(
    mesh_device, tt: RMSNorm, torch_norm, rows: ChipRows, input_dtype, input_memory_config: ttnn.MemoryConfig
) -> None:
    """`tt` is the production module's norm; `input_dtype` and `input_memory_config` are its input's in the model."""
    tt.load_torch_state_dict(torch_norm.state_dict())

    x = random_tensor(rows.n, torch_norm.normalized_shape[0])
    with torch.no_grad():
        golden = torch_norm(rows.real_rows(x))

    out = tt(ttnn.to_memory_config(rows.shard(x, mesh_device, dtype=input_dtype), input_memory_config))
    assert_quality(golden, rows.gather(out, mesh_device), relative_rmse=RELATIVE_RMSE)


def check_encoder_rms_norm(mesh_device, config, reference, name, bucket, grid) -> None:
    """A norm of the first block. `grid` is padded to the bucket's length; one chip runs its quarter (`ChipRows`). The
    norm reads the fp32 residual stream."""
    torch_norm = reference.vision_tower.encoder.blocks[0].get_submodule(name)
    assert torch_norm.eps is None
    tt_config = one_chip_config(config)
    block = TT_Vision_Block(
        tt_config,
        mesh_device=mesh_device,
        parallel=resolve_parallel(mesh_device, None, None, tt_config),
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = ChipRows(h * w, bucket.padded_length)
    input_memory_config = getattr(bucket.op_configs.memory_configs, ENCODER_NORM_INPUTS[name])
    check_rms_norm(mesh_device, getattr(block, name), torch_norm, rows, ttnn.float32, input_memory_config)


def check_final_rms_norm(mesh_device, config, reference, bucket, grid) -> None:
    """`grid` padded to the bucket's length; one chip runs its quarter (`ChipRows`). The
    norm reads the fp32 residual stream."""
    torch_norm = reference.vision_tower.encoder.final_layernorm
    assert torch_norm.eps is None
    tt_config = one_chip_config(config)
    encoder = TT_MoonViT_Encoder(
        tt_config,
        mesh_device=mesh_device,
        parallel=resolve_parallel(mesh_device, None, None, tt_config),
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = ChipRows(h * w, bucket.padded_length)
    residual = bucket.op_configs.memory_configs.residual
    check_rms_norm(mesh_device, encoder.final_layernorm, torch_norm, rows, ttnn.float32, residual)


def check_projector_rms_norm(mesh_device, config, reference, bucket, grid) -> None:
    """The merged tokens of `grid`, padded to a quarter of the bucket's length (its length after merging);
    one chip runs its quarter (`ChipRows`). The norm reads fc1's bf16 output."""
    torch_norm = reference.mm_projector.post_norm
    assert torch_norm.eps == config.projector_norm_eps
    projector = TT_Projector(
        one_chip_config(config),
        mesh_device=mesh_device,
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = ChipRows(h * w // config.merge_area, bucket.padded_length // config.merge_area)
    projector_output = bucket.op_configs.memory_configs.projector_output
    check_rms_norm(mesh_device, projector.post_norm, torch_norm, rows, ttnn.bfloat16, projector_output)


@P150
@SYNTHETIC
@BUCKET_PATCH_COUNTS
@ENCODER_NORMS
def test_encoder_rms_norm(mesh_device, config, reference, bucket, size, name):
    check_encoder_rms_norm(mesh_device, config, reference, name, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
@ENCODER_NORMS
def test_encoder_rms_norm_small(mesh_device, config, reference, name):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_encoder_rms_norm(mesh_device, config, reference, name, SIMULATOR_BUCKET, SIMULATOR_GRID)


@P150
@SYNTHETIC
@BUCKET_PATCH_COUNTS
def test_final_rms_norm(mesh_device, config, reference, bucket, size):
    check_final_rms_norm(mesh_device, config, reference, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_final_rms_norm_small(mesh_device, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_final_rms_norm(mesh_device, config, reference, SIMULATOR_BUCKET, SIMULATOR_GRID)


@P150
@SYNTHETIC
@BUCKET_PATCH_COUNTS
def test_projector_rms_norm(mesh_device, config, reference, bucket, size):
    check_projector_rms_norm(mesh_device, config, reference, bucket, bucket_grid(bucket, size))


@SIMULATOR
@SYNTHETIC
def test_projector_rms_norm_small(mesh_device, config, reference):
    """Sized for ttsim: one chip's quarter of SIMULATOR_BUCKET."""
    check_projector_rms_norm(mesh_device, config, reference, SIMULATOR_BUCKET, SIMULATOR_GRID)
