# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Device: each `RMSNorm` of the model, built by its production module (output dtype and memory config as in
the model) and fed the dtype it reads there, against its `nn.RMSNorm` of the reference, at the row count it
sees in the model.

The encoder norms have `eps=None`, which torch resolves to float32's epsilon, also for bf16 input; the
golden runs in bf16 and the TT norm uses the same value, `config.norm_eps`.
"""

from __future__ import annotations

import pytest
import torch

import ttnn

from models.experimental.kimi_k3_moonvit_v2.tests.common import (
    SYNTHETIC,
    device_config,
    SAMPLED_LAYERS,
    random_tensor,
    assert_quality,
    padding_layout_grid,
    PADDING_LAYOUT_GRIDS,
    MeshRows,
    P150,
    SIMULATOR_GRID,
    SIMULATOR,
    simulator_config,
)
from models.experimental.kimi_k3_moonvit_v2.tt.model_config import compute_kernel_config, resolve_parallel
from models.experimental.kimi_k3_moonvit_v2.tt.projector import TT_Projector
from models.experimental.kimi_k3_moonvit_v2.tt.rms_norm import RMSNorm
from models.experimental.kimi_k3_moonvit_v2.tt.vision_block import TT_Vision_Block
from models.experimental.kimi_k3_moonvit_v2.tt.vision_model import TT_MoonViT_Encoder

# Per-layer norms, under `vision_tower.encoder.blocks.<layer>`.
ENCODER_NORMS = pytest.mark.parametrize("name", ["norm0", "norm1"])


def check_rms_norm(mesh_device, tt: RMSNorm, torch_norm, rows: MeshRows, input_dtype) -> None:
    """`tt` is the production module's norm; `input_dtype` is what it reads in the model."""
    tt.load_torch_state_dict(torch_norm.state_dict())

    x = random_tensor(rows.n, torch_norm.normalized_shape[0])
    with torch.no_grad():
        golden = torch_norm(rows.real_rows(x))

    out = tt(rows.shard(x, mesh_device, dtype=input_dtype))
    assert_quality(golden, rows.gather(out, mesh_device), relative_rmse=0.01)


def check_encoder_rms_norm(mesh_device, sp_axis, config, reference, layer, name, grid) -> None:
    """`grid` padded to `config.max_patches`, the ring's length; one chip runs its quarter (`MeshRows`). The
    norm reads the fp32 residual stream."""
    torch_norm = reference.vision_tower.encoder.blocks[layer].get_submodule(name)
    assert torch_norm.eps is None
    tt_config = device_config(config, sp_axis)
    block = TT_Vision_Block(
        tt_config,
        mesh_device=mesh_device,
        parallel=resolve_parallel(mesh_device, None, None, tt_config),
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = MeshRows(h * w, config.max_patches, sp_axis)
    check_rms_norm(mesh_device, getattr(block, name), torch_norm, rows, ttnn.float32)


def check_final_rms_norm(mesh_device, sp_axis, config, reference, grid) -> None:
    """`grid` padded to `config.max_patches`, the ring's length; one chip runs its quarter (`MeshRows`). The
    norm reads the fp32 residual stream."""
    torch_norm = reference.vision_tower.encoder.final_layernorm
    assert torch_norm.eps is None
    tt_config = device_config(config, sp_axis)
    encoder = TT_MoonViT_Encoder(
        tt_config,
        mesh_device=mesh_device,
        parallel=resolve_parallel(mesh_device, None, None, tt_config),
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = MeshRows(h * w, config.max_patches, sp_axis)
    check_rms_norm(mesh_device, encoder.final_layernorm, torch_norm, rows, ttnn.float32)


def check_projector_rms_norm(mesh_device, sp_axis, config, reference, grid) -> None:
    """The merged tokens of `grid`, padded to `config.max_patches / 4` (the ring's length after merging);
    one chip runs its quarter (`MeshRows`). The norm reads fc1's bf16 output."""
    torch_norm = reference.mm_projector.post_norm
    assert torch_norm.eps == config.projector_norm_eps
    projector = TT_Projector(
        device_config(config, sp_axis),
        mesh_device=mesh_device,
        compute_kernel_config=compute_kernel_config(mesh_device),
    )
    ((_, h, w),) = grid
    rows = MeshRows(h * w // config.merge_area, config.max_patches // config.merge_area, sp_axis)
    check_rms_norm(mesh_device, projector.post_norm, torch_norm, rows, ttnn.bfloat16)


@P150
@SYNTHETIC
@SAMPLED_LAYERS
@PADDING_LAYOUT_GRIDS
@ENCODER_NORMS
def test_encoder_rms_norm(mesh_device, sp_axis, num_links, config, reference, size, layer, name):
    check_encoder_rms_norm(mesh_device, sp_axis, config, reference, layer, name, padding_layout_grid(size))


@SIMULATOR
@SYNTHETIC
@ENCODER_NORMS
def test_encoder_rms_norm_small(mesh_device, sp_axis, num_links, config, reference, name):
    """Sized for ttsim: one chip's quarter of a ring padded to SIMULATOR_ROWS."""
    check_encoder_rms_norm(mesh_device, sp_axis, simulator_config(config), reference, 0, name, SIMULATOR_GRID)


@P150
@SYNTHETIC
@PADDING_LAYOUT_GRIDS
def test_final_rms_norm(mesh_device, sp_axis, num_links, config, reference, size):
    check_final_rms_norm(mesh_device, sp_axis, config, reference, padding_layout_grid(size))


@SIMULATOR
@SYNTHETIC
def test_final_rms_norm_small(mesh_device, sp_axis, num_links, config, reference):
    """Sized for ttsim: one chip's quarter of a ring padded to SIMULATOR_ROWS."""
    check_final_rms_norm(mesh_device, sp_axis, simulator_config(config), reference, SIMULATOR_GRID)


@P150
@SYNTHETIC
@PADDING_LAYOUT_GRIDS
def test_projector_rms_norm(mesh_device, sp_axis, num_links, config, reference, size):
    check_projector_rms_norm(mesh_device, sp_axis, config, reference, padding_layout_grid(size))


@SIMULATOR
@SYNTHETIC
def test_projector_rms_norm_small(mesh_device, sp_axis, num_links, config, reference):
    """Sized for ttsim: one chip's quarter of a ring padded to SIMULATOR_ROWS patches."""
    check_projector_rms_norm(mesh_device, sp_axis, simulator_config(config), reference, SIMULATOR_GRID)
