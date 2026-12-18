# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""4-chip (2x2 Blackhole QuietBox target) multi-chip sanity tests for Mol-1 Stage 2b ops."""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.mol1.ops.attention import AttentionPairBiasOp
from models.experimental.mol1.ops.normalization import MolLayerNorm
from models.experimental.mol1.ops.triangle import TriangleMultiplicationOp
from models.experimental.mol1.tests.ops.test_triangle_and_apb import (
    _import_upstream_modules,
    _randomize_module_params,
)
from models.experimental.mol1.tests.utils import check_accuracy


@pytest.fixture(scope="module")
def mesh_2x2():
    if ttnn.get_num_devices() < 4:
        pytest.skip("Requires >= 4 devices for 2x2 Blackhole QuietBox mesh test")
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(2, 2))
    try:
        yield mesh
    finally:
        ttnn.close_mesh_device(mesh)


def test_mesh_2x2_row_sharded_layernorm(mesh_2x2):
    """1D 4-way row-sharded pair LayerNorm [N_pad=256, N=245, c_z=448] (64 rows/chip)."""
    torch.manual_seed(1101)
    n_valid, n_pad, c_z = 245, 256, 448
    x_torch = torch.randn((n_pad, n_valid, c_z), dtype=torch.float32) * 0.5
    ln_ref = torch.nn.LayerNorm(c_z, eps=1e-5).eval()
    with torch.no_grad():
        ln_ref.weight.copy_(1.0 + 0.1 * torch.randn(c_z))
        ln_ref.bias.copy_(0.1 * torch.randn(c_z))
        ref = ln_ref(x_torch[:n_valid])

    ln_tt = MolLayerNorm.from_torch_module(ln_ref, mesh_2x2, dtype=ttnn.bfloat16)
    x_tt = ttnn.from_torch(
        x_torch.bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_2x2,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_2x2, dim=0),
    )
    y_tt = ln_tt(x_tt)
    actual = ttnn.to_torch(y_tt, mesh_composer=ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)).float()[:n_valid]
    ttnn.deallocate(x_tt)
    ttnn.deallocate(y_tt)
    check_accuracy(ref, actual, dtype=ttnn.bfloat16, name="mesh2x2_row_sharded_MolLayerNorm_N245_C448")


def test_mesh_2x2_dp_diffusion_apb_fp32(mesh_2x2):
    """4-chip Data-Parallel FP32 Diffusion AttentionPairBias across 4 independent samples."""
    _, _, _, APB = _import_upstream_modules()
    n_tokens, c_a, c_s, c_z, n_heads = 245, 768, 384, 320, 16
    torch_mod = APB(has_s=True, create_offset_ln_z=False, n_heads=n_heads, c_a=c_a, c_s=c_s, c_z=c_z)
    _randomize_module_params(torch_mod, seed=1102)

    gen = torch.Generator().manual_seed(1103)
    # 4 independent samples sharded across 4 chips (each chip sees [1, N, C])
    a_torch = torch.randn((4, n_tokens, c_a), generator=gen, dtype=torch.float32) * 0.5
    s_torch = torch.randn((4, n_tokens, c_s), generator=gen, dtype=torch.float32) * 0.5
    z_torch = torch.randn((1, n_tokens, n_tokens, c_z), generator=gen, dtype=torch.float32) * 0.5

    with torch.no_grad():
        pb_ref = torch_mod.project_pair_bias(z_torch)  # [1, H, N, N]
        refs = [
            torch_mod(a=a_torch[i : i + 1], s=s_torch[i : i + 1], z=z_torch, pair_bias=pb_ref)
            for i in range(4)
        ]
        ref = torch.cat(refs, dim=0)

    tt_op = AttentionPairBiasOp.from_torch_module(torch_mod, mesh_2x2, dtype=ttnn.float32)
    shard0 = ttnn.ShardTensorToMesh(mesh_2x2, dim=0)
    a_tt = ttnn.from_torch(a_torch, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2, mesh_mapper=shard0)
    s_tt = ttnn.from_torch(s_torch, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2, mesh_mapper=shard0)
    pb_tt = ttnn.from_torch(pb_ref, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh_2x2)

    out_tt = tt_op(a_tt, s=s_tt, pair_bias=pb_tt)
    actual = ttnn.to_torch(out_tt, mesh_composer=ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)).float()
    ttnn.deallocate(a_tt)
    ttnn.deallocate(s_tt)
    ttnn.deallocate(pb_tt)
    ttnn.deallocate(out_tt)
    check_accuracy(ref, actual, dtype=ttnn.float32, name="mesh2x2_dp4_APB_fp32_diff_N245")


def test_mesh_2x2_dp_trimul_bf16(mesh_2x2):
    """4-chip Data-Parallel BF16 TriangleMultiplicationOutgoing (fused [a,b] + padded-token zero-mask)."""
    TriMulOut, _, _, _ = _import_upstream_modules()
    n_valid, n_pad, c_z = 245, 256, 320
    torch_mod = TriMulOut(c_z=c_z, c_hidden=c_z)
    _randomize_module_params(torch_mod, seed=1104)

    gen = torch.Generator().manual_seed(1105)
    z_valid = torch.randn((4, n_valid, n_valid, c_z), generator=gen, dtype=torch.float32) * 0.5
    z_padded = torch.full((4, n_pad, n_pad, c_z), 100.0, dtype=torch.float32)
    z_padded[:, :n_valid, :n_valid, :] = z_valid

    with torch.no_grad():
        refs = [torch_mod(z_valid[i]) for i in range(4)]
        ref = torch.stack(refs, dim=0)

    tt_op = TriangleMultiplicationOp.from_torch_module(torch_mod, mesh_2x2, dtype=ttnn.bfloat16)
    z_tt = ttnn.from_torch(
        z_padded.bfloat16(),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_2x2,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_2x2, dim=0),
    )
    out_tt = tt_op(z_tt, n_valid=n_valid)
    actual = ttnn.to_torch(out_tt, mesh_composer=ttnn.ConcatMeshToTensor(mesh_2x2, dim=0)).float()[
        :, :n_valid, :n_valid, :
    ]
    ttnn.deallocate(z_tt)
    ttnn.deallocate(out_tt)
    check_accuracy(ref, actual, dtype=ttnn.bfloat16, name="mesh2x2_dp4_TriMulOut_bf16_padded_N245")
