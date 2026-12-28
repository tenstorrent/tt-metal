# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.op_unit_tests.test_deepseek_prefill_update_padded_kv_cache import *  # noqa: F403
from models.demos.deepseek_v3_d_p.tests.op_unit_tests.test_deepseek_prefill_update_padded_kv_cache import (
    KVPE_HEAD_DIM,
    _check_split_cache_inputs,
    _make_input,
    init_kvpe_cache,
)


# Shadows the imported test: this copy has neither the in-op BF16 to scaled-FP8 quantizing write nor sub_core_grids.
@pytest.mark.skip(reason="quasar copy has no quantizing write or sub_core_grids")
def test_update_padded_kv_cache_quantizing_write_matches_cast():
    pass


# Shadow the imported tests: this copy has no key_limit.
@pytest.mark.skip(reason="quasar copy has no key_limit")
def test_update_padded_kv_cache_key_limit_matches_host_encoding():
    pass


@pytest.mark.skip(reason="quasar copy has no key_limit")
def test_update_padded_kv_cache_key_limit_rejects():
    pass


# The program hash keys padded shapes only, so a chunk with fewer logical rows that pads to the same size is a cache hit.
@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((1, 1), marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 1), topology="mesh-1x1"), id="1x1")],
    indirect=True,
)
def test_update_padded_kv_cache_logical_rows_cache_hit(mesh_device):
    chunk_rows, cache_rows = 128, 512
    kv_cache = init_kvpe_cache(
        kvpe_cache_head_dim=KVPE_HEAD_DIM,
        mesh_device=mesh_device,
        seq_len=cache_rows,
        mesh_shape=list(mesh_device.shape),
        sp_axis=0,
        num_kvpe_cache_layers=1,
        dtype=ttnn.bfloat8_b,
        layout=ttnn.TILE_LAYOUT,
    )
    inputs = [
        _make_input(
            torch.randn(1, 1, rows, KVPE_HEAD_DIM, dtype=torch.bfloat16),
            ttnn.bfloat8_b,
            ttnn.TILE_LAYOUT,
            mesh_device,
            ttnn.ReplicateTensorToMesh(mesh_device),
        )
        for rows in (chunk_rows, 100)
    ]
    mesh_device.enable_program_cache()
    entries = mesh_device.num_program_cache_entries()
    for chunk, tt_input in enumerate(inputs):
        ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
            kv_cache,
            tt_input,
            slot_idx=0,
            layer_idx=0,
            num_layers=1,
            kv_actual_global=chunk * chunk_rows,
            cluster_axis=0,
        )
    assert mesh_device.num_program_cache_entries() == entries + 1
    cache_host = ttnn.to_torch(kv_cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).to(torch.bfloat16)
    for chunk, tt_input in enumerate(inputs):
        expected = ttnn.to_torch(tt_input, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0)).to(torch.bfloat16)
        rows = expected.shape[2]
        assert torch.equal(cache_host[0, 0, chunk * chunk_rows : chunk * chunk_rows + rows], expected[0, 0])


# The original runs the split (RoPE) path only on 2D meshes; one chip covers its kernels too.
@pytest.mark.parametrize(
    "mesh_device",
    [pytest.param((1, 1), marks=pytest.mark.requires_mesh_topology(mesh_shape=(1, 1), topology="mesh-1x1"), id="1x1")],
    indirect=True,
)
@pytest.mark.parametrize("device_params", [{"trace_region_size": 1048576}], indirect=True)
@pytest.mark.parametrize("use_metadata", [False, True], ids=["scalar", "metadata"])
@pytest.mark.parametrize("cache_format", ["bf16", "fp8_rm", "fp8_tile"])
@pytest.mark.parametrize("use_valid", [False, True], ids=["full", "clamped"])
def test_update_padded_kv_cache_split_inputs_one_chip(mesh_device, use_metadata, cache_format, use_valid):
    _check_split_cache_inputs(mesh_device, use_metadata, False, cache_format, use_valid)
