# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 two-bank fixtures and independent host addressing for the striped workspace."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import striped_cache_to_host

STRIPE = 160
CHUNK = 32 * STRIPE
LIMIT = 1064960
MAX_POSITIONS = 3 * CHUNK


def window_config(window_format: str, capacity: int = MAX_POSITIONS):
    """The tier-1 reduced stack with loop layers 1-2 both owning an indexer (two top-k sets)."""
    c = glm54_reduced_config(capacity)
    c.indexer_types = ["full"] * c.num_hidden_layers
    c.loop_window_format = window_format
    return c


def window_mesh_params(*, rows: tuple[int, ...] = (8,)) -> list:
    return [
        pytest.param(
            (height, 4),
            torus_xy_device_params(
                fabric_payload_size=model_fabric_payload("glm_5_4"),
                l1_small_size=GLM54Adapter.l1_small_size,
                trace_region_size=64 * 1024 * 1024,
                require_exact_physical_num_devices=True,
            ),
            id=f"{height}x4-torus-xy",
        )
        for height in rows
    ]


def replicated_uint32_scalar(mesh_device, value: int) -> ttnn.Tensor:
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int32),
        device=mesh_device,
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def window_state(mesh, fmt="scaled_fp8", slots=33):
    config = window_config(fmt)
    config.loop_first_layer, config.loop_last_layer = 26, 53
    return SlidingWindowCache(
        SimpleNamespace(
            config=config,
            mesh_device=mesh,
            slot_num=slots,
            active_seq_len=STRIPE * mesh.get_num_devices(),
            sp_axis=0,
            tp_shard_kv_axis=1,
            sparse_kv_cache_format=WINDOW_FORMATS[fmt],
            tt_ccl=get_tt_ccl(mesh),
        )
    )


def cache_bytes(t, mesh):
    return (
        striped_cache_to_host(t, mesh, 0).contiguous().view(torch.uint8).reshape(mesh.get_num_devices(), t.shape[2], -1)
    )


def workspace_rows(start, positions, chunk=CHUNK):
    r = (start % chunk + positions - start) % (2 * chunk)
    return r % chunk // STRIPE, r // chunk * STRIPE + r % STRIPE


def seeded_rows(storage: ttnn.Tensor, seed: int) -> ttnn.Tensor:
    """One independent random pattern per physical row, in the cache writer's raw input format."""
    mesh = storage.device()
    shape = (1, 1, storage.shape[2] * mesh.get_num_devices(), storage.shape[3])
    gen = torch.Generator().manual_seed(seed)
    fp8 = storage.dtype == ttnn.fp8_e4m3
    data = (
        torch.randint(256, shape, generator=gen, dtype=torch.uint8)
        if fp8
        else torch.randn(shape, generator=gen, dtype=torch.bfloat16)
    )
    rows = ttnn.from_torch(
        data,
        device=mesh,
        dtype=ttnn.uint8 if fp8 else ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    rows.update_tensor_topology(storage.tensor_topology())
    return rows


def reset_rows(storage: ttnn.Tensor, rows: ttnn.Tensor) -> None:
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        storage, rows, slot_idx=0, layer_idx=0, num_layers=1, kv_actual_global=0, cluster_axis=None
    )
