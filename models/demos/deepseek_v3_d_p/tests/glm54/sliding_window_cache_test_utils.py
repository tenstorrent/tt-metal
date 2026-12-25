# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM-5.4 sliding window cache fixtures and independent physical row addressing."""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import GLM54Config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_xy_device_params
from models.demos.deepseek_v3_d_p.tests.glm54_weights import glm54_reduced_config
from models.demos.deepseek_v3_d_p.tt.glm54.sliding_window_cache import SlidingWindowCache
from models.demos.deepseek_v3_d_p.tt.glm54.two_bank_index import WINDOW_FORMATS
from models.demos.deepseek_v3_d_p.tt.runners.adapters.glm_5_4 import GLM54Adapter
from models.demos.deepseek_v3_d_p.tt.tt_ccl import get_tt_ccl
from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import init_mla_kv_cache

STRIPE = 160
CHUNK = 32 * STRIPE
LIMIT = 1064960
ROWS = GLM54Config.LOOP_WINDOW_ROWS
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


def transfer_metadata(mesh, slot: int, start: int, end: int) -> dict:
    return {k: replicated_uint32_scalar(mesh, v) for k, v in zip(("slot", "start", "end"), (slot, start, end))}


def make_sliding_window_cache(mesh, slots: int = 33) -> SlidingWindowCache:
    config = window_config("scaled_fp8")
    config.loop_first_layer, config.loop_last_layer = 26, 53
    return SlidingWindowCache(
        SimpleNamespace(
            config=config,
            mesh_device=mesh,
            slot_num=slots,
            active_seq_len=STRIPE * mesh.get_num_devices(),
            sp_axis=0,
            tp_shard_kv_axis=1,
            sparse_kv_cache_format=WINDOW_FORMATS["scaled_fp8"],
            tt_ccl=get_tt_ccl(mesh),
        )
    )


def allocate_kv(mesh, tokens: int, fmt: str = "scaled_fp8", *, layers: int = 1, slots: int = 1) -> ttnn.Tensor:
    return init_mla_kv_cache(
        cache_format=WINDOW_FORMATS[fmt],
        hf_config=window_config(fmt),
        mesh_device=mesh,
        seq_len=tokens,
        mesh_shape=list(mesh.shape),
        sp_axis=0,
        tp_axis=1,
        num_kvpe_cache_layers=layers,
        num_users=slots,
    ).storage


def transfer_inputs(mesh, fmt: str = "scaled_fp8", *, slots: int = 33) -> dict:
    """Allocate fresh op inputs, including a dedicated gather counter on core (0, 0)."""
    chips = mesh.get_num_devices()
    active = allocate_kv(mesh, 2 * STRIPE * chips, fmt)
    saved = allocate_kv(mesh, slots * 32 * ROWS, fmt)  # 28 layers padded to 32 per slot
    core = ttnn.CoreCoord(0, 0)
    semaphore = ttnn.create_global_semaphore(mesh, ttnn.CoreRangeSet([ttnn.CoreRange(core, core)]), 0)
    ttnn.synchronize_device(mesh)
    return dict(
        workspace=active, history=saved, layers=32, slots=slots, history_rows=ROWS, sp_axis=0, semaphore=semaphore
    )


def cache_bytes(storage: ttnn.Tensor) -> torch.Tensor:
    """All physical bytes in [chip, row, byte] order. SP axis 0 puts stripes in mesh order."""
    rows = ttnn.to_torch(storage, mesh_composer=ttnn.ConcatMeshToTensor(storage.device(), dim=0))
    return rows[:, 0].contiguous().view(torch.uint8)


def active_kv_rows(start, positions, chunk=CHUNK):
    r = (start % chunk + positions - start) % (2 * chunk)
    return r % chunk // STRIPE, r // chunk * STRIPE + r % STRIPE


def seeded_rows(storage: ttnn.Tensor, seed: int) -> torch.Tensor:
    """Independent raw bytes per physical row, in the same order as cache_bytes."""
    shape = (storage.device().get_num_devices(), storage.shape[2], storage.shape[3])
    gen = torch.Generator().manual_seed(seed)
    if storage.dtype == ttnn.fp8_e4m3:
        return torch.randint(256, shape, generator=gen, dtype=torch.uint8)
    return torch.randn(shape, generator=gen, dtype=torch.bfloat16).view(torch.uint8)


def upload_rows(storage: ttnn.Tensor, data: torch.Tensor) -> ttnn.Tensor:
    mesh = storage.device()
    dtype = ttnn.uint8 if storage.dtype == ttnn.fp8_e4m3 else ttnn.bfloat16
    raw = data if dtype == ttnn.uint8 else data.view(torch.bfloat16)
    rows = ttnn.from_torch(
        raw.reshape(1, 1, -1, storage.shape[-1]),
        device=mesh,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=2),
    )
    rows.update_tensor_topology(storage.tensor_topology())
    return rows


def reset_rows(storage: ttnn.Tensor, rows: ttnn.Tensor) -> None:
    ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
        storage, rows, slot_idx=0, layer_idx=0, num_layers=1, kv_actual_global=0, cluster_axis=None
    )


def seed_cache(storage: ttnn.Tensor, seed: int) -> torch.Tensor:
    """Write known rows and keep their exact bytes for the host reference."""
    data = seeded_rows(storage, seed)
    reset_rows(storage, upload_rows(storage, data))
    return data
