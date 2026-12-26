# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One profile for both physical 4x4 tray halves."""


import pytest

import ttnn
from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_x_device_params
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig


def stage_mesh(test=None, **overrides):
    size = model_fabric_payload("mistral_5_flash")
    decorate = pytest.mark.parametrize(
        "mesh_device,device_params",
        [
            pytest.param(
                (4, 4),
                torus_x_device_params(fabric_payload_size=size, l1_small_size=FlashConfig.L1_SMALL_SIZE, **overrides),
                id="4x4-line-ring",
                marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            )
        ],
        indirect=True,
    )
    return decorate(test) if test is not None else decorate


def check_worker_l1(mesh):
    """Verify the effective per-core split once, outside the timed window."""
    main, small = (
        ttnn.get_memory_view(mesh, kind).total_bytes_per_bank for kind in (ttnn.BufferType.L1, ttnn.BufferType.L1_SMALL)
    )
    print(f"Flash worker L1 main={main} small={small} total={main + small}", flush=True)
    assert small == FlashConfig.L1_SMALL_SIZE


def stage_params(rank, width):
    return PrefillRunParams(
        mesh_shape=(4, 4),
        num_layers=26,
        first_layer_idx=rank * 26,
        is_first_rank=rank == 0,
        is_last_rank=rank == 1,
        max_seq_len=1064960,
        chunk_size=2560,
        num_users=16,
        capacity_factor=2,
        num_links=2,
        gate_mode_name="DEVICE_FP32",
        kv_only_last_layer=rank == 1,
        weight_cache_path=None,
        tp_shard_kv=True,
        forward_chunks=width,
    )
