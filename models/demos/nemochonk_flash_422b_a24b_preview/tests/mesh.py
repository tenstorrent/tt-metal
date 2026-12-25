# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""One profile for both physical 4x4 tray halves."""

import pytest

from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import model_fabric_payload, torus_x_device_params
from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig


def stage_mesh(test=None, *, payloads=None, **overrides):
    sizes = payloads or [model_fabric_payload("mistral_5_flash")]
    decorate = pytest.mark.parametrize(
        "mesh_device,device_params",
        [
            pytest.param(
                (4, 4),
                torus_x_device_params(fabric_payload_size=size, l1_small_size=FlashConfig.L1_SMALL_SIZE, **overrides),
                id="4x4-line-ring" if payloads is None else f"4x4-line-ring-{size}",
                marks=pytest.mark.requires_mesh_topology(mesh_shape=(4, 4), topology="mesh-4x4"),
            )
            for size in sizes
        ],
        indirect=True,
    )
    return decorate(test) if test is not None else decorate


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
