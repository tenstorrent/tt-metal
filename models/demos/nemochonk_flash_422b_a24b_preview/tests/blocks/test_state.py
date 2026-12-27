# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import pytest

import ttnn
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import flash_stage_mesh
from models.demos.nemochonk_flash_422b_a24b_preview.reference.config import load_config
from models.demos.nemochonk_flash_422b_a24b_preview.tt.kv_cache import StageState
from models.demos.nemochonk_flash_422b_a24b_preview.tt.stage import FlashStage


@flash_stage_mesh
@pytest.mark.parametrize("forward_chunks", [1, 4])
def test_state_only(mesh_device, device_params, forward_chunks):
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.migration import migration_stages

    cfg = load_config(Path(os.environ["M5_CHECKPOINT"]))
    stage = FlashStage.build(cfg, int(os.environ["M5_RANK"]), forward_chunks=forward_chunks, users=16)

    def usage():
        ttnn.synchronize_device(mesh_device)
        return ttnn.get_memory_view(mesh_device, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank

    before = usage()
    state = StageState.allocate(mesh_device, stage)
    allocated = usage() - before
    caches = (state.dsa.kvpe.storage, state.dsa.index_key)
    assert [t.dtype for t in caches] == [ttnn.fp8_e4m3, ttnn.bfloat8_b]
    assert [t.layout for t in caches] == [ttnn.ROW_MAJOR_LAYOUT, ttnn.TILE_LAYOUT]
    assert [tuple(t.shape) for t in caches] == [(stage.token_slots() * 6, 1, 66560, w) for w in (656, 128)]
    rec, conv = state.kda.recurrent, state.kda.convolution
    assert tuple(rec.shape) == (320, 3, 128, 64) and rec.dtype == ttnn.float32
    assert tuple(conv.shape) == (320, 33, 192) and conv.dtype == ttnn.bfloat16
    allocations = (*caches, rec, conv)
    addresses = {t.buffer_address() for t in allocations}
    assert len(addresses) == len(allocations)
    assert [t.buffer_aligned_page_size() for t in allocations] == [704, 1088, 4096, 384]
    model = stage.token_slots() * 6 * 260 * (32 * 704 + 4 * 1088) + 320 * (6 * 16384 + 33 * 384) // 8
    print(
        f"Flash state F{forward_chunks} slot_count={stage.layout.slots} bank_bytes={allocated} estimated={model} addresses={sorted(addresses)}",
        flush=True,
    )
    # Per-buffer bank allocation granularity may round up the final pages.
    assert model <= allocated < model + (64 << 10)
    slabs = migration_stages(stage, state)
    assert [s.count for s in slabs] == [6, 6, 20, 20]
    assert {s.base_addr for s in slabs} == addresses
