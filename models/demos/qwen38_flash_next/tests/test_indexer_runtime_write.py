# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

""": validate traced runtime-offset writes to QSA indexer caches."""

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy

CHUNK = 2048
RATIO = 4
HEAD_DIM = 128
CACHE_TOKENS = 3 * CHUNK


def _replicate(mesh, tensor, dtype, layout):
    return ttnn.from_torch(
        tensor,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _read_device0(tensor):
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0]).float()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=20_000_000)
@pytest.mark.parametrize("layout", [ttnn.TILE_LAYOUT])
def test_indexer_runtime_cache_write(mesh_device, layout):
    key_cache = None
    block_cache = None
    key_positions = None
    block_positions = None
    key_slot = None
    block_slot = None
    key_src = None
    block_src = None
    trace_id = None

    try:
        key_cache = _replicate(
            mesh_device,
            torch.zeros(1, 1, CACHE_TOKENS, HEAD_DIM),
            ttnn.bfloat16,
            layout,
        )

        block_cache = _replicate(
            mesh_device,
            torch.zeros(1, 1, CACHE_TOKENS // RATIO, HEAD_DIM),
            ttnn.bfloat16,
            layout,
        )

        key_src = _replicate(
            mesh_device,
            torch.zeros(1, 1, CHUNK, HEAD_DIM),
            ttnn.bfloat16,
            layout,
        )

        block_src = _replicate(
            mesh_device,
            torch.zeros(1, 1, CHUNK // RATIO, HEAD_DIM),
            ttnn.bfloat16,
            layout,
        )

        key_positions = _replicate(
            mesh_device,
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        block_positions = _replicate(
            mesh_device,
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        key_slot = _replicate(
            mesh_device,
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        block_slot = _replicate(
            mesh_device,
            torch.zeros(1, 1, 1, 1, dtype=torch.int32),
            ttnn.uint32,
            ttnn.ROW_MAJOR_LAYOUT,
        )

        def write():
            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                key_cache,
                key_src,
                key_slot,
                key_positions,
                0,
                1,
                0,
                direct_offset=True,
            )

            ttnn.experimental.deepseek_prefill.update_padded_kv_cache(
                block_cache,
                block_src,
                block_slot,
                block_positions,
                0,
                1,
                0,
                direct_offset=True,
            )

        def update(start, value):
            key_data = torch.full(
                (1, 1, CHUNK, HEAD_DIM),
                value,
                dtype=torch.bfloat16,
            )
            block_data = torch.full(
                (1, 1, CHUNK // RATIO, HEAD_DIM),
                value + 10,
                dtype=torch.bfloat16,
            )

            replacements = [
                (
                    key_src,
                    _replicate(
                        mesh_device,
                        key_data,
                        ttnn.bfloat16,
                        layout,
                    ),
                ),
                (
                    block_src,
                    _replicate(
                        mesh_device,
                        block_data,
                        ttnn.bfloat16,
                        layout,
                    ),
                ),
                (
                    key_positions,
                    _replicate(
                        mesh_device,
                        torch.tensor([[[[start]]]], dtype=torch.int32),
                        ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                ),
                (
                    block_positions,
                    _replicate(
                        mesh_device,
                        torch.tensor([[[[start // RATIO]]]], dtype=torch.int32),
                        ttnn.uint32,
                        ttnn.ROW_MAJOR_LAYOUT,
                    ),
                ),
            ]

            for destination, replacement in replacements:
                try:
                    ttnn.copy(replacement, destination)
                finally:
                    ttnn.deallocate(replacement)

        # Warm up the kernels before capture.
        update(0, 1)
        write()
        ttnn.synchronize_device(mesh_device)

        trace_id = ttnn.begin_trace_capture(mesh_device, cq_id=0)

        try:
            write()
        finally:
            ttnn.end_trace_capture(mesh_device, trace_id, cq_id=0)

        expected_keys = torch.zeros(1, 1, CACHE_TOKENS, HEAD_DIM)
        expected_blocks = torch.zeros(1, 1, CACHE_TOKENS // RATIO, HEAD_DIM)

        for i, start in enumerate((0, CHUNK, 2 * CHUNK)):
            value = float(i + 1)
            update(start, value)

            ttnn.execute_trace(
                mesh_device,
                trace_id,
                cq_id=0,
                blocking=True,
            )

            expected_keys[:, :, start : start + CHUNK, :] = value

            block_start = start // RATIO
            expected_blocks[:, :, block_start : block_start + CHUNK // RATIO, :] = value + 10

            actual_keys = _read_device0(key_cache)
            actual_blocks = _read_device0(block_cache)

            torch.testing.assert_close(
                actual_keys,
                expected_keys,
                rtol=0,
                atol=0,
            )

            torch.testing.assert_close(
                actual_blocks,
                expected_blocks,
                rtol=0,
                atol=0,
            )

            print(f"runtime indexer write PASS: " f"start={start}, " f"block_start={block_start}")

    finally:
        if trace_id is not None:
            ttnn.release_trace(mesh_device, trace_id)

        for tensor in (
            key_cache,
            block_cache,
            key_positions,
            block_positions,
            key_slot,
            block_slot,
            key_src,
            block_src,
        ):
            if tensor is not None:
                ttnn.deallocate(tensor)
