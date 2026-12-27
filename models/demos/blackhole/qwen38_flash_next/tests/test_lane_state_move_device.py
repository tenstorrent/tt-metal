# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Device test of ``fused.lane_move``: page runs of every kind a lane import moves, and history tiles, bit for bit; one program
for every call; the pages around a target keep their values."""

import time

import pytest
import torch
from loguru import logger

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.blackhole.qwen38_flash_next.demo.text_demo import (  # noqa: F401  (device_params is a fixture)
    DEVICE_PARAMS,
    device_params,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lane_move

ROWS, LANES = 4096, 3


def _pair(mesh, lane_shape, dtype, layout, lane_axis):
    """A random one-lane tensor and a random ``LANES``-lane one along ``lane_axis``, with their host values per device."""

    def upload(shape):
        bits = torch.randn(4, *shape[1:]) if shape[0] == 1 else torch.randn(4 * shape[0], *shape[1:])
        host = bits.to(torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
        tensor = ttnn.from_torch(
            host,
            dtype=dtype,
            layout=layout,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        return tensor, host.reshape(4, *shape)

    wide = list(lane_shape)
    wide[lane_axis] *= LANES
    return upload(list(lane_shape)), upload(wide)


def _read(mesh, tensor):
    return ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).reshape(4, *tensor.shape)


@run_for_blackhole()
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
@pytest.mark.timeout(600)
def test_moves_are_bitwise_and_share_one_program(mesh_device):
    mesh = mesh_device
    torch.manual_seed(7)
    (state, state_h), (states, states_h) = _pair(mesh, (1, 12, 128, 128), ttnn.float32, ttnn.TILE_LAYOUT, 0)
    (kv, kv_h), (kvs, kvs_h) = _pair(mesh, (1, 1, ROWS, 512), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, 2)
    (ring, ring_h), (rings, rings_h) = _pair(mesh, (1, 1, 32, 2560), ttnn.bfloat16, ttnn.TILE_LAYOUT, 1)
    other, other_h = _pair(mesh, (1, 1, 32, 2560), ttnn.bfloat16, ttnn.TILE_LAYOUT, 1)[0]
    entries = None
    for lane, first, end, rows in ((0, 0, 1, (0, 1, 2)), (2, 0, ROWS, (3, 0, 1)), (1, 33, 1057, (2, 3, 0))):
        sixteenths = lane_move.page_count(state)
        lane_move.move(
            state,
            [
                lane_move.Pages(state, states, 0, lane * sixteenths, sixteenths),
                lane_move.Pages(kv, kvs, first, lane * ROWS + first, end - first),
            ],
            [lane_move.Rows(rings, lane * 80, 80, ((ring, rows[0]), (other, rows[1]), (ring, rows[2])))],
        )
        ttnn.synchronize_device(mesh)
        states_h[:, lane] = state_h[:, 0]
        kvs_h[:, 0, 0, lane * ROWS + first : lane * ROWS + end] = kv_h[:, 0, 0, first:end]
        rings_h[:, 0, lane] = 0
        for target, (source, row) in enumerate(((ring_h, rows[0]), (other_h, rows[1]), (ring_h, rows[2]))):
            rings_h[:, 0, lane, target] = source[:, 0, 0, row]
        assert torch.equal(_read(mesh, states), states_h)
        assert torch.equal(_read(mesh, kvs), kvs_h)
        assert torch.equal(_read(mesh, rings), rings_h)
        count = mesh.num_program_cache_entries()
        entries = count if entries is None else entries
        assert count == entries
    # and back, a lane's rows to the single-stream cache
    lane_move.move(state, [lane_move.Pages(kvs, kv, ROWS, 0, ROWS), lane_move.Pages(states, state, 192, 0, 192)])
    assert torch.equal(_read(mesh, kv)[:, 0, 0], kvs_h[:, 0, 0, ROWS : 2 * ROWS])
    assert torch.equal(_read(mesh, state)[:, 0], states_h[:, 1])
    assert mesh.num_program_cache_entries() == entries
    runs = [lane_move.Pages(kv, kvs, 0, ROWS, ROWS)] * 1 + [lane_move.Pages(state, states, 0, 0, 192)]
    started = time.perf_counter()
    for _ in range(20):
        lane_move.move(state, runs)
    ttnn.synchronize_device(mesh)
    logger.info(f"lane_move: {(time.perf_counter() - started) / 20 * 1e3:.2f} ms for {ROWS * 1024 + 192 * 4096} bytes")
