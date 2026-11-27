# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The attention output gather of a decode step (Qwen38SlotAttention._gather_row: each chip's [1, 1, n, dim] -> the
mesh row's [1, 1, cols * n, dim]) on the Galaxy (8, 4): the row-major route (untilize, ttnn's native all_gather,
tilize) against the tiled gather it replaced (ttnn's composite all_gather on a padded tile dim), bit for bit and
against torch, and both traced. n = 1: a plain decode step (one row per chip, once per attention layer, 12 layers);
n = 2, 4: the same gather at verify-like rows. Prints ATTN_GATHER lines.

  pytest models/demos/qwen38_flash_next/tests/test_galaxy_attention_gather.py -s | grep ATTN_GATHER"""

from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_verify_layer_costs import time_traced
from models.demos.qwen38_flash_next.tt.slot_attention import Qwen38SlotAttention

DIM = 2560  # the hidden size of the checkpoint
TP_AXIS = 1  # the mesh row's columns (the attention's tensor-parallel axis on the (8, 4) Galaxy)
ATTENTION_LAYERS = 12


@torch.no_grad()
@parametrize_galaxy(trace_region_size=20_000_000)
@pytest.mark.parametrize("n", [1, 2, 4])
def test_row_major_gather_equals_the_tiled_one(mesh_device, n):
    rows, cols = tuple(mesh_device.shape)
    x = torch.randn(rows, cols, n, DIM, generator=torch.Generator().manual_seed(n)).to(torch.bfloat16)
    y = ttnn.from_torch(
        x,
        device=mesh_device,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=(rows, cols), dims=(0, 1)),
    )  # chip (r, c): [1, 1, n, DIM] = x[r, c]
    attention = SimpleNamespace(model_args=SimpleNamespace(tp_axis=TP_AXIS))

    def row_major():
        return [Qwen38SlotAttention._gather_row(attention, y)]

    def tiled():
        return [ttnn.all_gather(y, dim=2, cluster_axis=TP_AXIS, memory_config=ttnn.DRAM_MEMORY_CONFIG)]

    compose = ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))
    want = x.reshape(rows, 1, cols * n, DIM)  # mesh row r: its chips' rows in column order

    def per_chip(t):
        return ttnn.to_torch(t, mesh_composer=compose).reshape(rows, cols, cols * n, DIM)

    try:
        new, old = row_major()[0], tiled()[0]
        got_new, got_old = per_chip(new), per_chip(old)
        for t in (new, old):
            ttnn.deallocate(t)
        assert new.layout == ttnn.TILE_LAYOUT and tuple(new.shape) == (1, 1, cols * n, DIM)
        same = torch.equal(got_new, got_old)
        right = all(torch.equal(got_new[:, c], want[:, 0]) for c in range(cols))
        new_ms, old_ms = time_traced(mesh_device, row_major), time_traced(mesh_device, tiled)
        print(
            f"ATTN_GATHER n={n} row_major_ms={new_ms:.4f} tiled_ms={old_ms:.4f} saved_ms={old_ms - new_ms:.4f} "
            f"(x{ATTENTION_LAYERS} attention layers: {ATTENTION_LAYERS * (old_ms - new_ms):.3f} ms per step) "
            f"bitwise={same} equals_torch={right}",
            flush=True,
        )
        assert same and right
    finally:
        ttnn.deallocate(y)
