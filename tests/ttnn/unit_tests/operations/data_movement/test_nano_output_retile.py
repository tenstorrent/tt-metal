# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import time

import pytest
import torch
import ttnn


HIDDEN = 3072
ROW_SHAPE = (HIDDEN // 32, 32)
ROW_TILE = ttnn.Tile([1, 32])
STANDARD_TILE = ttnn.Tile([32, 32])


def _pcc(expected, actual):
    expected = expected.float().flatten()
    actual = actual.float().flatten()
    return torch.nn.functional.cosine_similarity(expected - expected.mean(), actual - actual.mean(), dim=0).item()


def _from_torch(torch_tensor, device, *, tile, memory_config):
    mapper = ttnn.ReplicateTensorToMesh(device) if hasattr(device, "get_num_devices") else None
    return ttnn.from_torch(
        torch_tensor,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        tile=tile,
        device=device,
        memory_config=memory_config,
        mesh_mapper=mapper,
    )


def _read_shards(tensor):
    shards = ttnn.get_device_tensors(tensor)
    return [ttnn.to_torch(shard) for shard in shards] if shards else [ttnn.to_torch(tensor)]


def _retile_and_add(up_output, residual):
    # Retile before the two-shape reshape: the [96, 32] shard height is divisible
    # by both input and output tile heights, while a [1, 3072] shard is not.
    retiled = ttnn.tilize(up_output, tile=STANDARD_TILE)
    assert retiled.tile == STANDARD_TILE
    routed = ttnn.reshape(retiled, [1, HIDDEN])
    return ttnn.add(routed, residual)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
def test_nano_output_retile_tp4(mesh_device):
    generator = torch.Generator().manual_seed(20261220)
    up_torch = torch.randn(ROW_SHAPE, generator=generator).to(torch.bfloat16)
    residual_torch = torch.randn(1, HIDDEN, generator=generator).to(torch.bfloat16)
    guard_before_torch = torch.randn(ROW_SHAPE, generator=generator).to(torch.bfloat16)
    guard_after_torch = torch.randn(ROW_SHAPE, generator=generator).to(torch.bfloat16)

    core = ttnn.CoreCoord(0, 0)
    sender_grid = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
    row_memory = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(sender_grid, ROW_SHAPE, ttnn.ShardOrientation.ROW_MAJOR),
    )
    guard_before = _from_torch(guard_before_torch, mesh_device, tile=ROW_TILE, memory_config=row_memory)
    up_output = _from_torch(up_torch, mesh_device, tile=ROW_TILE, memory_config=row_memory)
    guard_after = _from_torch(guard_after_torch, mesh_device, tile=ROW_TILE, memory_config=row_memory)
    residual = _from_torch(residual_torch, mesh_device, tile=STANDARD_TILE, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    result = _retile_and_add(up_output, residual)
    ttnn.synchronize_device(mesh_device)
    expected_add = (up_torch.reshape(1, HIDDEN).float() + residual_torch.float()).to(torch.bfloat16)
    retile_pcc = []
    add_pcc = []
    max_add_error = 0.0
    for chip, actual in enumerate(_read_shards(result)):
        actual = actual.reshape(1, HIDDEN)
        chip_pcc = _pcc(expected_add, actual)
        add_pcc.append(chip_pcc)
        max_add_error = max(max_add_error, (expected_add.float() - actual.float()).abs().max().item())
        assert chip_pcc > 0.9999, f"chip {chip}: residual-add PCC {chip_pcc}"
    ttnn.deallocate(result)

    # Correctness and benchmark share this run. Repeated allocations also place
    # the retiled output between the source and guard allocations on every chip.
    iterations = 50
    for _ in range(3):
        result = _retile_and_add(up_output, residual)
        ttnn.deallocate(result)
    ttnn.synchronize_device(mesh_device)
    started = time.perf_counter()
    for _ in range(iterations):
        result = _retile_and_add(up_output, residual)
        ttnn.deallocate(result)
    ttnn.synchronize_device(mesh_device)
    total_us = (time.perf_counter() - started) * 1e6 / iterations

    for _ in range(3):
        retiled = ttnn.tilize(up_output, tile=STANDARD_TILE)
        routed = ttnn.reshape(retiled, [1, HIDDEN])
    ttnn.synchronize_device(mesh_device)
    started = time.perf_counter()
    for _ in range(iterations):
        retiled = ttnn.tilize(up_output, tile=STANDARD_TILE)
        routed = ttnn.reshape(retiled, [1, HIDDEN])
    ttnn.synchronize_device(mesh_device)
    retile_us = (time.perf_counter() - started) * 1e6 / iterations

    # Read back only after all operations: conversion and addition are entirely
    # device-side, and unchanged neighbours rule out the old retile-view clobber.
    for chip, actual in enumerate(_read_shards(retiled)):
        chip_pcc = _pcc(up_torch, actual.reshape(ROW_SHAPE))
        retile_pcc.append(chip_pcc)
        assert torch.equal(up_torch, actual.reshape(ROW_SHAPE)), f"chip {chip}: retile changed values"
        assert chip_pcc > 0.99999
    for name, tensor, expected in (
        ("up_output", up_output, up_torch),
        ("guard_before", guard_before, guard_before_torch),
        ("guard_after", guard_after, guard_after_torch),
        ("residual", residual, residual_torch),
    ):
        for chip, actual in enumerate(_read_shards(tensor)):
            assert torch.equal(expected, actual.reshape(expected.shape)), f"{name} corrupted on chip {chip}"

    print(
        f"NANO_OUTPUT_RETILE_TP4 retile_pcc_min={min(retile_pcc):.9f} "
        f"add_pcc_min={min(add_pcc):.9f} add_max_abs={max_add_error:.7f}"
    )
    print(f"NANO_OUTPUT_RETILE_TP4 retile_reshape_us={retile_us:.2f} with_residual_add_us={total_us:.2f}")
