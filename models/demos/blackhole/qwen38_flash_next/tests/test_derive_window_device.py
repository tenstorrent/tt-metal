# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The decode step's fused position derive (position_derive, derive.cpp) at a long allocation, where it stages the
indexer mask row in windows: its indexer_neg_mask row against the host reference (0 below the complete blocks, the
mask value from them on) and every output against the unfused op chain (position_derive_composed), at positions
around the window and 64-byte boundaries. Run it under the watcher: the stage must stay inside its CB.

Env: QWEN38_FUSED_DEVICE_TEST=1; QWEN38_DW_BLOCKS (default 32768 = c131072). Prints RESULT lines.
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

BLOCKS = int(os.environ.get("QWEN38_DW_BLOCKS", "32768"))
WINDOW_BLOCKS = 8192  # position_derive.MASK_WINDOW_BYTES of bf16 lanes


def _upload(mesh, host, dtype):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )


def _shards(tensor) -> list[torch.Tensor]:
    shards = [ttnn.to_torch(t).reshape(-1) for t in ttnn.get_device_tensors(tensor)]
    return [s.view(torch.int16) if s.dtype == torch.bfloat16 else s.to(torch.int64) for s in shards]


def _positions(context: int) -> list[int]:
    positions = {0, 1, 3, 4, 99, 4 * 31 + 3, 4 * 32, 4 * 33 + 1, context - 1}
    for edge in range(WINDOW_BLOCKS, BLOCKS + 1, WINDOW_BLOCKS):
        for blocks in (edge - 33, edge - 32, edge - 1, edge, edge + 1, edge + 31):
            if 0 < blocks < BLOCKS:
                positions.add(4 * blocks + 2)
    return sorted(positions)


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_position_derive_window(mesh_device):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

    mesh = mesh_device
    context = 4 * BLOCKS
    table = _upload(mesh, torch.randn(1, 1, context, pd.ROPE_DIM).to(torch.bfloat16), ttnn.bfloat16)
    shift = _upload(mesh, torch.zeros(1, 1, 1, 1, dtype=torch.int64).to(torch.uint32), ttnn.uint32)
    mask_bits = torch.tensor([qsa.INDEXER_MASK_VALUE], dtype=torch.bfloat16).view(torch.int16)
    failures, differing = [], set()
    positions = _positions(context)
    for position in positions:
        scalar = _upload(mesh, torch.tensor([[[[position]]]], dtype=torch.int64).to(torch.uint32), ttnn.uint32)
        fused = pd.position_derive(scalar, table, table, blocks=BLOCKS, rope_shift=shift)
        composed = pd.position_derive_composed(scalar, table, table, blocks=BLOCKS, rope_shift=shift)
        complete = (position + 1) // qsa.COMPRESS_RATIO
        reference = torch.where(torch.arange(BLOCKS) < complete, torch.zeros((), dtype=torch.int16), mask_bits)
        masks = _shards(fused["indexer_neg_mask"])
        mask_ok = all(torch.equal(m, reference) for m in masks)
        equal = {
            name: all(torch.equal(f, c) for f, c in zip(_shards(fused[name]), _shards(composed[name])))
            for name in composed
            if name in fused
        }
        differing.update(name for name, same in equal.items() if not same)
        print(
            f"RESULT derive_window blocks={BLOCKS} P={position} complete={complete}: mask vs host {mask_ok} "
            f"mask vs composed {equal.get('indexer_neg_mask')} outputs equal {sum(equal.values())}/{len(equal)}",
            flush=True,
        )
        if not (mask_ok and equal.get("indexer_neg_mask")):
            failures.append(position)
        for tensor in {id(t): t for t in (*fused.values(), *composed.values())}.values():
            ttnn.deallocate(tensor)
        ttnn.deallocate(scalar)
    print(
        f"RESULT derive_window blocks={BLOCKS} positions={len(positions)} failures={failures} "
        f"outputs differing from the chain somewhere: {sorted(differing)}",
        flush=True,
    )
    assert not failures, failures
