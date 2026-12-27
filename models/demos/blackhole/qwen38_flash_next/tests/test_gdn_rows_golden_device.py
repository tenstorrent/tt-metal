# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_rows_scan against a saved golden of another revision of the same program: the gated output and the prefix
states of the column-block form (split 4), the whole-head form (split 1) and the lanes form (2 lanes), each at
R = 1..5 rows, on fixed inputs. QWEN38_ROWS_GOLDEN names the golden file; QWEN38_ROWS_GOLDEN_MODE=dump writes it,
compare (the default) requires every tensor to be bitwise equal to it."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, upload
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as rs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1" or not os.environ.get("QWEN38_ROWS_GOLDEN"),
    reason="requires held four-chip mesh and QWEN38_ROWS_GOLDEN",
)

DIES = MESH_SHAPE[1]
LANES = 2


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [DEVICE_PARAMS], indirect=True)
def test_gdn_rows_scan_matches_golden(mesh_device):
    path, mode = os.environ["QWEN38_ROWS_GOLDEN"], os.environ.get("QWEN38_ROWS_GOLDEN_MODE", "compare")
    rng = torch.Generator().manual_seed(53)
    owned, results = [], {}

    def own(tensor):
        owned.append(tensor)
        return tensor

    def bf16(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    def host(tensor, dim):
        return ttnn.to_torch(tensor, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=dim))

    try:
        taps = [
            own(upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3)) for _ in range(4)
        ]
        dt = own(
            upload(mesh_device, torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2, ttnn.float32, shard_dim=3)
        )
        na = own(upload(mesh_device, -torch.rand(1, 1, 1, DIES * gs.HEADS, generator=rng), ttnn.float32, shard_dim=3))
        constants = own(gs.constant_tiles(mesh_device, dt, na))
        norm = own(
            upload(
                mesh_device,
                (1.0 + torch.randn(1, 1, 1, gs.HEAD_DIM, generator=rng) * 0.1).to(torch.bfloat16),
                ttnn.bfloat16,
            )
        )
        projected = own(upload(mesh_device, bf16(1, 1, 32, DIES * gs.PROJECTION_WIDTH), ttnn.bfloat16, shard_dim=3))
        history = own(upload(mesh_device, bf16(1, 1, 32, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3))
        state = own(
            upload(
                mesh_device,
                torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05,
                ttnn.float32,
                shard_dim=1,
            )
        )
        lane_history = own(upload(mesh_device, bf16(1, LANES, 32, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3))
        lane_state = own(
            upload(
                mesh_device,
                torch.randn(LANES, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05,
                ttnn.float32,
                shard_dim=1,
            )
        )
        for rows in range(1, 6):
            for split in (4, 1):
                prefix = own(
                    fp.allocate((rows, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM), ttnn.float32, ttnn.TILE_LAYOUT, mesh_device)
                )
                out = own(fp.allocate((1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))
                rs.run(projected, history, taps, constants, norm, state, prefix, out, split=split)
                results[f"split{split}_rows{rows}_out"] = host(out, 3)
                results[f"split{split}_rows{rows}_prefix"] = host(prefix, 1)
            prefix = own(
                fp.allocate(
                    (LANES * rows, gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM), ttnn.float32, ttnn.TILE_LAYOUT, mesh_device
                )
            )
            out = own(fp.allocate((1, 1, 32, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device))
            rs.run_lanes(
                projected, lane_history, taps, constants, norm, lane_state, prefix, out, lanes=LANES, rows=rows
            )
            results[f"lanes{LANES}_rows{rows}_out"] = host(out, 3)
            results[f"lanes{LANES}_rows{rows}_prefix"] = host(prefix, 1)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)

    if mode == "dump":
        torch.save(results, path)
        print(f"RESULT rows_golden dumped={len(results)} path={path}")
        return
    golden = torch.load(path)
    assert set(golden) == set(results)
    mismatched = []
    for key, value in results.items():
        same = torch.equal(
            value.view(torch.int16) if value.dtype == torch.bfloat16 else value.view(torch.int32),
            golden[key].view(torch.int16) if golden[key].dtype == torch.bfloat16 else golden[key].view(torch.int32),
        )
        diff = (value.float() - golden[key].float()).abs().max().item()
        print(f"RESULT rows_golden {key} bitwise={int(same)} max_abs_diff={diff:.3e}")
        if not same:
            mismatched.append(key)
    print(f"RESULT rows_golden compared={len(results)} mismatched={len(mismatched)}")
    assert not mismatched, mismatched
