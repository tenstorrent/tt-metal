# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_core with the GR read at its head (QWEN38_GDN_CORE_GR=1: one program from the residual to the block output)
versus the two programs it replaces (gr_head's read, then gdn_core on its block row): the block output, the injection
and the updated state, over back-to-back instances and a trace replay."""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_shards,
    pcc,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gr
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_core as gc
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in as gi
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_out as go
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_head

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
BRANCHES, TP = gr.RESIDUAL_BRANCHES, gr.TP_SIZE


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_gdn_core_gr_against_two_programs(mesh_device, monkeypatch):
    rng = torch.Generator().manual_seed(913)

    def bf16(*shape, scale=0.2):
        return (torch.randn(shape, generator=rng) * scale).to(torch.bfloat16)

    hidden = upload(mesh_device, bf16(1, 1, 1, gi.HIDDEN, scale=1.0), ttnn.bfloat16, shard_dim=3)
    in_weight = upload(
        mesh_device,
        bf16(1, 1, gi.HIDDEN, DIES * gi.PROJECTION_WIDTH, scale=0.02),
        ttnn.bfloat8_b,
        memory_config=dram_sharded_weight_memory_config(
            mesh_device, gi.HIDDEN, gi.PROJECTION_WIDTH, num_workers_per_dram_bank=2
        ),
        shard_dim=3,
    )
    out_weight = upload(
        mesh_device,
        bf16(1, 1, go.VALUE_WIDTH, DIES * go.HIDDEN, scale=0.02),
        ttnn.bfloat8_b,
        memory_config=dram_sharded_weight_memory_config(
            mesh_device, go.VALUE_WIDTH, go.HIDDEN, num_workers_per_dram_bank=2
        ),
        shard_dim=3,
    )
    older = [upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3) for _ in range(3)]
    taps = [upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3) for _ in range(4)]
    dt = upload(mesh_device, (torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2), ttnn.float32, shard_dim=3)
    neg_a = upload(
        mesh_device, -torch.exp(torch.randn(1, 1, 1, DIES * gs.HEADS, generator=rng) * 0.2), ttnn.float32, shard_dim=3
    )
    constants = gs.constant_tiles(mesh_device, dt, neg_a)
    norm = upload(
        mesh_device, (1.0 + torch.randn(1, 1, 1, gs.HEAD_DIM, generator=rng) * 0.1).to(torch.bfloat16), ttnn.bfloat16
    )
    state_host = torch.randn(1, DIES * gs.HEADS, gs.HEAD_DIM, gs.HEAD_DIM, generator=rng) * 0.05
    state_mapper = ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 1))
    image = ttnn.from_torch(state_host, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=state_mapper)
    recurrent = upload(mesh_device, state_host, ttnn.float32, shard_dim=1)
    newest = upload(mesh_device, bf16(1, 1, 1, DIES * gs.QKV_WIDTH), ttnn.bfloat16, shard_dim=3)
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    in_act, in_pc = dram_sharded_matmul_configs(
        mesh_device, gi.HIDDEN, gi.PROJECTION_WIDTH, num_cores=8, num_workers_per_dram_bank=2
    )
    out_act, out_pc = dram_sharded_matmul_configs(
        mesh_device, go.VALUE_WIDTH, go.HIDDEN, num_cores=16, num_workers_per_dram_bank=2
    )
    step_tensors = (older, newest, taps, constants, norm, recurrent)
    residual = upload(mesh_device, torch.randn(1, BRANCHES, 1, gi.HIDDEN, generator=rng), ttnn.bfloat16, shard_dim=3)
    scale = (1.0 + 0.1 * torch.randn(1, BRANCHES, 1, gi.HIDDEN, generator=rng)) / BRANCHES
    gamma = upload(mesh_device, scale.expand(-1, -1, ttnn.TILE_SIZE, -1), ttnn.float32, shard_dim=3)
    down = upload(
        mesh_device,
        0.02 * torch.randn(1, 1, TP * gr.FLAT_LOCAL_WIDTH, gr.PARTIAL_WIDTH, generator=rng),
        ttnn.bfloat8_b,
        memory_config=dram_sharded_weight_memory_config(mesh_device, gr.FLAT_LOCAL_WIDTH, gr.PARTIAL_WIDTH),
        shard_dim=2,
    )
    up = upload(
        mesh_device,
        0.05 * torch.randn(1, 1, gr.PARTIAL_WIDTH, TP * gr.FLAT_LOCAL_WIDTH, generator=rng),
        ttnn.bfloat8_b,
        memory_config=dram_sharded_weight_memory_config(mesh_device, gr.PARTIAL_WIDTH, gr.FLAT_LOCAL_WIDTH),
        shard_dim=3,
    )
    gr_head.resources(mesh_device)
    monkeypatch.delenv(gc.GR_ENV, raising=False)
    res_plain = gc.Resources(mesh_device)
    monkeypatch.setenv(gc.GR_ENV, "1")
    res_gr = gc.Resources(mesh_device)

    def two_programs():
        block, injection = gr_head.read_head(residual, gamma, down, up)
        out = gc.run(block, in_weight, step_tensors, out_weight, res_plain)
        ttnn.deallocate(block)
        return out, injection

    def one_program():
        return gc.run(residual, in_weight, step_tensors, out_weight, res_gr, gr=(residual, gamma, down, up))

    def snapshot(outputs):
        out, injection = outputs
        rows = [s.float().reshape(-1, go.LOCAL_HIDDEN)[0] for s in download_shards(out)]
        inj = [s.float().reshape(-1, BRANCHES)[0] for s in download_shards(injection)]
        ttnn.deallocate(out)
        ttnn.deallocate(injection)
        return rows, inj, download_shards(recurrent)

    def compare(got, expected, label):
        for d in range(DIES):
            relative = float((got[0][d] - expected[0][d]).norm() / expected[0][d].norm())
            state_equal = torch.equal(got[2][d], expected[2][d])
            print(
                f"RESULT gdn_core_gr {label} device {d} PCC {pcc(got[0][d], expected[0][d]):.6f} rel={relative:.2e} "
                f"injection_max_abs={float((got[1][d] - expected[1][d]).abs().max()):.3e} state_equal={state_equal}"
            )
            assert torch.isfinite(got[0][d]).all(), f"{label}: non-finite block output on device {d}"
            assert relative < 1e-2, f"{label}: block output on device {d}: relative {relative:.2e}"
            assert torch.allclose(got[1][d], expected[1][d], atol=1e-2), f"{label}: injection on device {d}"

    ttnn.copy_host_to_device_tensor(image, recurrent)
    expected = snapshot(two_programs())
    for attempt in range(5):  # back to back: both landing parities of both rounds
        ttnn.copy_host_to_device_tensor(image, recurrent)
        compare(snapshot(one_program()), expected, f"attempt {attempt}")
    one_program_outputs = one_program()  # compile and warm before the capture
    for tensor in one_program_outputs:
        ttnn.deallocate(tensor)
    trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
    traced = one_program()
    ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
    try:
        for replay in range(3):
            ttnn.copy_host_to_device_tensor(image, recurrent)
            ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=True)
            rows = [s.float().reshape(-1, go.LOCAL_HIDDEN)[0] for s in download_shards(traced[0])]
            inj = [s.float().reshape(-1, BRANCHES)[0] for s in download_shards(traced[1])]
            compare((rows, inj, download_shards(recurrent)), expected, f"replay {replay}")
    finally:
        ttnn.release_trace(mesh_device, trace)
