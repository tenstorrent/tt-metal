# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_core (one program: all-gather + in-projection + gdn_step units + out-projection + in-kernel reduce-scatter)
versus the chain of today's programs on the same inputs (all_gather, linear, S2I, gdn_step, linear, reduce_scatter):
the updated state and the newest ring slot bitwise, the block output within the reduce-scatter's rounding; plus the
per-call cost of both under trace replay (the state reset from one image before every replay)."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_shards,
    pcc,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import (
    dram_sharded_matmul_configs,
    dram_sharded_weight_memory_config,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_core as gc
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in as gi
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_out as go
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step as gs
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_gdn_core_against_chain(mesh_device):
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
    res = gc.resources(mesh_device)

    def chain():
        gathered = ttnn.all_gather(hidden, dim=3, cluster_axis=1, memory_config=in_act)
        sharded = ttnn.linear(
            gathered,
            in_weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=in_pc,
            compute_kernel_config=compute,
        )
        projected = ttnn.to_memory_config(sharded, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(gathered)
        ttnn.deallocate(sharded)
        gated = fp.allocate((1, 1, 1, gs.VALUE_WIDTH), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, out_act)
        gs.run(projected, older, newest, taps, constants, norm, recurrent, gated)
        ttnn.deallocate(projected)
        partial = ttnn.linear(
            gated,
            out_weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=out_pc,
            compute_kernel_config=compute,
        )
        ttnn.deallocate(gated)
        out = ttnn.reduce_scatter(
            partial, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Linear
        )
        ttnn.deallocate(partial)
        return out

    def fused():
        return gc.run(hidden, in_weight, step_tensors, out_weight, res)

    def snapshot(out):
        rows = [s.float().reshape(-1, go.LOCAL_HIDDEN)[0] for s in download_shards(out)]
        return rows, download_shards(recurrent), download_shards(newest)

    ttnn.copy_host_to_device_tensor(image, recurrent)
    expected_out, expected_state, expected_newest = snapshot(chain())
    for attempt in range(2):
        ttnn.copy_host_to_device_tensor(image, recurrent)
        got_out, got_state, got_newest = snapshot(fused())
        for d in range(DIES):
            relative = float((got_out[d] - expected_out[d]).norm() / expected_out[d].norm())
            print(
                f"RESULT gdn_core device {d} attempt {attempt} PCC {pcc(got_out[d], expected_out[d]):.6f} "
                f"rel_vs_chain={relative:.2e} state_equal={torch.equal(got_state[d], expected_state[d])} "
                f"newest_equal={torch.equal(got_newest[d], expected_newest[d])}"
            )
            assert torch.equal(got_state[d], expected_state[d]), f"state differs from the chain's on device {d}"
            assert torch.equal(got_newest[d], expected_newest[d]), f"newest ring slot differs on device {d}"
            assert relative < 1e-2, f"block output on device {d}: relative {relative:.2e}"

    def per_call_us(run):
        def replay(count):
            ttnn.deallocate(run())
            ttnn.synchronize_device(mesh_device)
            trace = ttnn.begin_trace_capture(mesh_device, cq_id=0)
            for _ in range(count):
                ttnn.deallocate(run())
            ttnn.end_trace_capture(mesh_device, trace, cq_id=0)
            times = []
            for _ in range(5):
                ttnn.copy_host_to_device_tensor(image, recurrent)
                ttnn.synchronize_device(mesh_device)
                start = time.perf_counter()
                ttnn.execute_trace(mesh_device, trace, cq_id=0, blocking=False)
                ttnn.synchronize_device(mesh_device)
                times.append(time.perf_counter() - start)
            ttnn.release_trace(mesh_device, trace)
            return statistics.median(times)

        return (replay(100) - replay(10)) / 90 * 1e6

    chain_us, fused_us = per_call_us(chain), per_call_us(fused)
    print(f"RESULT gdn_core per_call_us chain={chain_us:.2f} fused={fused_us:.2f}")
    if res.stamps_on:
        for d, report in enumerate(res.read_stamps()):
            print(
                f"RESULT gdn_core stamps dev{d} "
                + " | ".join(f"{name} " + ",".join(f"{m[1]:.1f}" for m in marks) for name, marks in report.items())
            )
