# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_out (one program: 1536 x 2560 BF8 out-projection + in-kernel reduce-scatter) versus the chain it replaces
(DRAM-sharded linear, reduce_scatter), eager and under trace replay; prints the per-program cost of both."""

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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_out as go
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
K, N = go.VALUE_WIDTH, go.HIDDEN


def _per_program_us(mesh, run):
    def replay(count):
        run()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(count):
            run()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
            ttnn.synchronize_device(mesh)
            times.append(time.perf_counter() - start)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times)

    return (replay(200) - replay(10)) / 190 * 1e6


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
def test_gdn_out_against_chain(mesh_device):
    rng = torch.Generator().manual_seed(911)
    gated_host = torch.randn(1, 1, 1, DIES * K, generator=rng).to(torch.bfloat16)
    weight_host = (torch.randn(1, 1, K, DIES * N, generator=rng) * 0.02).to(torch.bfloat16)
    act_config, program_config = dram_sharded_matmul_configs(
        mesh_device, K, N, num_cores=16, num_workers_per_dram_bank=2
    )
    weight_config = dram_sharded_weight_memory_config(mesh_device, K, N, num_workers_per_dram_bank=2)
    weight = upload(mesh_device, weight_host, ttnn.bfloat8_b, memory_config=weight_config, shard_dim=3)
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    res = go.resources(mesh_device)

    def gated():
        return upload(mesh_device, gated_host, ttnn.bfloat16, memory_config=act_config, shard_dim=3)

    gated_tensor = gated()

    def chain():
        partial = ttnn.linear(
            gated_tensor,
            weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=compute,
        )
        out = ttnn.reduce_scatter(
            partial, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG, topology=ttnn.Topology.Linear
        )
        ttnn.deallocate(partial)
        return out

    def fused_once():
        out = fp.allocate(
            (1, 1, 1, go.LOCAL_HIDDEN), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG
        )
        go.run(gated_tensor, weight, out, res)
        return out

    def rows(tensor):
        return [shard.float().reshape(-1, shard.shape[-1])[0] for shard in download_shards(tensor)]

    def padded(tensor):
        view = ttnn.reshape(tensor, (1, 1, 32, go.LOCAL_HIDDEN), (1, 1, 32, go.LOCAL_HIDDEN))
        return [shard.float().reshape(32, -1) for shard in download_shards(view)]

    weights = [ttnn.to_torch(s).float().reshape(K, N) for s in ttnn.get_device_tensors(weight)]
    full = sum(gated_host[0, 0, 0, d * K : (d + 1) * K].float() @ weights[d] for d in range(DIES))
    reference = [full[d * go.LOCAL_HIDDEN : (d + 1) * go.LOCAL_HIDDEN] for d in range(DIES)]
    chain_out = chain()
    expected, expected_padded = rows(chain_out), padded(chain_out)
    for attempt in range(3):
        fused_out = fused_once()
        got = rows(fused_out)
        for device, (a, b) in enumerate(zip(padded(fused_out), expected_padded)):
            assert torch.equal(a[1:], b[1:]), f"padding rows 1-31 differ from the chain's on device {device}"
        for device in range(DIES):
            chain_pcc, fused_pcc = pcc(expected[device], reference[device]), pcc(got[device], reference[device])
            relative = float((got[device] - expected[device]).norm() / expected[device].norm())
            print(
                f"RESULT gdn_out device {device} attempt {attempt} pcc_chain={chain_pcc:.6f} PCC {fused_pcc:.6f} "
                f"rel_vs_chain={relative:.2e} bitwise={torch.equal(got[device], expected[device])}"
            )
            assert fused_pcc > 0.9999 and relative < 1e-2
    chain_us = _per_program_us(mesh_device, lambda: ttnn.deallocate(chain()))
    fused_us = _per_program_us(mesh_device, lambda: ttnn.deallocate(fused_once()))
    print(f"RESULT gdn_out per_program_us chain={chain_us:.2f} fused={fused_us:.2f}")
    got = rows(fused_once())
    for device in range(DIES):
        assert pcc(got[device], reference[device]) > 0.9999, f"after the replays, device {device}"
