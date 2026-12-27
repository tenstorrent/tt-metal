# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""gdn_in (one program: in-kernel line all-gather + 2560 x 4160 BF8 projection) versus the chain it replaces
(all_gather, DRAM-sharded linear, S2I), eager and under trace replay; prints the per-program cost of both."""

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
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_in as gi

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
K, N = gi.HIDDEN, gi.PROJECTION_WIDTH


def _replay_ms(mesh, run, count):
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
        times.append((time.perf_counter() - start) * 1e3)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
def test_gdn_in_against_chain(mesh_device):
    rng = torch.Generator().manual_seed(907)
    hidden_host = (torch.randn(1, 1, 32, K, generator=rng)).to(torch.bfloat16)
    weight_host = (torch.randn(1, 1, K, DIES * N, generator=rng) * 0.02).to(torch.bfloat16)
    hidden = upload(mesh_device, hidden_host[:, :, :1, :], ttnn.bfloat16, shard_dim=3)
    weight_config = dram_sharded_weight_memory_config(mesh_device, K, N, num_workers_per_dram_bank=2)
    weight = upload(mesh_device, weight_host, ttnn.bfloat8_b, memory_config=weight_config, shard_dim=3)
    act_config, program_config = dram_sharded_matmul_configs(
        mesh_device, K, N, num_cores=8, num_workers_per_dram_bank=2
    )
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    res = gi.resources(mesh_device)

    def chain():
        gathered = ttnn.all_gather(hidden, dim=3, cluster_axis=1, memory_config=act_config)
        sharded = ttnn.linear(
            gathered,
            weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=compute,
        )
        out = ttnn.to_memory_config(sharded, ttnn.L1_MEMORY_CONFIG)
        ttnn.deallocate(gathered)
        ttnn.deallocate(sharded)
        return out

    def fused_once():
        out = gi.fp.allocate((1, 1, 1, N), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.L1_MEMORY_CONFIG)
        gi.run(hidden, weight, out, res)
        return out

    def rows(tensor):
        return [shard.float().reshape(-1, shard.shape[-1])[0] for shard in download_shards(tensor)]

    def padded(tensor):
        view = ttnn.reshape(tensor, (1, 1, 32, N), (1, 1, 32, N))
        return [shard.float().reshape(32, N) for shard in download_shards(view)]

    chain_out = chain()
    expected = rows(chain_out)
    expected_padded = padded(chain_out)
    weights = [ttnn.to_torch(shard).float().reshape(K, -1)[:, :N] for shard in ttnn.get_device_tensors(weight)]
    reference = hidden_host[0, 0, 0].float()
    for attempt in range(3):  # three instances: both landing slots and the instance counters' carry
        fused_out = fused_once()
        got = rows(fused_out)
        for device, (a, b) in enumerate(zip(padded(fused_out), expected_padded)):
            assert torch.equal(a[1:], b[1:]), f"padding rows 1-31 differ from the chain's on device {device}"
        for device in range(DIES):
            chain_pcc = pcc(expected[device], reference @ weights[device])
            fused_pcc = pcc(got[device], reference @ weights[device])
            relative = float((got[device] - expected[device]).norm() / expected[device].norm())
            print(
                f"RESULT gdn_in device {device} attempt {attempt} pcc_chain={chain_pcc:.6f} pcc_fused={fused_pcc:.6f} PCC {fused_pcc:.6f} "
                f"rel_vs_chain={relative:.2e} bitwise={torch.equal(got[device], expected[device])}"
            )
            assert fused_pcc > 0.9999 and relative < 1e-2

    chain_us = (
        (
            _replay_ms(mesh_device, lambda: ttnn.deallocate(chain()), 200)
            - _replay_ms(mesh_device, lambda: ttnn.deallocate(chain()), 10)
        )
        / 190
        * 1e3
    )
    fused_us = (
        (
            _replay_ms(mesh_device, lambda: ttnn.deallocate(fused_once()), 200)
            - _replay_ms(mesh_device, lambda: ttnn.deallocate(fused_once()), 10)
        )
        / 190
        * 1e3
    )
    print(f"RESULT gdn_in per_program_us chain={chain_us:.2f} fused={fused_us:.2f}")
    got = rows(fused_once())
    for device in range(DIES):
        assert pcc(got[device], reference @ weights[device]) > 0.9999, f"after the replays, device {device}"
