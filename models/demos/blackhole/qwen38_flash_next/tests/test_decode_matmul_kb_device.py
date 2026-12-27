# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The QSA decode linears on two readers per bank (merged projection 2560 x 3840, output projection 1536 x 2560; BF8
at HiFi2, fp32 dest) with wider K blocks (decode_matmul's in0_block_w): each width's output against the default width
bit for bit on every device, and each width's traced per-call time.

Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

# (K, N, activation storage cores, K block widths; the first is today's)
SHAPES = ((2560, 3840, 8, (5, 10, 20)), (1536, 2560, 16, (3, 6, 12, 24)))


def _per_call_us(mesh, op) -> float:
    def replay_ms(n):
        op()
        ttnn.synchronize_device(mesh)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(n):
            op()
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
        times = []
        for _ in range(5):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e3)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times)

    return (replay_ms(60) - replay_ms(10)) / 50 * 1e3


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_decode_matmul_k_block_width(mesh_device):
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    rng = torch.Generator().manual_seed(1536)
    owned = []
    try:
        for k, n, cores, widths in SHAPES:
            weight = upload(
                mesh_device,
                (torch.randn(1, 1, k, 4 * n, generator=rng) * 0.02).to(torch.bfloat16),
                ttnn.bfloat8_b,
                memory_config=dm.dram_sharded_weight_memory_config(mesh_device, k, n, num_workers_per_dram_bank=2),
                shard_dim=3,
            )
            act_host = upload(mesh_device, torch.randn(1, 1, 1, k, generator=rng), ttnn.bfloat16)
            owned += [weight, act_host]
            outs = {}
            for width in widths:
                act_config, program_config = dm.dram_sharded_matmul_configs(
                    mesh_device, k, n, num_cores=cores, num_workers_per_dram_bank=2, in0_block_w=width
                )
                act = ttnn.to_memory_config(act_host, act_config)
                owned.append(act)

                def op(act=act, program_config=program_config):
                    return ttnn.linear(
                        act,
                        weight,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                        program_config=program_config,
                        compute_kernel_config=compute,
                    )

                try:
                    outs[width] = op()
                except RuntimeError as error:  # a width the program refuses (L1, divisibility)
                    print(f"RESULT K={k} N={n} in0_block_w={width}: refused: {str(error).splitlines()[0][:200]}")
                    continue
                owned.append(outs[width])
                same = all(
                    torch.equal(a, b) for a, b in zip(download_shards(outs[widths[0]]), download_shards(outs[width]))
                )
                us = _per_call_us(mesh_device, lambda op=op: ttnn.deallocate(op()))
                print(f"RESULT K={k} N={n} in0_block_w={width}: bitwise vs {widths[0]} {same}, {us:.2f} us per call")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
