# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused LM head (one program: in-kernel line all-gather + the bank-blocked 2560 x 62080 BF8 matmul written into
the logits) versus the chain it replaces (all_gather, interleaved-to-sharded, chunk linears, sharded-to-
interleaved copies, concat), eager and under trace replay; prints the per-call cost of both."""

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
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import LM_HEAD_CHUNK_COLUMNS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_head as lh

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES = MESH_SHAPE[1]
K = lh.HIDDEN
N = sum(LM_HEAD_CHUNK_COLUMNS)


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
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_lm_head_fused_against_chain(mesh_device):
    rng = torch.Generator().manual_seed(911)
    hidden_host = torch.randn(1, 1, 1, K, generator=rng).to(torch.bfloat16)
    hidden = upload(mesh_device, hidden_host, ttnn.bfloat16, shard_dim=3)
    full = (torch.randn(DIES, K, N, generator=rng) * 0.02).to(torch.bfloat16)  # device d's [K, local vocab] slice
    chunks, configs = [], []
    offset = 0
    for width in LM_HEAD_CHUNK_COLUMNS:
        weight_host = torch.cat([full[d, :, offset : offset + width] for d in range(DIES)], dim=1).reshape(1, 1, K, -1)
        config = dram_sharded_weight_memory_config(mesh_device, K, width)
        chunks.append(upload(mesh_device, weight_host, ttnn.bfloat8_b, memory_config=config, shard_dim=3))
        configs.append(dram_sharded_matmul_configs(mesh_device, K, width, num_cores=40, num_workers_per_dram_bank=2))
        offset += width
    blocked = upload(
        mesh_device,
        lh.blocked_host([full[d] for d in range(DIES)]),
        ttnn.bfloat8_b,
        memory_config=lh.blocked_memory_config(mesh_device),
        shard_dim=3,
    )
    act_config = configs[0][0]
    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    res = lh.resources(mesh_device, blocked)

    def chain():
        gathered = ttnn.all_gather(hidden, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        sharded_in = ttnn.to_memory_config(gathered, act_config)
        outputs = []
        for weight, (_, program_config) in zip(chunks, configs):
            out_ws = ttnn.linear(
                sharded_in,
                weight,
                dtype=ttnn.bfloat16,
                memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                program_config=program_config,
                compute_kernel_config=compute,
            )
            outputs.append(ttnn.to_memory_config(out_ws, ttnn.DRAM_MEMORY_CONFIG))
            ttnn.deallocate(out_ws)
        ttnn.deallocate(sharded_in)
        ttnn.deallocate(gathered)
        logits = ttnn.concat(outputs, dim=3, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        for out in outputs:
            ttnn.deallocate(out)
        return logits

    def fused_once():
        out = lh.fp.allocate((1, 1, 1, N), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh_device, ttnn.DRAM_MEMORY_CONFIG)
        lh.run(hidden, blocked, out, res)
        return out

    def rows(tensor):
        return [shard.float().reshape(-1, shard.shape[-1])[0] for shard in download_shards(tensor)]

    def padded(tensor):
        view = ttnn.reshape(tensor, (1, 1, 32, N), (1, 1, 32, N))
        return [shard.float().reshape(32, N) for shard in download_shards(view)]

    chain_out = chain()
    expected = rows(chain_out)
    expected_padded = padded(chain_out)
    reference = hidden_host[0, 0, 0].float()
    references = []
    for device in range(DIES):
        columns = [
            ttnn.to_torch(ttnn.get_device_tensors(chunk)[device]).float().reshape(K, -1)[:, :width]
            for chunk, width in zip(chunks, LM_HEAD_CHUNK_COLUMNS)
        ]
        references.append(reference @ torch.cat(columns, dim=1))
    for attempt in range(3):  # three instances: both landing slots and the instance counters' carry
        fused_out = fused_once()
        got = rows(fused_out)
        for device, (a, b) in enumerate(zip(padded(fused_out), expected_padded)):
            assert torch.equal(a[1:], b[1:]), f"padding rows 1-31 differ from the chain's on device {device}"
        for device in range(DIES):
            chain_pcc = pcc(expected[device], references[device])
            fused_pcc = pcc(got[device], references[device])
            relative = float((got[device] - expected[device]).norm() / expected[device].norm())
            top_equal = int(torch.argmax(got[device])) == int(torch.argmax(expected[device]))
            print(
                f"RESULT lm_head device {device} attempt {attempt} pcc_chain={chain_pcc:.6f} pcc_fused={fused_pcc:.6f} "
                f"PCC {fused_pcc:.6f} rel_vs_chain={relative:.2e} argmax_equal={top_equal} "
                f"bitwise={torch.equal(got[device], expected[device])}"
            )
            assert fused_pcc > 0.9999 and relative < 1e-2
        ttnn.deallocate(fused_out)

    chain_us = (
        (
            _replay_ms(mesh_device, lambda: ttnn.deallocate(chain()), 100)
            - _replay_ms(mesh_device, lambda: ttnn.deallocate(chain()), 10)
        )
        / 90
        * 1e3
    )
    fused_us = (
        (
            _replay_ms(mesh_device, lambda: ttnn.deallocate(fused_once()), 100)
            - _replay_ms(mesh_device, lambda: ttnn.deallocate(fused_once()), 10)
        )
        / 90
        * 1e3
    )
    weight_bytes = lh.GROUPS * K * lh.NC * 34  # BF8: 1088 B per 32 x 32 tile = 34 B per K row per tile column
    print(
        f"RESULT lm_head per_call_us chain={chain_us:.2f} fused={fused_us:.2f} workers_per_bank={res.workers_per_bank} "
        f"fused_GBps={weight_bytes / fused_us / 1e3:.0f}"
    )
    got = rows(fused_once())
    for device in range(DIES):
        assert pcc(got[device], references[device]) > 0.9999, f"after the replays, device {device}"
