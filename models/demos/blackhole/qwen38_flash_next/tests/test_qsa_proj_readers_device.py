# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The QSA merged projection (K = 2560, N = 3840, BF8 at HiFi2) on one and on two readers per DRAM bank
(decode_matmul.qsa_proj_readers): the outputs equal bit for bit for 1 and 5 rows on every device, the fused tails
(qsa_block.tails) on either output give the same queries and state bit for bit, and each form's traced per-call time.

Prints RESULT lines."""

import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS, download_shards, upload
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_block as qb

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

K, N = qsa.HIDDEN_SIZE, qsa.PROJECTIONS_WIDTH
CACHE = 4096
BLOCKS = CACHE // qsa.COMPRESS_RATIO
FIRST = qsa.PROJECTION_FIRST_TILE
SHORT, LONG, REPS = 10, 60, 5


def _equal(a, b, label):
    for device, (x, y) in enumerate(zip(download_shards(a), download_shards(b))):
        assert torch.equal(x, y), f"{label}: device {device} differs"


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
        for _ in range(REPS):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) * 1e3)
        ttnn.release_trace(mesh, trace)
        return statistics.median(times)

    return (replay_ms(LONG) - replay_ms(SHORT)) / (LONG - SHORT) * 1e3


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 16_000_000}], indirect=True)
def test_qsa_merged_projection_two_readers(mesh_device):
    assert dm.qsa_proj_readers(mesh_device) == 2, "the mesh does not admit two readers per bank"
    contract = Qwen38MeshContract(tuple(int(d) for d in mesh_device.get_device_ids()))
    rng = torch.Generator().manual_seed(3840)
    owned = []

    def up(host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, **kwargs):
        t = upload(mesh_device, host, dtype, layout=layout, **kwargs)
        owned.append(t)
        return t

    compute = ttnn.init_device_compute_kernel_config(
        mesh_device.arch(),
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    host_weight = (torch.randn(1, 1, K, 4 * N, generator=rng) * 0.02).to(torch.bfloat16)
    forms = {}
    for readers in (1, 2):
        weight = up(
            host_weight,
            ttnn.bfloat8_b,
            memory_config=dm.dram_sharded_weight_memory_config(mesh_device, K, N, num_workers_per_dram_bank=readers),
            shard_dim=3,
        )
        act_config, program_config = dm.dram_sharded_matmul_configs(
            mesh_device, K, N, num_cores=8, num_workers_per_dram_bank=readers
        )
        forms[readers] = (weight, act_config, program_config)

    def project(readers, act_interleaved):
        weight, act_config, program_config = forms[readers]
        act = ttnn.to_memory_config(act_interleaved, act_config)
        out = ttnn.linear(
            act,
            weight,
            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=compute,
        )
        ttnn.deallocate(act)
        return out

    try:
        for rows in (1, 5):
            act_interleaved = up(torch.randn(1, 1, rows, K, generator=rng))
            outs = {r: project(r, act_interleaved) for r in (1, 2)}
            owned += list(outs.values())
            _equal(outs[1], outs[2], f"{rows} rows: one vs two readers")
            shard = outs[2].memory_config().shard_spec.shape
            print(f"RESULT {rows} rows: one == two readers bit for bit on every device (two-reader shard {shard})")

        # the fused tails on each form's output: queries and state bit for bit
        position = 35
        position_index = qsa._upload_uint32(
            mesh_device, contract, torch.tensor([position]).reshape(1, 1, 1, 1), layout=ttnn.ROW_MAJOR_LAYOUT
        )
        owned.append(position_index)
        constants = qsa.Qwen38TTNNQSAPositionConstants.build(mesh_device, contract, BLOCKS)
        pos = qsa.derive_qsa_position_inputs(position_index, constants)
        angle = torch.rand(1, 1, 1, qsa.ROPE_DIM, generator=rng) * 6.0
        cos, sin = up(torch.cos(angle)), up(torch.sin(angle))
        block_angle = torch.rand(1, 1, 1, qsa.ROPE_DIM, generator=rng) * 6.0
        bcos, bsin = up(torch.cos(block_angle)), up(torch.sin(block_angle))
        norm = lambda width: up(1.0 + 0.1 * torch.randn(1, 1, 1, width, generator=rng))
        q_norm, k_norm = norm(qsa.HEAD_DIM), norm(qsa.HEAD_DIM)
        iq_norm, ik_norm = norm(qsa.INDEX_HEAD_DIM), norm(qsa.INDEX_HEAD_DIM)
        ring_host = torch.randn(1, 1, 32, qsa.INDEX_HEAD_DIM, generator=rng)
        cache_host = torch.randn(1, 1, BLOCKS + 32, qsa.INDEX_HEAD_DIM, generator=rng)
        staging_host = torch.randn(1, 1, 32, 2 * qsa.HEAD_DIM, generator=rng)
        kv_host = torch.randn(1, 1, CACHE, 2 * qsa.HEAD_DIM, generator=rng)
        hidden = up(torch.randn(1, 1, 1, K, generator=rng))
        results = {}
        for readers in (1, 2):
            merged = project(readers, hidden)
            ring, cache, staging = up(ring_host), up(cache_host), up(staging_host)
            kv = up(kv_host, layout=ttnn.ROW_MAJOR_LAYOUT)
            index_query, sparse_query = qb.tails(
                (merged, merged, pos, iq_norm, ik_norm, cos, sin, bcos, bsin, ring, cache),
                {"index_q_first": FIRST["index_q"], "index_k_first": FIRST["index_k"]},
                (merged, merged, merged, pos, q_norm, k_norm, cos, sin, staging, kv),
                {"qg_first": FIRST["qg"], "k_first": FIRST["k"], "v_first": FIRST["v"]},
            )
            owned += [merged, index_query, sparse_query]
            results[readers] = SimpleNamespace(
                merged=merged,
                index_query=index_query,
                sparse_query=sparse_query,
                ring=ring,
                cache=cache,
                staging=staging,
                kv=kv,
            )
        for name in ("merged", "index_query", "sparse_query", "ring", "cache", "staging", "kv"):
            _equal(getattr(results[1], name), getattr(results[2], name), f"tails on one vs two readers: {name}")
        print("RESULT tails on the two-reader projection == on the one-reader projection bit for bit (queries + state)")
        constants.deallocate()
        pos.deallocate()

        for readers in (1, 2):

            def op(readers=readers):
                ttnn.deallocate(project(readers, hidden))

            us = _per_call_us(mesh_device, op)
            print(f"RESULT merged projection (+ activation reshard), {readers} reader(s) per bank: {us:.2f} us")
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
