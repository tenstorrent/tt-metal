# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""lm_tail (the sampling chain's TAIL epilogue as one program) versus the chain it replaces (greedy_tail scan + merge
with the candidate row, the resolve's all_gather + resolve, the candidate row's all_gather, sampler_tail): every output
bitwise, the presence history, then the per-call cost of both under trace replay."""

import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_replica,
    download_shards,
    uint32_bits,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import embedding
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import Qwen38MeshContract
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail as gt
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_tail as lt
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

LOCAL = embedding.LOCAL_VOCAB_SIZE
POLICY = ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0, presence_penalty=0.5)
# the served default (no presence penalty): the sampler's shard-merge top-k
PLAIN = ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)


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
def test_lm_tail_against_chain(mesh_device):
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    token_constants = embedding.Qwen38TTNNTokenRowConstants.build(mesh_device, contract)
    candidate_constants = embedding.Qwen38TTNNSamplingCandidateConstants.build(mesh_device, contract)
    sampler = st.Qwen38TTNNSamplerTailConstants.build(mesh_device, contract, rows=1)
    anchor = upload(mesh_device, torch.zeros(1, 1, 1, 1), ttnn.bfloat16)
    vocab_ranges = tuple((d * LOCAL, (d + 1) * LOCAL) for d in range(4))
    head = SimpleNamespace(
        _validate_logits=lambda logits: 1,
        mesh_contract=contract,
        weights=SimpleNamespace(token_row=token_constants, replicated_anchor=anchor, vocab_ranges=vocab_ranges),
    )
    tail = lt.Tail(head, mesh_device, candidate_constants, sampler)
    token_io = upload(mesh_device, torch.zeros(embedding.TOKEN_ROW_SHAPE), ttnn.float32)

    def chain():
        values, indices, packed, shard_row = gt.greedy_candidates(
            logits.tensor,
            packed_lanes=gt.PACKED_LANES_ROWS,
            candidates=gt.CANDIDATES,
            vocab_start=candidate_constants.shard_vocab_start,
        )
        gathered = ttnn.all_gather(packed, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        greedy = gt.resolve(gathered, token_constants.owner_tie_break, token_constants.lm_head_vocab_starts)
        row = ttnn.all_gather(shard_row, dim=3, cluster_axis=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        token = st.sampler_tail(row, greedy, sampler)
        for tensor in (gathered, shard_row):
            ttnn.deallocate(tensor)
        return values, indices, packed, row, greedy, token

    def bits(tensor):
        host = download_replica(tensor)
        return host.contiguous().view(torch.int32) if host.dtype == torch.float32 else host

    for seed in (401, 402, 403):
        rng = torch.Generator().manual_seed(seed)
        host = (torch.randn(1, 1, 1, 4 * LOCAL, generator=rng) * 3).to(torch.bfloat16)
        host[0, 0, 0, 1000] = host[0, 0, 0, 5000] = host.max()  # a tie at the maximum inside one shard
        logits = embedding.Qwen38ShardedLogits(
            tensor=upload(mesh_device, host, ttnn.bfloat16, shard_dim=3),
            vocab_ranges=vocab_ranges,
            global_shape=(1, 1, 1, embedding.VOCAB_SIZE),
        )
        emitted = [[int(i) for i in torch.topk(host.float().reshape(-1), 8).indices[2:5]]]
        for policy in (POLICY, PLAIN, POLICY.greedy_policy()):
            draw = int(torch.randint(0, 1 << ds.UNIFORM_BITS, (1,), generator=rng)) * 2.0**-ds.UNIFORM_BITS
            sampler.write_policy(policy)
            sampler.write_uniforms([draw])
            sampler.rewrite_history(emitted)
            v0, i0, p0, row0, g0, t0 = chain()
            guard0 = bits(sampler.guard)
            history0 = uint32_bits(download_replica(sampler.history))
            sampler.rewrite_history(emitted)
            candidates, row1, g1, t1 = tail(logits, token_io)
            label = f"seed {seed} {'greedy' if policy.greedy else ('plain' if policy is PLAIN else 'presence')}"
            checks = {
                "row": (row0, row1),
                "greedy": (g0, g1),
                "token": (t0, t1),
                "token_io": (t0, token_io),
            }
            for name, (a, b) in checks.items():
                same = torch.equal(bits(a), bits(b))
                print(f"RESULT lm_tail {label} {name} bitwise={same}")
                assert same, f"{label}: {name} differs from the chain"
            for name, a, b in (
                ("values", v0, candidates.local_values),
                ("indices", i0, candidates.local_indices),
                ("packed", p0, candidates.packed),
            ):
                for device, (x, y) in enumerate(zip(download_shards(a), download_shards(b))):
                    same = torch.equal(x.reshape(-1)[:16].float(), y.reshape(-1)[:16].float())
                    assert (
                        same
                    ), f"{label}: {name} differs on device {device}: {x.reshape(-1)[:4]} vs {y.reshape(-1)[:4]}"
            assert torch.equal(bits(sampler.guard), guard0), f"{label}: guard row"
            assert torch.equal(uint32_bits(download_replica(sampler.history)), history0), f"{label}: history"
            print(f"RESULT lm_tail {label} tail_stamps_us={tail.res.read_stamps()[0]}")
            token = int(download_replica(t1).reshape(-1)[0])
            print(f"RESULT lm_tail {label} token={token} all_outputs_bitwise=True")

    sampler.write_policy(PLAIN)

    def chain_once():
        for tensor in chain():
            ttnn.deallocate(tensor)

    def fused_once():
        candidates, row, greedy, token = tail(logits, token_io)
        for tensor in (candidates.local_values, candidates.local_indices, candidates.packed, row, greedy, token):
            ttnn.deallocate(tensor)

    chain_us = (_replay_ms(mesh_device, chain_once, 50) - _replay_ms(mesh_device, chain_once, 10)) / 40 * 1e3
    fused_us = (_replay_ms(mesh_device, fused_once, 50) - _replay_ms(mesh_device, fused_once, 10)) / 40 * 1e3
    print(f"RESULT lm_tail per_call_us chain={chain_us:.2f} fused={fused_us:.2f} scan_cores={len(tail.res.scan)}")
