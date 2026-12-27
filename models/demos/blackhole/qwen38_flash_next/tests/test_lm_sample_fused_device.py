# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""lm_sample (LM head + TAIL epilogue, one program) versus lm_head (v2) followed by lm_tail on the same hidden row,
weights, policy and draw: logits, candidate row, greedy token, sampled token, token_io, guard and history all bitwise;
then the per-call cost of both under trace replay."""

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
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    Qwen38MeshContract,
    TensorPlacement,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_head as lh
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_sample as ls
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import lm_tail as lt
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail as st

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

DIES, K, N = 4, lh.HIDDEN, lh.LOCAL_VOCAB
PLAIN = ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
PRESENCE = ds.Qwen38DeviceSamplerPolicy(temperature=0.8, top_k=20, top_p=0.9, min_p=0.02, presence_penalty=0.5)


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


def _bits(tensor):
    host = download_replica(tensor)
    return host.contiguous().view(torch.int32) if host.dtype == torch.float32 else host


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 8_000_000}], indirect=True)
def test_lm_sample_against_lm_head_and_lm_tail(mesh_device):
    rng = torch.Generator().manual_seed(1301)
    full = (torch.randn(DIES, K, N, generator=rng) * 0.02).to(torch.bfloat16)
    blocked = upload(
        mesh_device,
        lh.blocked_host([full[d] for d in range(DIES)]),
        ttnn.bfloat8_b,
        memory_config=lh.blocked_memory_config(mesh_device),
        shard_dim=3,
    )
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh_device.get_device_ids()))
    token_constants = embedding.Qwen38TTNNTokenRowConstants.build(mesh_device, contract)
    candidate_constants = embedding.Qwen38TTNNSamplingCandidateConstants.build(mesh_device, contract)
    sampler = st.Qwen38TTNNSamplerTailConstants.build(mesh_device, contract, rows=1)
    anchor = upload(mesh_device, torch.zeros(1, 1, 1, 1), ttnn.bfloat16)
    vocab_ranges = tuple((d * N, (d + 1) * N) for d in range(DIES))
    head = SimpleNamespace(
        _validate_logits=lambda logits: 1,
        mesh_contract=contract,
        weights=SimpleNamespace(
            token_row=token_constants, replicated_anchor=anchor, vocab_ranges=vocab_ranges, lm_head_blocked=blocked
        ),
        fused_lm_head_resources=lh.resources(mesh_device, blocked),
    )
    head.fused_lm_sample_resources = ls.Resources(mesh_device, blocked)
    tail = lt.Tail(head, mesh_device, candidate_constants, sampler)
    extension = SimpleNamespace(sampler=sampler, constants=candidate_constants)
    io_a = upload(mesh_device, torch.zeros(embedding.TOKEN_ROW_SHAPE), ttnn.float32)
    io_b = upload(mesh_device, torch.zeros(embedding.TOKEN_ROW_SHAPE), ttnn.float32)

    def separate(hidden):
        logits = lh.lm_head(head, hidden)
        sharded = embedding.Qwen38ShardedLogits(
            tensor=logits, vocab_ranges=vocab_ranges, global_shape=(1, 1, 1, embedding.VOCAB_SIZE)
        )
        return logits, tail(sharded, io_a)

    for seed in (21, 22, 23):
        g = torch.Generator().manual_seed(seed)
        hidden_host = torch.randn(1, 1, 1, K, generator=g).to(torch.bfloat16)
        hidden = upload(mesh_device, hidden_host, ttnn.bfloat16, shard_dim=3)
        for policy in (PLAIN, PRESENCE, PLAIN.greedy_policy()):
            emitted = [[int(i) for i in torch.randint(0, embedding.VOCAB_SIZE, (6,), generator=g)]]
            sampler.write_policy(policy)
            sampler.write_uniforms(
                [int(torch.randint(0, 1 << ds.UNIFORM_BITS, (1,), generator=g)) * 2.0**-ds.UNIFORM_BITS]
            )
            sampler.rewrite_history(emitted)
            logits_a, (cand_a, row_a, greedy_a, token_a) = separate(hidden)
            guard_a, hist_a = _bits(sampler.guard), uint32_bits(download_replica(sampler.history))
            sampler.rewrite_history(emitted)
            logits_b, (cand_b, row_b, greedy_b, token_b) = ls.lm_sample(head, hidden, extension, io_b)
            label = f"seed {seed} {'greedy' if policy.greedy else policy.presence_penalty}"
            for d, (x, y) in enumerate(zip(download_shards(logits_a), download_shards(logits_b))):
                assert torch.equal(x.view(torch.int16), y.view(torch.int16)), f"{label}: logits differ on device {d}"
            for name, (a, b) in {
                "row": (row_a, row_b),
                "greedy": (greedy_a, greedy_b),
                "token": (token_a, token_b),
                "token_io": (io_a, io_b),
            }.items():
                assert torch.equal(_bits(a), _bits(b)), f"{label}: {name} differs"
            for name, a, b in (
                ("values", cand_a.local_values, cand_b.local_values),
                ("indices", cand_a.local_indices, cand_b.local_indices),
                ("packed", cand_a.packed, cand_b.packed),
            ):
                for d, (x, y) in enumerate(zip(download_shards(a), download_shards(b))):
                    assert torch.equal(x.reshape(-1)[:16].float(), y.reshape(-1)[:16].float()), f"{label}: {name} {d}"
            assert torch.equal(_bits(sampler.guard), guard_a), f"{label}: guard"
            assert torch.equal(uint32_bits(download_replica(sampler.history)), hist_a), f"{label}: history"
            token = int(download_replica(token_b).reshape(-1)[0])
            print(
                f"RESULT lm_sample {label} token={token} all_outputs_bitwise=True "
                f"stamps_us={head.fused_lm_sample_resources.read_stamps()[0]}"
            )
            for t in (
                logits_a,
                logits_b,
                cand_a.local_values,
                cand_a.local_indices,
                cand_a.packed,
                row_a,
                greedy_a,
                token_a,
                cand_b.local_values,
                cand_b.local_indices,
                cand_b.packed,
                row_b,
                greedy_b,
                token_b,
            ):
                ttnn.deallocate(t)
    sampler.write_policy(PLAIN)
    # the folded position advance: P += 1 on every device in the same program
    position = ttnn.from_torch(
        torch.full((1, 1, 1, 1), 117, dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
    )
    for expected in (118, 119):
        logits, (c, r, gr, t) = ls.lm_sample(head, hidden, extension, io_b, position)
        values = [int(ttnn.to_torch(x).reshape(-1)[0]) for x in ttnn.get_device_tensors(position)]
        print(f"RESULT lm_sample position {values} expected {expected}")
        assert values == [expected] * DIES, f"position {values}, expected {expected}"
        contract.validate_tensor(position, placement=TensorPlacement.REPLICATED)  # the scalar keeps its topology
        for x in (logits, c.local_values, c.local_indices, c.packed, r, gr, t):
            ttnn.deallocate(x)

    def separate_once():
        logits, (c, r, gr, t) = separate(hidden)
        for x in (logits, c.local_values, c.local_indices, c.packed, r, gr, t):
            ttnn.deallocate(x)

    def fused_once():
        logits, (c, r, gr, t) = ls.lm_sample(head, hidden, extension, io_b)
        for x in (logits, c.local_values, c.local_indices, c.packed, r, gr, t):
            ttnn.deallocate(x)

    sep_us = (_replay_ms(mesh_device, separate_once, 40) - _replay_ms(mesh_device, separate_once, 10)) / 30 * 1e3
    fused_us = (_replay_ms(mesh_device, fused_once, 40) - _replay_ms(mesh_device, fused_once, 10)) / 30 * 1e3
    print(f"RESULT lm_sample per_call_us lm_head+lm_tail={sep_us:.2f} lm_sample={fused_us:.2f}")
