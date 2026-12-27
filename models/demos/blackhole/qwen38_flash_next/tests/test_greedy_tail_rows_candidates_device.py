# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The sampling candidates of several logit rows (the MTP verify's 4): greedy_tail's lane-split scan and merge with
candidate lists against the chain of ``Qwen38TTNNLMHead.sampling_candidates`` (per-shard ttnn.topk, the typecasts,
the rebase, the pack) on random bf16 logits with injected ties: the value lanes bitwise, the same ids above each
shard's floor, every id at the floor a logit equal to it, and the host's candidate distributions of the gathered rows
bitwise; then both timed (traced slope, µs per call). Prints RESULT lines."""

import functools
import os
import statistics
import time
from types import SimpleNamespace

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn import embedding, mtp_v2, sampling
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    MESH_SHAPE,
    Qwen38MeshContract,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

LOCAL_VOCAB = 62_080  # 248,320 / 4
K = greedy_tail.CANDIDATES
SHORT, LONG, REPS = 8, 40, 5


def _replay_ms(mesh, op, n: int) -> float:
    op()
    ttnn.synchronize_device(mesh)
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    try:
        for _ in range(n):
            op()
    finally:
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.synchronize_device(mesh)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    times = []
    for _ in range(REPS):
        start = time.perf_counter()
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        times.append((time.perf_counter() - start) * 1e3)
    ttnn.release_trace(mesh, trace)
    return statistics.median(times)


def _per_device(mesh, hosts, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        torch.cat(hosts, dim=0),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=MESH_SHAPE, dims=(None, 0)),
    )


def _chain(logits, vocab_start):
    values, ids = ttnn.topk(logits, K, dim=-1, largest=True, sorted=True)
    values_fp32 = ttnn.typecast(values, ttnn.float32)
    ids_fp32 = ttnn.typecast(ids, ttnn.float32)
    global_ids = ttnn.add(ids_fp32, vocab_start)
    packed = ttnn.concat([values_fp32, global_ids], dim=3)
    row = ttnn.to_layout(packed, ttnn.ROW_MAJOR_LAYOUT)
    for tensor in (values, ids, values_fp32, ids_fp32, global_ids, packed):
        ttnn.deallocate(tensor)
    return row


def _fused(logits, vocab_start):
    values, indices, packed, row = greedy_tail.greedy_candidates(
        logits, packed_lanes=greedy_tail.PACKED_LANES_ROWS, candidates=K, vocab_start=vocab_start
    )
    for tensor in (values, indices, packed):
        ttnn.deallocate(tensor)
    return row


# temperature, top_p, top_k, presence, min_p, frequency, repetition
PARAMETERS = (
    (1.0, 0.95, 20, 0.0, 0.0, 0.0, 1.0),
    (0.7, 0.8, 20, 1.5, 0.0, 0.0, 1.0),
    (0.6, 1.0, 32, 0.5, 0.05, 0.3, 1.1),
)


def _check_shard_rows(got, want, logits, start, label):
    """``got`` / ``want`` fp32 ``[rows, 2, K]`` ([values | global ids]) of one shard; ``logits`` its bf16 rows."""

    assert torch.equal(got[:, 0].view(torch.int32), want[:, 0].view(torch.int32)), f"{label}: value lanes differ"
    for r in range(got.shape[0]):
        values, floor = want[r, 0], want[r, 0, -1]
        got_ids, want_ids = got[r, 1].to(torch.int64), want[r, 1].to(torch.int64)
        above = values > floor
        assert torch.equal(got_ids[above].sort().values, want_ids[above].sort().values), f"{label} row {r}: ids differ"
        assert got_ids.unique().numel() == got_ids.numel(), f"{label} row {r}: ids repeat"
        row_logits = logits[r].to(torch.float32)
        assert torch.equal(row_logits[got_ids - start], values), f"{label} row {r}: an id does not hold its value"


def _keys(bf16_rows):
    """The scan's sign-magnitude keys of bf16 values (zeros as +0.0), int64."""

    bits = bf16_rows.contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
    bits = torch.where((bits & 0x7FFF) == 0, torch.zeros_like(bits), bits)
    return torch.where((bits & 0x8000) != 0, ~bits & 0xFFFF, bits | 0x8000), bits


def _check_exact_rows(got, logits, start, label):
    """``got`` fp32 ``[rows, 2, K]`` of one shard is exactly the shard's top K by key, the lowest id first among equal
    keys: values as the canonical bf16 widened to fp32, ids rebased by ``start``."""

    keys, bits = _keys(logits)
    for r in range(got.shape[0]):
        order = torch.sort(keys[r], descending=True, stable=True).indices[:K]
        values = (bits[r, order] << 16).to(torch.int32)
        assert torch.equal(got[r, 0].view(torch.int32), values), f"{label} row {r}: values are not the exact top {K}"
        assert torch.equal(got[r, 1].to(torch.int64), order + start), f"{label} row {r}: ids are not the exact top {K}"


def _check_distributions(got, want, generator, label):
    """The gathered ``[rows, 2 * TP * K]`` rows of both forms through the host's candidate distributions."""

    got_rows = sampling.Qwen38CandidateRows.from_host_rows(got)
    want_rows = sampling.Qwen38CandidateRows.from_host_rows(want)
    rows = got.shape[0]
    top_ids = want_rows.ids.reshape(-1)
    for temperature, top_p, top_k, presence, min_p, frequency, repetition in PARAMETERS:
        parameters = sampling.Qwen38SamplingParameters(
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence,
            seed=0,
            min_p=min_p,
            frequency_penalty=frequency,
            repetition_penalty=repetition,
        )
        picks = torch.randint(0, top_ids.numel(), (12 + rows,), generator=generator)
        history = [int(top_ids[i]) for i in picks[:12]]
        pass_tokens = [int(top_ids[i]) for i in picks[12:]]
        a, b = (
            sampling.candidate_distributions(
                form, parameters, token_history=history, row_tokens=pass_tokens, prompt_tokens=0
            )
            for form in (got_rows, want_rows)
        )
        assert [repr(e) for e in a.outcomes] == [repr(e) for e in b.outcomes], f"{label}: outcomes differ"
        for row, outcome in enumerate(a.outcomes):
            if outcome is None:  # a fallback row samples the full logits, not the candidates
                assert torch.equal(a.tokens[row], b.tokens[row]), f"{label} row {row}: kept tokens differ"
                assert torch.equal(
                    a.probabilities[row].view(torch.int32), b.probabilities[row].view(torch.int32)
                ), f"{label} row {row}: probabilities differ"


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
def test_rows_candidates(mesh_device):
    mesh = mesh_device
    generator = torch.Generator().manual_seed(4900)
    devices = MESH_SHAPE[1]
    starts = [torch.full((1, 1, 1, 1), float(d * LOCAL_VOCAB)) for d in range(devices)]
    vocab_start = _per_device(mesh, starts, ttnn.float32)
    for rows in (4, 2, 3):
        for trial in range(3):
            hosts = []
            for _ in range(devices):
                host = torch.randn((1, 1, rows, LOCAL_VOCAB), generator=generator) * 4
                # ties: copy a few large values to other columns (the lowest id must come first)
                for r in range(rows):
                    top = torch.topk(host[0, 0, r], 8).indices
                    for j, column in enumerate(torch.randint(0, LOCAL_VOCAB, (8,), generator=generator)):
                        host[0, 0, r, column] = host[0, 0, r, top[j % 4]]
                hosts.append(host.to(torch.bfloat16))
            logits = _per_device(mesh, hosts, ttnn.bfloat16)
            want = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(_chain(logits, vocab_start))]
            got = [ttnn.to_torch(t) for t in ttnn.get_device_tensors(_fused(logits, vocab_start))]
            got = [g.reshape(rows, 2 * K).to(torch.float32) for g in got]
            want = [w.reshape(rows, 2 * K).to(torch.float32) for w in want]
            for device, (g, w) in enumerate(zip(got, want)):
                label = f"{rows} rows, trial {trial}, device {device}"
                lanes = int((g.view(torch.int32) != w.view(torch.int32)).sum())
                logger.info(f"RESULT candidate rows {label}: {lanes} of {g.numel()} lanes differ from the chain")
                _check_shard_rows(
                    g.reshape(rows, 2, K), w.reshape(rows, 2, K), hosts[device][0, 0], device * LOCAL_VOCAB, label
                )
                _check_exact_rows(g.reshape(rows, 2, K), hosts[device][0, 0], device * LOCAL_VOCAB, label)
            _check_distributions(
                torch.cat(got, dim=1), torch.cat(want, dim=1), generator, f"{rows} rows, trial {trial}"
            )
            ttnn.deallocate(logits)
        logger.info(f"RESULT candidate rows {rows} rows: same candidates and distributions as the chain, 3 trials")
    hosts = [torch.randn((1, 1, 4, LOCAL_VOCAB), generator=generator).to(torch.bfloat16) for _ in range(devices)]
    logits = _per_device(mesh, hosts, ttnn.bfloat16)
    for round_ in range(3):
        for name, form in (("chain", _chain), ("fused", _fused)):
            op = lambda: ttnn.deallocate(form(logits, vocab_start))
            us = (_replay_ms(mesh, op, LONG) - _replay_ms(mesh, op, SHORT)) / (LONG - SHORT) * 1e3
            logger.info(f"RESULT candidate rows 4 rows {name} (round {round_}): {us:.2f} us per call")
    ttnn.deallocate(logits)
    ttnn.deallocate(vocab_start)


class _Head:
    """The LM head's surface the verify head's greedy rows with candidates read; ``__call__`` returns fixed logits."""

    def __init__(self, contract, anchor, token_constants, logits):
        self.mesh_contract = contract
        self.weights = SimpleNamespace(replicated_anchor=anchor, token_row=token_constants)
        self.collective_topology = ttnn.Topology.Linear
        self.logits = logits
        self.greedy_rows_with_candidates = functools.partial(greedy_tail.greedy_rows_with_candidates_fused, self)

    def _validate_logits(self, logits):
        return int(logits.tensor.shape[2])

    def __call__(self, head_rows):
        return self.logits


def _replicated(mesh, host, dtype, layout):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _greedy_ids(hosts):
    """Per row the global id of the highest key over the shards, the lowest id first among equal keys."""

    keys, _bits = _keys(torch.cat([h[0, 0] for h in hosts], dim=-1))
    best = keys.max(dim=-1, keepdim=True).values
    return [int((keys[r] == best[r]).nonzero()[0]) for r in range(keys.shape[0])]


@pytest.mark.timeout(900)
@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
def test_verify_head_rows_with_candidates(mesh_device):
    """The verify head's argmax lanes and candidate rows from the one candidate scan: lane r = row r's greedy id over
    the shards, lanes past ``rows`` the zero-embedding sentinel, the candidate rows exactly the shards' top K (also in
    ``into``); then the composition timed."""

    mesh = mesh_device
    generator = torch.Generator().manual_seed(4901)
    devices = MESH_SHAPE[1]
    contract = Qwen38MeshContract(tuple(int(device_id) for device_id in mesh.get_device_ids()))
    token_constants = embedding.Qwen38TTNNTokenRowConstants.build(mesh, contract)
    candidate_constants = embedding.Qwen38TTNNSamplingCandidateConstants.build(mesh, contract)
    anchor = _replicated(mesh, torch.zeros(1, 1, 1, 1), ttnn.bfloat16, ttnn.TILE_LAYOUT)
    hidden = _replicated(
        mesh, torch.zeros(1, 1, mtp_v2.CHUNK_ROWS, mtp_v2.LOCAL_HIDDEN_SIZE), ttnn.bfloat16, ttnn.TILE_LAYOUT
    )
    failures = []
    for rows in (4, 2, 3):
        sentinel_tail = _replicated(
            mesh,
            torch.full((1, 1, 1, embedding.TILE_SIZE - rows), float(embedding.ZERO_EMBEDDING_TOKEN)),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        into = _replicated(
            mesh,
            torch.zeros(1, 1, rows, embedding.SAMPLING_CANDIDATE_ROW_SHAPE[3]),
            ttnn.float32,
            ttnn.ROW_MAJOR_LAYOUT,
        )
        for trial in range(3):
            hosts = []
            for _ in range(devices):
                host = torch.randn((1, 1, rows, LOCAL_VOCAB), generator=generator) * 4
                for r in range(rows):
                    top = torch.topk(host[0, 0, r], 8).indices
                    for j, column in enumerate(torch.randint(0, LOCAL_VOCAB, (8,), generator=generator)):
                        host[0, 0, r, column] = host[0, 0, r, top[j % 4]]
                hosts.append(host.to(torch.bfloat16))
            if trial == 2:  # the same maximum on every shard: the lowest shard's id wins
                peak = max(float(h.to(torch.float32).max()) for h in hosts) + 1.0
                for h in hosts:
                    h[0, 0, :, LOCAL_VOCAB // 2] = peak
            logits = SimpleNamespace(tensor=_per_device(mesh, hosts, ttnn.bfloat16))
            head = _Head(contract, anchor, token_constants, logits)
            model = SimpleNamespace(model_io=SimpleNamespace(lm_head=head))
            label = f"{rows} rows, trial {trial}"
            try:
                lanes, _logits, candidates = mtp_v2._resolve_rows_with_candidates(
                    model, hidden, rows=rows, sentinel_tail=sentinel_tail, constants=candidate_constants, into=into
                )
                got_lanes = ttnn.to_torch(ttnn.get_device_tensors(lanes)[0]).reshape(-1)
                want_lanes = torch.tensor(
                    _greedy_ids(hosts) + [embedding.ZERO_EMBEDDING_TOKEN] * (embedding.TILE_SIZE - rows),
                    dtype=torch.float32,
                )
                assert torch.equal(
                    got_lanes, want_lanes
                ), f"{label}: lanes {got_lanes.tolist()} vs {want_lanes.tolist()}"
                for name, tensor in (("candidates", candidates), ("into", into)):
                    for device, t in enumerate(ttnn.get_device_tensors(tensor)):
                        got = ttnn.to_torch(t).reshape(rows, devices, 2, K).to(torch.float32)
                        for d in range(devices):
                            _check_exact_rows(
                                got[:, d], hosts[d][0, 0], d * LOCAL_VOCAB, f"{label} {name} device {device}"
                            )
                logger.info(
                    f"RESULT verify head rows {label}: lanes {got_lanes[:rows].tolist()} exact, candidates exact"
                )
                ttnn.deallocate(lanes)
                ttnn.deallocate(candidates)
            except Exception as error:  # noqa: BLE001 - every case runs; the test fails below
                logger.error(f"RESULT verify head rows {label}: FAILED {error!r}")
                failures.append(f"{label}: {error!r}")
            ttnn.deallocate(logits.tensor)
        ttnn.deallocate(into)
        ttnn.deallocate(sentinel_tail)
    hosts = [torch.randn((1, 1, 4, LOCAL_VOCAB), generator=generator).to(torch.bfloat16) for _ in range(devices)]
    logits = SimpleNamespace(tensor=_per_device(mesh, hosts, ttnn.bfloat16))
    head = _Head(contract, anchor, token_constants, logits)
    model = SimpleNamespace(model_io=SimpleNamespace(lm_head=head))
    sentinel_tail = _replicated(
        mesh, torch.full((1, 1, 1, embedding.TILE_SIZE - 4), -1.0), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT
    )
    into = _replicated(
        mesh, torch.zeros(1, 1, 4, embedding.SAMPLING_CANDIDATE_ROW_SHAPE[3]), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT
    )

    def op():
        lanes, _logits, candidates = mtp_v2._resolve_rows_with_candidates(
            model, hidden, rows=4, sentinel_tail=sentinel_tail, constants=candidate_constants, into=into
        )
        ttnn.deallocate(lanes)
        ttnn.deallocate(candidates)

    def scan_merge():
        for tensor in greedy_tail.greedy_candidates(
            logits.tensor,
            packed_lanes=greedy_tail.PACKED_LANES_ROWS,
            candidates=K,
            vocab_start=candidate_constants.shard_vocab_start,
        ):
            ttnn.deallocate(tensor)

    for round_ in range(3):
        for name, form in (("scan + merge", scan_merge), ("rows with candidates", op)):
            us = (_replay_ms(mesh, form, LONG) - _replay_ms(mesh, form, SHORT)) / (LONG - SHORT) * 1e3
            logger.info(f"RESULT verify head rows 4 rows {name} (round {round_}): {us:.2f} us per call")
    logger.info(f"RESULT verify head rows failures={failures}")
    assert not failures, failures
