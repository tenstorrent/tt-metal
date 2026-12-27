# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``sampled_rows``: its law on the host against the host samplers' distributions (no device), and the program on random
candidates against that law, bit for bit, with the traced time. Prints RESULT lines."""

import os
import statistics
import time

import pytest
import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import DEVICE_PARAMS
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import row_ccl
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampled_rows as sr
from models.demos.blackhole.qwen38_flash_next.ttnn.fused.lanes_head import entries
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import (
    Qwen38SamplingParameters,
    UniformStream,
    full_distribution,
)

TP, V, L, ROWS, TOP = 4, 62080, 640, sr.ROWS, sr.TOP
FILTERS = [(20, 0.95, 0.0, 1.0), (32, 1.0, 0.0, 0.7), (20, 0.8, 0.05, 1.3), (1, 0.95, 0.0, 1.0), (7, 0.3, 0.2, 4.0)]


def _logits(case, rng):
    x = torch.randn(ROWS, TP * V, generator=rng) * 3 + 5
    if case == "sharp":
        x[torch.arange(ROWS), torch.randint(0, TP * V, (ROWS,), generator=rng)] = 30.0
    elif case == "flat":  # many equal candidates, on one device and across devices
        x = x.clamp(max=14.0)
    elif case == "negative":
        x = -x.abs() - 0.5
    return x.to(torch.bfloat16).float()


def _pages(x):
    """The devices' pages as ``lanes_head`` leaves them."""

    pages = torch.zeros(TP, 1, ROWS, TOP, dtype=torch.int64)
    for r, row in enumerate(x.reshape(ROWS, TP, V)):
        for d, values in enumerate(row):
            bits = (values.to(torch.bfloat16).view(torch.int16).long()) & 0xFFFF
            rank = torch.where(bits >= 0x8000, 0xFFFF - bits, bits | 0x8000)
            words = rank << 16 | 0xFFFF - torch.arange(V)
            pages[d, 0, r] = words.sort(descending=True).values[:TOP]
    return pages


def _parameters(top_k, top_p, min_p, temperature, seed=0):
    return Qwen38SamplingParameters(
        temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p, presence_penalty=0.0, seed=seed
    )


@pytest.mark.parametrize("filters", FILTERS)
def test_law_is_the_host_samplers(filters):
    top_k, top_p, min_p, temperature = filters
    rng = torch.Generator().manual_seed(5)
    table, policy = sr.weight_table(temperature), sr.Policy.of(top_k=top_k, top_p=top_p, min_p=min_p)
    worst = 0.0
    for case in ("plain", "sharp", "flat", "negative"):
        x = _logits(case, rng)
        pages = _pages(x)
        for r in range(ROWS):
            want = full_distribution(x[r], _parameters(*filters), token_history=[0], prompt_tokens=1)
            own = [entries(page[0, r]) for page in pages]
            ids = torch.cat([i + d * V for d, (_, i) in enumerate(own)])
            row = sr.nucleus(torch.cat([v for v, _ in own]), ids, policy, table)
            for token, weight in zip(row.ids, row.weights):
                worst = max(worst, abs(weight / row.total - want.probability(token)))
            assert abs(sum(want.probability(token) for token in row.ids) - 1) < 1e-5, (case, r)
            # every draw's token has its probability: the prefix sums split [0, 1) where the program looks
            edge = -(-(row.weights[0] << sr.DRAW_BITS) // row.total)
            assert row.draw(0) == row.ids[0] == row.draw(edge - 1)
            assert len(row.ids) == 1 or row.draw(edge) == row.ids[1]
    logger.info(f"RESULT {filters}: largest difference of a probability {worst:.1e}")
    assert worst < 1e-6


def test_the_pass_emits_the_rows_distribution():
    """Over many draws the first token of a pass has row 0's distribution, whatever the draft."""

    x = _logits("flat", torch.Generator().manual_seed(9))
    x[0, 100:104] = torch.tensor([16.0, 15.5, 15.0, 14.5])
    pages, table = [page[0] for page in _pages(x)], sr.weight_table(1.0)
    policy, stream = sr.Policy.of(top_k=6, top_p=0.95, min_p=0.0), UniformStream(11)
    own = [entries(page[0]) for page in pages]
    ids = torch.cat([i + d * V for d, (_, i) in enumerate(own)])
    row = sr.nucleus(torch.cat([v for v, _ in own]), ids, policy, table)
    count, draws = {}, 3000
    for _ in range(draws):
        result = sr.decide(pages, (100, 7, 7), policy, table, [stream.next_bits() for _ in range(ROWS)])
        first = 100 if result.accepted else result.token
        count[first] = count.get(first, 0) + 1
    chi = sum(
        (count.get(i, 0) - draws * w / row.total) ** 2 / (draws * w / row.total) for i, w in zip(row.ids, row.weights)
    )
    assert set(count) <= set(row.ids) and chi < 25, (count, chi)


def _up(mesh, host, dtype, layout, dim=None):
    mapper = ttnn.ReplicateTensorToMesh(mesh) if dim is None else ttnn.ShardTensorToMesh(mesh, dim=dim)
    return ttnn.from_torch(
        host, dtype=dtype, layout=layout, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=mapper
    )


def _down(tensor):
    return [ttnn.to_torch(t) for t in ttnn.get_device_tensors(tensor)]


@pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh")
@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 32 << 20}], indirect=True)
def test_sampled_rows(mesh_device):
    mesh = mesh_device
    row_ccl.prepare(mesh, 4)
    rng = torch.Generator().manual_seed(3)
    rm, fp32 = ttnn.ROW_MAJOR_LAYOUT, ttnn.float32
    table = torch.randn(TP * V, TP * L, generator=rng).to(torch.bfloat16)
    columns = _up(mesh, table[None, None], ttnn.bfloat16, rm, dim=3)
    constants = sr.Constants.build(mesh)
    row = _up(mesh, torch.zeros(1, 1, 1, sr.WORDS), fp32, rm)
    seen = {}
    for filters in FILTERS:
        top_k, top_p, min_p, temperature = filters
        policy, weights = sr.Policy.of(top_k=top_k, top_p=top_p, min_p=min_p), sr.weight_table(temperature)
        constants.write_policy(policy, temperature)
        stream = UniformStream(1234567890123456789 + top_k)
        constants.write_state(stream.state)
        for case in ("plain", "sharp", "flat", "negative"):
            pages = _pages(_logits(case, rng))
            signed = torch.where(pages >= 1 << 31, pages - (1 << 32), pages).to(torch.int32)
            candidates = _up(mesh, signed, ttnn.uint32, rm, dim=0)
            likely = [
                int(sr.decide([p[0, r : r + 1] for p in pages], (), policy, weights, [0]).token) for r in range(ROWS)
            ]
            for wrong in range(ROWS):
                ids = [token if r != wrong else 77 for r, token in enumerate(likely[: ROWS - 1])]
                drafts = torch.full((1, 1, 1, 32), -1.0)
                drafts[..., : ROWS - 1] = torch.tensor(ids, dtype=torch.float32)
                draws = [stream.next_bits() for _ in range(ROWS)]
                want = sr.decide([page[0] for page in pages], ids, policy, weights, draws)
                out = sr.sampled_rows(
                    mesh, candidates, constants, drafts=_up(mesh, drafts, fp32, rm), table=columns, statistics=row
                )
                emitted = ids[: want.accepted] + [want.token]
                for d in range(TP):
                    assert torch.equal(_down(row)[d].reshape(-1), want.statistics()), (filters, case, wrong, d)
                    lanes = _down(out.lanes)[d].reshape(-1)
                    assert lanes.tolist() == [float(i) for i in emitted] + [-1.0] * (32 - len(emitted))
                    a = _down(out.accept.tile)[d].reshape(-1)
                    assert float(a[0]) == want.accepted == int(_down(out.accept.index)[d])
                    assert float(_down(out.accept.lane)[d]) == want.accepted
                    assert int(_down(out.accept.next_token)[d]) == want.token
                got = torch.cat(_down(out.embedding), -1)[0, 0, :ROWS]
                assert torch.equal(got[: len(emitted)], table[emitted]) and not got[len(emitted) :].any()
                seen[want.accepted] = seen.get(want.accepted, 0) + 1
    assert set(seen) == set(range(ROWS)), seen
    logger.info(f"RESULT exact; passes by accepted drafts {seen}")
    given = _up(mesh, drafts, fp32, rm)
    for top_k in (20, 32):
        constants.write_policy(sr.Policy.of(top_k=top_k, top_p=0.95, min_p=0.0), 1.0)
        trace = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(20):
            sr.sampled_rows(mesh, candidates, constants, drafts=given, table=columns, statistics=row)
        ttnn.end_trace_capture(mesh, trace, cq_id=0)
        times = []
        for _ in range(6):
            start = time.perf_counter()
            ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - start) / 20 * 1e6)
        ttnn.release_trace(mesh, trace)
        logger.info(f"RESULT top_k {top_k}: {statistics.median(times):.2f} us")
