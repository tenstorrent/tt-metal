# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""qsa_attend against the served chain (sparse_sdpa + the fused post-attention) on the four-chip
mesh: full, partly masked, short and one-entry selections; tier 2, so the check is closeness (PCC and max abs
difference of the six heads' row against the chain and against an fp32 torch reference), then trace replays of the
fused program (bitwise to its first output) and the traced cost of both forms in context (add -> attention ->
consumer; RESULT lines) at a 16K-row cache."""

import os
import time

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import (
    DEVICE_PARAMS,
    download_shards,
    replay_trace,
    upload,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_attend as qa

pytestmark = pytest.mark.skipif(
    os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires held four-chip mesh"
)

CACHE = 16384  # a 16K context: the full selection draws its rows from all of it
QG_FIRST = 8
QG_WIDTH = 3840
MASKED = 0xFFFFFFFF


def _sharded(width: int, cores: int):
    return ttnn.create_sharded_memory_config(
        (32, width // cores),
        ttnn.CoreGrid(x=cores, y=1),
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _reference(q, kv, ids, gate):
    keep = ids[ids != MASKED].long()
    s = (q[:, 256:] @ kv[keep][:, 256:].T) * 256**-0.5
    p = torch.softmax(s, dim=-1)
    return (p @ kv[keep][:, :256]) * torch.sigmoid(gate)


def _pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.corrcoef(torch.stack([a, b]))[0, 1])


def _traced_in_context_us(mesh, attend, prev_in, n=12):
    """Traced µs per iteration of the real neighbourhood: a short full-grid program before (as the small programs that
    precede the attention in the layer), the attention form, then a program consuming its output shard."""

    def step():
        prev = ttnn.add(prev_in, prev_in)
        attention = attend()
        nxt = ttnn.add(attention, attention)
        for t in (prev, attention, nxt):
            ttnn.deallocate(t)

    step()
    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
    for _ in range(n):
        step()
    ttnn.end_trace_capture(mesh, trace, cq_id=0)
    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    t0 = time.perf_counter()
    for _ in range(5):
        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
    us = (time.perf_counter() - t0) / (5 * n) * 1e6
    ttnn.release_trace(mesh, trace)
    return us


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 20_000_000}], indirect=True)
def test_qsa_attend_against_chain(mesh_device):
    qa.prepare(mesh_device)
    rng = torch.Generator().manual_seed(1107)
    kv_host = torch.randn(1, 1, CACHE, 512, generator=rng).to(torch.bfloat16)
    kv = upload(mesh_device, kv_host, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    out_config = _sharded(qa.OUT_WIDTH, 8)
    prev_in = upload(mesh_device, torch.randn(1, 1, 32, 32, generator=rng), ttnn.bfloat16)
    owned = [kv, prev_in]
    try:
        # timed rows (contiguous valid prefixes, as the served selection row): 77, 256, 512, 1024, 2080 selected
        cases = [("sel77", 77, 0), ("sel256", 256, 0), ("sel512", 512, 0), ("sel1024", 1024, 0), ("full", 2080, 0)]
        cases += [("masked", 2051, 7), ("short", 97, 5), ("one", 1, 0)]  # correctness only
        for label, valid, masked_every in cases:
            q_host = torch.zeros(1, 32, 1, 512)
            q_host[0, :6, 0, 256:] = torch.randn(6, 256, generator=rng) * 2.0
            q_host = q_host.to(torch.bfloat16)
            qg_host = torch.randn(1, 1, 1, QG_WIDTH, generator=rng).to(torch.bfloat16)
            ids = torch.full((qa.SELECTION,), MASKED, dtype=torch.int64)
            ids[:valid] = torch.randperm(CACHE, generator=rng)[:valid]
            if masked_every:
                ids[:valid:masked_every] = MASKED
            query = upload(mesh_device, q_host, ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
            qg = upload(mesh_device, qg_host, ttnn.bfloat16, memory_config=_sharded(QG_WIDTH, 8))
            sel = upload(mesh_device, ids.reshape(1, 1, 1, -1), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            owned += [query, qg, sel]
            gate = qg_host[0, 0, 0, QG_FIRST * 32 : (QG_FIRST + 6 * 16) * 32].reshape(6, 512)[:, 256:].float()
            reference = _reference(q_host[0, :6, 0].float(), kv_host[0, 0].float(), ids, gate)

            fused = qa.qsa_attend(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST)
            chain = qa.qsa_attend_composed(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST)
            owned += [fused, chain]
            first = download_shards(fused)
            for device, (got, want) in enumerate(zip(first, download_shards(chain))):
                g, w = got[0, 0, 0].float().reshape(6, 256), want[0, 0, 0].float().reshape(6, 256)
                assert torch.isfinite(g).all(), f"{label}: non-finite output, device {device}"
                pcc_chain, pcc_ref = _pcc(g, w), _pcc(g, reference)
                diff = float((g - w).abs().max())
                print(
                    f"RESULT {label} device {device}: pcc_vs_chain {pcc_chain:.6f} maxdiff {diff:.4g} "
                    f"pcc_vs_fp32 {pcc_ref:.6f} chain_pcc_vs_fp32 {_pcc(w, reference):.6f}"
                )
                # sparse_sdpa mishandles masked entries between valid ones (the served selection row masks only its
                # tail): there the fp32 reference alone judges
                assert pcc_ref > 0.9995 and (masked_every or pcc_chain > 0.9995), f"{label}, device {device}"

            def check(outputs):
                for device, (got, want) in enumerate(zip(download_shards(outputs[0]), first)):
                    assert torch.equal(got[0, 0, 0], want[0, 0, 0]), f"{label}: replay differs, device {device}"

            replay_trace(
                mesh_device,
                lambda: (qa.qsa_attend(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST),),
                check,
                owned,
            )
            if not masked_every and valid > 1:
                fused_us = _traced_in_context_us(
                    mesh_device,
                    lambda: qa.qsa_attend(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST),
                    prev_in,
                )
                chain_us = _traced_in_context_us(
                    mesh_device,
                    lambda: qa.qsa_attend_composed(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST),
                    prev_in,
                )
                print(
                    f"RESULT {label} in-context traced us per step (add -> attention -> consumer add), cache {CACHE} "
                    f"rows, {int((ids != MASKED).sum())} selected: qsa_attend {fused_us:.2f} chain {chain_us:.2f} "
                    f"delta {fused_us - chain_us:+.2f}"
                )
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("position", [16000, 100])
def test_qsa_attend_select_builds_selection_rows_entries(mesh_device, position):
    """The parts' selection (selection_row's formula from the top-k ids and the position rows) gives bitwise the output
    of qsa_attend on selection_row's row, and stays close to the served chain."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.qsa_block import selection_row

    qa.prepare(mesh_device)
    rng = torch.Generator().manual_seed(position)
    blocks = CACHE // 4
    rows = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=blocks)
    constants = qsa.qsa_row_constants()
    owned = []
    try:
        kv = upload(
            mesh_device,
            torch.randn(1, 1, CACHE, 512, generator=rng).to(torch.bfloat16),
            ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        q_host = torch.zeros(1, 32, 1, 512)
        q_host[0, :6, 0, 256:] = torch.randn(6, 256, generator=rng) * 2.0
        query = upload(mesh_device, q_host.to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        qg = upload(
            mesh_device,
            torch.randn(1, 1, 1, QG_WIDTH, generator=rng).to(torch.bfloat16),
            ttnn.bfloat16,
            memory_config=_sharded(QG_WIDTH, 8),
        )
        u32 = lambda t: upload(mesh_device, t.reshape(1, 1, 1, -1), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ids = u32(torch.randperm(min(blocks, max(position // 4, 512)), generator=rng)[: qa.SELECTION_BLOCKS])
        offsets, sentinel = u32(constants["block_offsets"]), u32(constants["sentinel_pad"])
        keep, fill = u32(rows["row_keep_bits"]), u32(rows["row_fill"])
        owned += [kv, query, qg, ids, offsets, sentinel, keep, fill]
        out_config = _sharded(qa.OUT_WIDTH, 8)
        sparse = selection_row(ids, sentinel, offsets, keep, fill)
        owned.append(sparse)
        built = qa.qsa_attend_select(
            query, qg, ids, offsets, sentinel, keep, fill, kv, memory_config=out_config, qg_first=QG_FIRST
        )
        given = qa.qsa_attend(query, qg, sparse, kv, memory_config=out_config, qg_first=QG_FIRST)
        chain = qa.qsa_attend_select_composed(
            query, qg, ids, offsets, sentinel, keep, fill, kv, memory_config=out_config, qg_first=QG_FIRST
        )
        owned += [built, given, chain]
        for device, (b, g, c) in enumerate(zip(download_shards(built), download_shards(given), download_shards(chain))):
            assert torch.equal(
                b[0, 0, 0], g[0, 0, 0]
            ), f"position {position}: selection differs from selection_row, device {device}"
            pcc = _pcc(b[0, 0, 0].float(), c[0, 0, 0].float())
            print(
                f"RESULT select position {position} device {device}: bitwise to qsa_attend(selection_row); pcc_vs_chain {pcc:.6f}"
            )
            assert pcc > 0.9995
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


def _select_topk_list(score_bits, parts, topk=512):
    """kernels/select_topk.h's list order: ids above the threshold key by index, then the lowest-index ties."""

    keys = [(~b & 0xFFFF) if b & 0x8000 else (b | 0x8000) for b in score_bits]
    key = sorted(keys, reverse=True)[topk - 1]
    greater = [i for i, k in enumerate(keys) if k > key]
    ties = [i for i, k in enumerate(keys) if k == key][: topk - len(greater)]
    return greater + ties


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 2_000_000}], indirect=True)
@pytest.mark.parametrize("position", [16000, 3000])
def test_qsa_attend_topk_selects_in_program(mesh_device, position):
    """The in-program top-512 (select mode 2) gives bitwise the output of qsa_attend_select on the same list (the
    threshold key's lowest-index ties), and stays close to the served chain (TopkLargeIndices, selection_row,
    sparse_sdpa, post-attention); then trace replays."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    qa.prepare(mesh_device)
    rng = torch.Generator().manual_seed(position + 1)
    blocks = CACHE // 4
    rows = qsa.emulate_qsa_position_inputs(position, allocated_compressed_blocks=blocks)
    constants = qsa.qsa_row_constants()
    owned = []
    try:
        kv = upload(
            mesh_device,
            torch.randn(1, 1, CACHE, 512, generator=rng).to(torch.bfloat16),
            ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
        )
        q_host = torch.zeros(1, 32, 1, 512)
        q_host[0, :6, 0, 256:] = torch.randn(6, 256, generator=rng) * 2.0
        query = upload(mesh_device, q_host.to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        qg = upload(
            mesh_device,
            torch.randn(1, 1, 1, QG_WIDTH, generator=rng).to(torch.bfloat16),
            ttnn.bfloat16,
            memory_config=_sharded(QG_WIDTH, 8),
        )
        scores_host = (torch.randn(blocks, generator=rng) * 3).to(torch.bfloat16)
        scores_host[position // 4 :] = qsa.INDEXER_MASK_VALUE  # blocks not yet complete
        scores_host[: position // 8 : 7] = scores_host[3]  # ties
        scores = upload(mesh_device, scores_host.reshape(1, 1, 1, -1), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
        bits = scores_host.view(torch.int16).to(torch.int64) & 0xFFFF
        order = torch.tensor(_select_topk_list(bits.tolist(), qa.PARTS), dtype=torch.int64)
        u32 = lambda t: upload(mesh_device, t.reshape(1, 1, 1, -1), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
        ids = u32(order)
        offsets, sentinel = u32(constants["block_offsets"]), u32(constants["sentinel_pad"])
        keep, fill = u32(rows["row_keep_bits"]), u32(rows["row_fill"])
        owned += [kv, query, qg, scores, ids, offsets, sentinel, keep, fill]
        out_config = _sharded(qa.OUT_WIDTH, 8)
        run = lambda: qa.qsa_attend_topk(
            query, qg, scores, offsets, sentinel, keep, fill, kv, memory_config=out_config, qg_first=QG_FIRST
        )
        selected = run()
        listed = qa.qsa_attend_select(
            query, qg, ids, offsets, sentinel, keep, fill, kv, memory_config=out_config, qg_first=QG_FIRST
        )
        chain_ids = ttnn.experimental.topk_large_indices(scores, k=qa.SELECTION_BLOCKS)
        chain = qa.qsa_attend_select_composed(
            query, qg, chain_ids, offsets, sentinel, keep, fill, kv, memory_config=out_config, qg_first=QG_FIRST
        )
        owned += [selected, listed, chain_ids, chain]
        first = download_shards(selected)
        for device, (a, b, c) in enumerate(zip(first, download_shards(listed), download_shards(chain))):
            assert torch.equal(
                a[0, 0, 0], b[0, 0, 0]
            ), f"position {position}: in-program top-512 differs from its list, device {device}"
            pcc = _pcc(a[0, 0, 0].float(), c[0, 0, 0].float())
            print(
                f"RESULT topk position {position} device {device}: bitwise to qsa_attend_select(list); pcc_vs_chain {pcc:.6f}"
            )
            assert pcc > 0.995  # the chain's TopkLargeIndices may take other blocks among the tied scores

        def check(outputs):
            for device, (got, want) in enumerate(zip(download_shards(outputs[0]), first)):
                assert torch.equal(got[0, 0, 0], want[0, 0, 0]), f"topk replay differs, device {device}"

        replay_trace(mesh_device, lambda: (run(),), check, owned)
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)


@pytest.mark.parametrize("mesh_device", [(1, 4)], indirect=True)
@pytest.mark.parametrize("device_params", [{**DEVICE_PARAMS, "trace_region_size": 20_000_000}], indirect=True)
def test_qsa_attend_in_context_64k_cache(mesh_device):
    """The in-context cost at a 64K-row KV cache (the selection's rows spread over 64 MB of DRAM): 2080 and 77 selected."""

    qa.prepare(mesh_device)
    rng = torch.Generator().manual_seed(64)
    cache = 65536
    kv = upload(
        mesh_device,
        torch.randn(1, 1, cache, 512, generator=rng).to(torch.bfloat16),
        ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
    )
    q_host = torch.zeros(1, 32, 1, 512)
    q_host[0, :6, 0, 256:] = torch.randn(6, 256, generator=rng) * 2.0
    query = upload(mesh_device, q_host.to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    qg = upload(
        mesh_device,
        torch.randn(1, 1, 1, QG_WIDTH, generator=rng).to(torch.bfloat16),
        ttnn.bfloat16,
        memory_config=_sharded(QG_WIDTH, 8),
    )
    prev_in = upload(mesh_device, torch.randn(1, 1, 32, 32, generator=rng), ttnn.bfloat16)
    out_config = _sharded(qa.OUT_WIDTH, 8)
    owned = [kv, query, qg, prev_in]
    try:
        for valid in (2080, 77):
            ids = torch.full((qa.SELECTION,), MASKED, dtype=torch.int64)
            ids[:valid] = torch.randperm(cache, generator=rng)[:valid]
            sel = upload(mesh_device, ids.reshape(1, 1, 1, -1), ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
            owned.append(sel)
            fused_us = _traced_in_context_us(
                mesh_device,
                lambda: qa.qsa_attend(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST),
                prev_in,
            )
            chain_us = _traced_in_context_us(
                mesh_device,
                lambda: qa.qsa_attend_composed(query, qg, sel, kv, memory_config=out_config, qg_first=QG_FIRST),
                prev_in,
            )
            print(
                f"RESULT sel{valid} in-context traced us per step, cache {cache} rows: qsa_attend {fused_us:.2f} "
                f"chain {chain_us:.2f} delta {fused_us - chain_us:+.2f}"
            )
    finally:
        for tensor in owned:
            ttnn.deallocate(tensor)
