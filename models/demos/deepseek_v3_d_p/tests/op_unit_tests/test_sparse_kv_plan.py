# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""ttnn.experimental.sparse_kv_plan: one chip's sparse_kv_dispatch plan from its top-k, bit-for-bit against a host
reference: the indices rewritten to compact pages (owner runs back to back, run base + rank), the rank table the
dispatch lands rows by, and one table slot per owner (header, summary, the owner's blocks' bitmap words)."""

import numpy as np
import pytest
import torch

import ttnn
from models.common.utility_functions import run_for_blackhole
from models.demos.deepseek_v3_d_p.tests.measure.determinism import (
    device_mismatch_marker,
    device_mismatch_marker_is_set,
    merge_device_mismatch_markers,
)
from models.demos.deepseek_v3_d_p.tests.sparse_mla.kv_dispatch_test_data import glm_1m_topk
from models.demos.deepseek_v3_d_p.tests.sparse_mla.sparse_mla_mesh import detect_num_devices

SENTINEL = 0xFFFFFFFF
# plan_table (sparse_kv_plan_constants.hpp)
ACTIVE_BLOCKS, SPLIT_BLOCK, HAS_SPLIT, HAS_SUMMARY, SUMMARY_MAGIC = 3, 4, 7, 10, 0x53554D31
SUMMARY_OFF, SUMMARY_WORDS, BITMAP_OFF = 96, 32, 128
# The box's every chip (Galaxy, LoudBox or QuietBox) and its share of a GLM-5.3 5120-token chunk, which is also the
# cache's block (stripe chunk). The real top-k is the last chunk of a 1,044,480-token prompt.
MESH = {32: (8, 4), 8: (2, 4), 4: (2, 2)}.get(detect_num_devices(), (8, 4))
ROWS = SC = 5120 // (MESH[0] * MESH[1])
TOPK = 2048


def _reference(idx, n, sc, max_rows, split):
    """One chip's plan from its indices [rows, topk] (SENTINEL masked) and chunk start (None: no split): (compact
    indices, rank pages [1 + active blocks, page words], slots: per owner its written words)."""
    wpb = sc // 32
    page_words = -(-max(2 * wpb, 32) // 16) * 16  # (whole 64 B)
    need = np.zeros(max_rows, dtype=bool)
    valid = idx < max_rows  # (the sentinel, and a row past the cache, plan nothing and rewrite to the sentinel)
    need[idx[valid]] = True
    words = (need.reshape(-1, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64)).sum(1).astype(np.uint32)
    counts = need.reshape(-1, 32).sum(1)  # needed rows a word
    blocks = max_rows // sc
    rows = np.flatnonzero(need)
    active = -(-(int(rows[-1]) + 1) // sc) if rows.size else 0
    # word ranks within the owner's run (owner-local order: the owner's blocks in order), and the owners' totals
    word_rank = np.zeros(words.size, dtype=np.int64)
    totals = np.zeros(n, dtype=np.int64)
    by_block = counts.reshape(blocks, wpb)
    for o in range(n):
        c = by_block[o::n].reshape(-1)
        word_rank.reshape(blocks, wpb)[o::n] = (np.cumsum(c) - c).reshape(-1, wpb)
        totals[o] = c.sum()
    bases = np.concatenate(([0], np.cumsum(totals)[:-1]))
    # compact pages: run base + the word's rank + the needed rows below the row in its word
    below = np.cumsum(need.reshape(-1, 32), axis=1) - need.reshape(-1, 32)
    page_of = bases[(np.arange(max_rows) // sc) % n] + np.repeat(word_rank, 32) + below.reshape(-1)
    compact = np.full(idx.shape, SENTINEL, dtype=np.int64)
    compact[valid] = page_of[idx[valid]]
    rank = np.zeros((1 + active, page_words), dtype=np.int64)
    rank[0, :n] = bases
    rank[1:, :wpb] = word_rank[: active * wpb].reshape(active, wpb)
    rank[1:, wpb : 2 * wpb] = words[: active * wpb].reshape(active, wpb)
    slots = []
    for o in range(n):
        owner_blocks = -(-(active - o) // n) if active > o else 0
        bitmap = words.reshape(blocks, wpb)[o::n][:owner_blocks].reshape(-1)
        # (written as whole 64 B: the bitmap words, then zeros to the next 16 words)
        slot = np.zeros(-(-(BITMAP_OFF + bitmap.size) // 16) * 16, dtype=np.int64)
        slot[ACTIVE_BLOCKS] = active
        slot[SPLIT_BLOCK], slot[HAS_SPLIT] = (active, 0) if split is None else (split // sc, 1)
        if bitmap.size <= SUMMARY_WORDS * 32:
            slot[HAS_SUMMARY] = SUMMARY_MAGIC
            for u in np.flatnonzero(bitmap):
                slot[SUMMARY_OFF + u // 32] |= 1 << (u % 32)
        slot[BITMAP_OFF : BITMAP_OFF + bitmap.size] = bitmap
        slots.append(slot)
    return compact, rank, slots


def _clustered_indices(rng, n_dev, rows, topk, prefix):
    """Top-k-like picks: each chip's queries share a few hot regions, so neighbouring rows overlap."""
    centers = rng.integers(0, prefix, size=(n_dev, 1, 64, 1))
    idx = (centers + rng.integers(0, 64, size=(n_dev, rows, 64, topk // 64))) % prefix
    idx = idx.reshape(n_dev, rows, topk).astype(np.int64)
    idx[rng.random(idx.shape) < 0.05] = SENTINEL
    return idx


_FABRIC = pytest.mark.parametrize(
    "device_params",
    [
        {
            "fabric_config": ttnn.FabricConfig.FABRIC_2D,
            "reliability_mode": ttnn.FabricReliabilityMode.RELAXED_INIT,
        }
    ],
    indirect=True,
)
_BOX = pytest.mark.parametrize("mesh_device", [MESH], ids=[f"{MESH[0]}x{MESH[1]}"], indirect=True)


def _device_indices(mesh_device, idx):
    n_dev, rows, topk = idx.shape
    return ttnn.from_torch(
        torch.from_numpy(idx.reshape(1, 1, n_dev * rows, topk).astype(np.uint32).view(np.int32)),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )


def _device_scalar(mesh_device, value):
    return ttnn.from_torch(
        torch.tensor([[[[value]]]], dtype=torch.int32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )


def _per_chip(t):
    """[chips, ...] uint32 host copy of each chip's tensor."""
    return np.stack([(ttnn.to_torch(c).to(torch.int64).numpy() & 0xFFFFFFFF) for c in ttnn.get_device_tensors(t)])


@run_for_blackhole()
@_FABRIC
@_BOX
@pytest.mark.parametrize(
    "max_rows, prefix",
    [
        (10240, 10240),
        (10240, "masked_chip"),
        (1044480, 1044480),
        (1044480, 61440),
        (1044480, "L14"),
        (1044480, "L58"),
        (1044480, "L62"),
        (1310720, 1310720),
    ],
    ids=[
        "10k",
        "10k_one_chip_all_masked",
        "1M",
        "1M_cap_60k_prefix",
        "1M_real_L14",
        "1M_real_L58",
        "1M_real_L62",
        "1.25M_slots_past_the_summary",
    ],
)
@pytest.mark.parametrize("start_form", ["tensor", "value", "none"])
def test_sparse_kv_plan_matches_reference(mesh_device, max_rows, prefix, start_form):
    n_dev = mesh_device.get_num_devices()
    rng = np.random.default_rng(0)
    if prefix == "masked_chip":
        # A chip whose every query row is masked (e.g. all padding) plans nothing and needs nothing sent.
        idx = _clustered_indices(rng, n_dev, ROWS, TOPK, max_rows)
        idx[3] = SENTINEL
    elif isinstance(prefix, str):
        idx = glm_1m_topk(prefix[1:]).reshape(n_dev, ROWS, TOPK)
        idx[idx < 0] = SENTINEL
    else:
        idx = _clustered_indices(rng, n_dev, ROWS, TOPK, prefix)
    tt_idx = _device_indices(mesh_device, idx)

    # Treat the last 5120 rows as the current chunk: the prefix is the blocks before it (none: no chunk start, every
    # row in the prefix).
    split = None if start_form == "none" else max_rows - 5120
    plan_kw = dict(stripe_chunk=SC, max_rows=max_rows)
    if start_form == "tensor":
        plan_kw["chunk_start_tensor"] = _device_scalar(mesh_device, split)
    elif start_form == "value":
        # A plan for an earlier chunk first, so the one checked reuses its program with the start patched in.
        ttnn.experimental.sparse_kv_plan(tt_idx, chunk_start=split - 5120, **plan_kw)
        plan_kw["chunk_start"] = split
    table, compact, rank = ttnn.experimental.sparse_kv_plan(tt_idx, **plan_kw)

    got_table = _per_chip(table).reshape(n_dev, n_dev, -1)
    got_compact = _per_chip(compact).reshape(n_dev, ROWS, TOPK)
    got_rank = _per_chip(rank).reshape(n_dev, 1 + max_rows // SC, -1)
    bad = []
    for d in range(n_dev):
        want_compact, want_rank, want_slots = _reference(idx[d], n_dev, SC, max_rows, split)
        checks = {
            "compact": np.array_equal(got_compact[d], want_compact),
            # (pages past the active blocks are not written)
            "rank": np.array_equal(got_rank[d, : want_rank.shape[0]], want_rank),
            # (each slot's words past its owner's active blocks are not written)
            "slots": all(np.array_equal(got_table[d, o, : s.size], s) for o, s in enumerate(want_slots)),
            # (1.25M: an owner's slot outgrows the summary, so its words carry none)
            "no_summary": max_rows <= 1044480 or any(s[HAS_SUMMARY] == 0 for s in want_slots),
        }
        bad += [(d, k) for k, ok in checks.items() if not ok]
    assert not bad, f"device plan differs from the host reference: {bad[:8]}"


def _masked_mismatch_marker(reference, actual, mask):
    """Per chip, non-zero when `actual` differs from `reference` anywhere `mask` is set (the words the plan wrote)."""
    mismatch = ttnn.multiply(ttnn.ne(reference, actual, dtype=ttnn.bfloat16), mask)
    marker = ttnn.max(mismatch)
    ttnn.deallocate(mismatch)
    return marker


def _mask(mesh_device, written):
    """A per-chip 0/1 bfloat16 mask from [chips, rows, words] host flags."""
    n_dev, rows, words = written.shape
    return ttnn.from_torch(
        torch.from_numpy(written.astype(np.float32)).reshape(1, 1, n_dev * rows, words),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh_device, dim=2),
    )


@run_for_blackhole()
@_FABRIC
@_BOX
def test_sparse_kv_plan_determinism(mesh_device):
    """The plan, repeated on the same 1M-row indices, writes its outputs bit-identically. Compared on device; only the
    words the plan writes count (each slot's header, summary and active bitmap words; the active rank pages)."""
    n_dev = mesh_device.get_num_devices()
    max_rows, runs = 1044480, 10
    idx = _clustered_indices(np.random.default_rng(1), n_dev, ROWS, TOPK, max_rows)
    tt_idx = _device_indices(mesh_device, idx)
    plan_kw = dict(stripe_chunk=SC, max_rows=max_rows, chunk_start_tensor=_device_scalar(mesh_device, max_rows - 5120))
    ref = ttnn.experimental.sparse_kv_plan(tt_idx, **plan_kw)

    table_written = np.zeros((n_dev, ref[0].shape[2], ref[0].shape[3]), dtype=bool)
    rank_written = np.zeros((n_dev, ref[2].shape[2], ref[2].shape[3]), dtype=bool)
    for d in range(n_dev):
        _, want_rank, want_slots = _reference(idx[d], n_dev, SC, max_rows, max_rows - 5120)
        for o, s in enumerate(want_slots):
            table_written[d, o, : s.size] = True
        rank_written[d, : want_rank.shape[0]] = True
    masks = [_mask(mesh_device, table_written), None, _mask(mesh_device, rank_written)]
    marker = None
    for _ in range(runs - 1):
        outs = ttnn.experimental.sparse_kv_plan(tt_idx, **plan_kw)
        for r, o, m in zip(ref, outs, masks):
            new = device_mismatch_marker(r, o) if m is None else _masked_mismatch_marker(r, o, m)
            marker = merge_device_mismatch_markers(marker, new)
            ttnn.deallocate(o)
    assert not device_mismatch_marker_is_set(marker), f"a plan differs from the first of {runs}"
