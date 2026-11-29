# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""One QSA attention layer's verify pass (k = 3: n = 4 inputs per user, all 32 users) at long context on the Galaxy
(8, 4): Flash-Next dims, random weights, the real 2048 budget, YaRN RoPE, fp8 KV. TEN-149: the vLLM warm-up at
max_model_len 1,048,576 failed in the verify pass's index rows (SlotQSAIndexer._index_rows): the last-token row was
copied once per query with ttnn.repeat, whose row-major path stages a whole fp32 row (4 x width B, width 262,144 at
1M) in L1 twice, over L1. The compare now broadcasts the row against the query column itself. Hardware only
(sparse_sdpa).

Per case (max_seq_len 1M: width 262,144, the widest decode trace; 128K: width 32,768, where the old code ran too), every
user's inputs at the last positions of its context (input 0 at max_seq_len - n - a few per user), the block cache
filled with random keys (the selection must not be trivial; cache contents do not matter for the L1 failure):
- test_index_rows_equal_single_rows: _index_rows over the n rows == n single-row (decode) calls, bitwise, every chip:
  the selected tokens of the verify pass are the decode's;
- test_verify_pass_equal_per_input: forward_verify_slots == n forward_decode_slots from the same block sum, every output
  row bitwise: the whole verify pass runs at that width (nothing over L1) and gives the decode's rows;
- test_fast_scores_same_selection (TEN-149, QWEN38_QSA_FAST_SCORES): _index_rows with the fast block scores (two
  width-split matmuls, SlotQSAIndexer._fast_block_scores) and with the stacked ones (_block_scores), verify rows (n = 4)
  and a decode row (n = 1): the same index rows, every chip. The selection must not depend on the switch; a difference
  prints how many rows differ and the overlap of their kept tokens before the test fails.
"""

import dataclasses
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, to_rows
from models.demos.qwen38_flash_next.tests.test_galaxy_qsa_attention import ONE_M, _build
from models.demos.qwen38_flash_next.tt.slot_attention import decode_width, verify_attention_rows
from models.demos.qwen38_flash_next.tt.slots import per_chip, per_chip_positions

pytestmark = pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")

K = 3  # drafts per pass: n = K + 1 rows per user
BUDGET = 2048  # the served QSA budget (block_topk 512)
CONTEXTS = [pytest.param(ONE_M, id="1M"), pytest.param(ONE_M // 8, id="128K")]
USER_SPREAD = 3  # input 0 of user u at max_seq_len - n - USER_SPREAD * u: different positions, blocks and tails


def _chips(t):
    return [ttnn.to_torch(c) for c in ttnn.get_device_tensors(t)]


def _setup(mesh_device, max_seq_len):
    """The attention layer with its caches, the block cache random, the block sum in prefix slots at slot 0 -> (attn,
    rope tables, the input-0 positions [rows, cols], the width)."""
    _, _, attn, tables, indexer_cfg = _build(mesh_device, BUDGET, max_seq_len, ttnn.fp8_e4m3, yarn=True)
    attn.reset_state()
    idx = attn.indexer
    rows, cols = mesh_device.shape
    selection = SimpleNamespace(
        own_sel=per_chip(mesh_device, torch.zeros(rows, cols, 1, 1), ttnn.float32, layout=ttnn.TILE_LAYOUT), slots=K + 1
    )
    idx.enable_prefix_slots(selection, K)
    blocks = idx._block_cache.shape[-2]
    g = torch.Generator().manual_seed(149)
    keys = ttnn.from_torch(
        torch.randn(1, 1, blocks, indexer_cfg.head_dim, generator=g),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
    )
    ttnn.copy(keys, idx._block_cache)
    ttnn.deallocate(keys)
    n = K + 1
    start = max_seq_len - n - USER_SPREAD * torch.arange(rows * cols).reshape(rows, cols)
    last = start + n - 1
    width = decode_width(int(((last + 1) // indexer_cfg.compress_ratio).max()), indexer_cfg.block_topk, blocks)
    return attn, tables, start, width


def _steps(mesh_device, attn, tables, start, width):
    """The n decode steps of the pass (every user takes every input): input t at start + t, all at one width."""
    rows, cols = mesh_device.shape
    active = torch.ones(rows, cols, dtype=torch.bool)
    steps = []
    for t in range(K + 1):
        p = start + t
        qsa = attn.indexer.decode_inputs(p, active, width=width)
        cos_h, sin_h = tables.host(p.flatten())
        shape = (rows, cols, 1, cos_h.shape[-1])
        cos, sin = (
            per_chip(mesh_device, x.reshape(shape), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT) for x in (cos_h, sin_h)
        )
        steps.append(
            SimpleNamespace(
                cos=cos, sin=sin, rows=per_chip_positions(mesh_device, p), positions=p, active=active, qsa=qsa
            )
        )
    return steps


def _free(steps, owned):
    for s in steps:
        s.qsa.free()
        for t in (s.cos, s.sin, s.rows):
            ttnn.deallocate(t)
    for t in owned:
        ttnn.deallocate(t)


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("max_seq_len", CONTEXTS)
def test_index_rows_equal_single_rows(mesh_device, max_seq_len):
    attn, tables, start, width = _setup(mesh_device, max_seq_len)
    idx, n = attn.indexer, K + 1
    steps, owned = _steps(mesh_device, attn, tables, start, width), []
    rows = verify_attention_rows(steps, owned, max_seq_len)
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, idx.cfg.n_heads, n, idx.cfg.head_dim, generator=g)

    def upload(x):
        return ttnn.from_torch(
            x,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
        )

    out = idx._index_rows(upload(q), rows.qsa)  # consumes its q
    got = [c.to(torch.int64) for c in _chips(out)]
    ttnn.deallocate(out)
    assert tuple(got[0].shape[-2:]) == (n, idx.cfg.index_width), got[0].shape
    differ = []
    for t, step in enumerate(steps):
        one = idx._index_rows(upload(q[:, :, t : t + 1]), step.qsa)
        want = [c.to(torch.int64) for c in _chips(one)]
        ttnn.deallocate(one)
        differ += [(t, c) for c in range(len(got)) if not torch.equal(got[c][..., t : t + 1, :], want[c])]
    _free(steps, owned)
    assert not differ, f"width {width}: index rows differ from the decode's at (input, chip) {differ[:8]}"
    print(f"VERIFY_LONG index_rows max_seq_len={max_seq_len} width={width} n={n}: n rows == n decode rows, bitwise")


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("max_seq_len", CONTEXTS)
def test_verify_pass_equal_per_input(mesh_device, max_seq_len):
    attn, tables, start, width = _setup(mesh_device, max_seq_len)
    idx, n = attn.indexer, K + 1
    rows_n, cols = mesh_device.shape
    dim = attn.model_args.dim
    g = torch.Generator().manual_seed(8)
    x = torch.randn(rows_n, 1, n * cols, dim, generator=g).to(torch.bfloat16)  # token-major: input t's cols rows

    steps = _steps(mesh_device, attn, tables, start, width)
    acc, ahead = ttnn.clone(idx._acc), ttnn.clone(idx._acc_ahead)
    want = []
    for t, s in enumerate(steps):  # forward_decode_slots frees its input: one upload each
        x_t = to_rows(mesh_device, x[:, :, t * cols : (t + 1) * cols])
        y = attn.forward_decode_slots(x_t, s.cos, s.sin, s.rows, s.positions, s.active, qsa=s.qsa)
        want.append(_chips(y))
        ttnn.deallocate(y)
    ttnn.copy(acc, idx._acc)  # the same start sum for the rows pass (slot 0 = the live sum)
    ttnn.copy(ahead, idx._acc_ahead)

    owned = []
    rows = verify_attention_rows(steps, owned, max_seq_len)
    x_all = to_rows(mesh_device, x)
    y = attn.forward_verify_slots(x_all, rows)
    got = _chips(y)
    ttnn.deallocate(y)
    for t in (x_all, acc, ahead):
        ttnn.deallocate(t)
    _free(steps, owned)
    differ = [
        (t, c)
        for t in range(n)
        for c in range(len(got))
        if not torch.equal(got[c][..., t * cols : (t + 1) * cols, :], want[t][c])
    ]
    assert not differ, f"width {width}: verify rows differ from the per-input decode at (input, chip) {differ[:8]}"
    print(f"VERIFY_LONG layer max_seq_len={max_seq_len} width={width} n={n}: verify pass == {n} decode steps, bitwise")


def _kept_overlap(a, b):
    """The share of row a's kept tokens (not SENTINEL) that row b keeps too."""
    sentinel = 0xFFFFFFFF
    kept_a = {int(t) & sentinel for t in a.flatten()} - {sentinel}
    kept_b = {int(t) & sentinel for t in b.flatten()} - {sentinel}
    return len(kept_a & kept_b) / max(1, len(kept_a))


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("max_seq_len", CONTEXTS)
def test_fast_scores_same_selection(mesh_device, max_seq_len):
    attn, tables, start, width = _setup(mesh_device, max_seq_len)
    idx, n = attn.indexer, K + 1
    steps, owned = _steps(mesh_device, attn, tables, start, width), []
    rows = verify_attention_rows(steps, owned, max_seq_len)
    g = torch.Generator().manual_seed(9)
    q = torch.randn(1, idx.cfg.n_heads, n, idx.cfg.head_dim, generator=g)

    def index_rows(fast, x, qsa):
        idx.cfg = dataclasses.replace(idx.cfg, fast_scores=fast)
        assert (idx._score_plan(x.shape[-2], width) is not None) == fast, "the fast path must have a plan here"
        out = idx._index_rows(
            ttnn.from_torch(
                x,
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
                device=mesh_device,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh_device),
            ),
            qsa,
        )
        chips = [c.to(torch.int64) for c in _chips(out)]
        ttnn.deallocate(out)
        return chips

    report = []
    try:
        for name, x, qsa in (("verify", q, rows.qsa), ("decode", q[:, :, :1], steps[0].qsa)):
            fast, stacked = index_rows(True, x, qsa), index_rows(False, x, qsa)
            differ = [
                (c, i)
                for c in range(len(fast))
                for i in range(x.shape[-2])
                if not torch.equal(fast[c][..., i, :], stacked[c][..., i, :])
            ]
            overlap = [_kept_overlap(fast[c][..., i, :], stacked[c][..., i, :]) for c, i in differ]
            line = f"{name}: {len(differ)} of {len(fast) * x.shape[-2]} rows differ"
            if overlap:
                line += f", kept-token overlap min {min(overlap):.4f} mean {sum(overlap) / len(overlap):.4f}"
            print(f"VERIFY_LONG fast_scores max_seq_len={max_seq_len} width={width} {line}")
            report.append((name, differ))
    finally:
        idx.cfg = dataclasses.replace(idx.cfg, fast_scores=True)
        _free(steps, owned)
    bad = [(name, differ[:8]) for name, differ in report if differ]
    assert not bad, f"width {width}: fast and stacked block scores select differently at (chip, row): {bad}"
