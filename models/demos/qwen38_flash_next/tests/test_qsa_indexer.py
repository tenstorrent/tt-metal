# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QSA indexer with Flash-Next dims (random weights) against the official HF Qwen4ExpTextQSAIndexer.

Host tests pin down what the device indexer must reproduce: the dense causal mask while a query sees at most
indexer_budget // indexer_compress_ratio complete blocks, and above that the top blocks plus the partial tail.
Device tests (single chip, then the 8x4 Galaxy) compare tt/qsa_indexer.py against that reference mask.
"""

import os
from dataclasses import replace

import pytest
import torch

import ttnn
from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import (
    SENTINEL,
    IndexerConfig,
    Qwen38QSAIndexer,
    causal_rows,
    kept_tokens,
    score_groups,
    tail_rows,
)
from models.demos.qwen38_flash_next.tt.slot_attention import PrefillChunk, SlotQSAIndexer
from models.demos.qwen38_flash_next.tt.slots import per_chip

# A block selection is only defined up to ties: relu zeroes many scores, and when the top-k boundary falls on
# tied (often zero) scores, HF and the device may keep different tied blocks, both correct. The device scores
# are bf16, so blocks within SCORE_TOL (relative to the query's top score) of the boundary may also swap.
SCORE_TOL = 0.01
# Cached pooled block keys (bf16) vs the fp32 HF ones.
BLOCK_KEY_PCC = 0.99


def _mask(seq_len, seed=0):
    cfg = ref.text_config()
    torch.manual_seed(seed + 1)
    x = torch.randn(1, seq_len, cfg.hidden_size).to(torch.bfloat16)
    return cfg, ref.run_qsa_indexer(ref.qsa_indexer(cfg, seed), cfg, x)[0, 0]


def _blocks(mask, ratio):
    """Token mask [T, T] -> block mask [T, T / ratio] (a block is kept or dropped whole)."""
    T = mask.shape[-1]
    return mask[:, : T // ratio * ratio].view(T, T // ratio, ratio)[..., 0]


def _selection_errors(kept_blocks, scores, k, tol=0.0):
    """Blocks wrongly kept or dropped by a top-k selection, given the reference scores [T, n_blocks] (-inf =
    not visible as a complete block). Per query, with s_k = its k-th largest score: every block above
    s_k + tol must be kept, and no block below s_k - tol may be; tol is relative to the query's top score."""
    sparse = torch.isfinite(scores).sum(-1) > k  # queries that drop blocks
    s = scores[sparse]
    kept = kept_blocks[sparse] & torch.isfinite(s)  # the partial tail block is always kept, it is not a choice
    s_k = s.topk(k, dim=-1).values[:, -1:]
    margin = tol * s.max(-1, keepdim=True).values
    must, may = s > s_k + margin, s >= s_k - margin
    return int(((must & ~kept) | (kept & ~may)).sum()), int(sparse.sum())


# 2051: the longest T at the budget (last query: 512 complete blocks + 3 tail tokens).
@pytest.mark.parametrize("seq_len", [128, 2048, 2051])
def test_hf_qsa_indexer_is_causal_below_budget(seq_len):
    _, mask = _mask(seq_len)
    assert torch.equal(mask, torch.ones(seq_len, seq_len, dtype=torch.bool).tril())


@pytest.mark.parametrize("seq_len", [2070, 2176, 4096])
def test_hf_qsa_indexer_selects_top_blocks_and_tail(seq_len):
    cfg, mask = _mask(seq_len)
    ratio = cfg.indexer_compress_ratio
    max_blocks = cfg.indexer_budget // ratio
    causal = torch.ones(seq_len, seq_len, dtype=torch.bool).tril()
    assert not (mask & ~causal).any(), "a query sees a future token"

    for t in range(seq_len):
        visible = t + 1
        blocks, tail = divmod(visible, ratio)
        row = mask[t]
        assert row.sum() == ratio * min(blocks, max_blocks) + tail, f"query {t}"
        assert row[blocks * ratio : visible].all(), f"query {t}: partial tail block not kept"
        per_block = row[: blocks * ratio].view(blocks, ratio)
        assert (per_block.all(-1) | ~per_block.any(-1)).all(), f"query {t}: a block is only partly selected"


def test_hf_qsa_block_scores_reproduce_the_hf_selection():
    """ref.qsa_block_scores (vectorised, used to judge the device selection) agrees with the HF per-query loop."""
    seq_len = 2176
    cfg = ref.text_config()
    torch.manual_seed(1)
    x = torch.randn(1, seq_len, cfg.hidden_size).to(torch.bfloat16)
    m = ref.qsa_indexer(cfg)
    hf_blocks = _blocks(ref.run_qsa_indexer(m, cfg, x)[0, 0], cfg.indexer_compress_ratio)
    scores = ref.qsa_block_scores(m, cfg, x)[0]
    errors, queries = _selection_errors(hf_blocks, scores, cfg.indexer_budget // cfg.indexer_compress_ratio)
    assert queries > 0 and errors == 0, f"{errors} blocks differ from the HF selection beyond ties"


# ------------------------------------------------------------------------------------------- index rows (host)
def test_index_rows_keep_every_token_below_the_budget():
    rows = causal_rows(0, 2051, 2176)
    assert torch.equal(kept_tokens(rows, 2051), torch.ones(2051, 2051, dtype=torch.bool).tril())
    _assert_index_rows(rows, "causal rows")


def test_index_rows_tail():
    """The partial tail block of query t: (t + 1) // 4 * 4 .. t, i.e. 0..3 tokens, then sentinels."""
    rows = tail_rows(2048, 2060, 4, 128)
    for i, t in enumerate(range(2048, 2060)):
        n = (t + 1) % 4
        assert rows[i, :n].tolist() == list(range(t + 1 - n, t + 1)), f"query {t}: {rows[i, :4].tolist()}"
        assert (rows[i, n:] == SENTINEL).all()
    _assert_index_rows(rows, "tail rows")


# (start, first, end, padded, rows): a chunk crossing the budget, an all-sparse chunk in many groups, a padded last chunk
# whose first sparse query is not tile aligned, and one group of a single tile.
@pytest.mark.parametrize(
    "start, first, end, padded, rows",
    [
        (2048, 2051, 3072, 1024, 2048),
        (3072, 3072, 4096, 1024, 96),
        (2048, 2051, 2070, 128, 32),
        (0, 2051, 2176, 2176, 32),
    ],
)
def test_score_groups_keep_every_sparse_query_once(start, first, end, padded, rows):
    groups = score_groups(start, first, end, padded, rows)
    assert groups[0][2] == first and groups[-1][3] == end
    for (a, b, lo, hi), nxt in zip(groups, groups[1:] + [None]):
        assert a % 32 == 0 and b % 32 == 0 and b - a <= rows and b <= padded, (a, b)
        assert start + a <= lo < hi <= start + b, (a, b, lo, hi)  # the kept queries are rows of the scored ones
        if nxt is not None:
            assert hi == nxt[2], "a query is skipped or kept twice"


def test_kept_tokens_ignores_sentinels_in_int32():
    """Device index rows come back as int32: SENTINEL is -1 there."""
    rows = torch.tensor([[3, 1, SENTINEL, SENTINEL]]).to(torch.int32)
    assert kept_tokens(rows, 5).tolist() == [[False, True, False, True, False]]


def _assert_index_rows(rows, what):
    """sparse_sdpa's contract for index rows [S, width]: valid entries first, then only SENTINEL; no duplicates."""
    rows = torch.as_tensor(rows).to(torch.int64) & 0xFFFFFFFF
    valid = rows != SENTINEL
    n_valid = valid.sum(-1, keepdim=True)
    assert torch.equal(valid, torch.arange(rows.shape[-1])[None] < n_valid), f"{what}: sentinels are not a tail"
    for r in range(rows.shape[0]):
        kept = rows[r, : int(n_valid[r])]
        assert kept.unique().numel() == kept.numel(), f"{what}: row {r} repeats a position"


def _device_kept(mesh_device, indices, n_keys, what):
    """Device index rows [1, 1, S, width] -> bool [rows, cols, S, n_keys] (True = attended), checking the index-row
    contract on every chip."""
    rows, cols = mesh_device.shape
    raw = ttnn.to_torch(
        indices, mesh_composer=ttnn.ConcatMesh2dToTensor(mesh_device, mesh_shape=(rows, cols), dims=(0, 1))
    )
    raw = raw.reshape(rows, cols, *raw.shape[2:])
    out = torch.zeros(rows, cols, raw.shape[-2], n_keys, dtype=torch.bool)
    for r in range(rows):
        for c in range(cols):
            _assert_index_rows(raw[r, c], f"{what} chip ({r}, {c})")
            out[r, c] = kept_tokens(raw[r, c], n_keys)
    return out


# ------------------------------------------------------------------------------------------- device
def _device_indexer(mesh_device, seq_len):
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=seq_len)
    cfg = ref.text_config()
    hf_indexer = ref.qsa_indexer(cfg)
    indexer = Qwen38QSAIndexer(mesh_device, IndexerConfig.from_args(args), ref.state_dict(hf_indexer))
    return args, cfg, hf_indexer, indexer


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
# 2051: the longest T at the budget (last query: 512 complete blocks + 3 tail tokens).
@pytest.mark.parametrize("seq_len", [128, 2048, 2051])
def test_qsa_indexer_keeps_every_token_below_budget(mesh_device, seq_len):
    args, _, _, indexer = _device_indexer(mesh_device, seq_len)
    x = ttnn.from_torch(
        torch.zeros(1, 1, seq_len, args.dim), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    kept = _device_kept(mesh_device, indexer.forward_prefill(x, None, None), seq_len, f"T={seq_len}")[0, 0]
    assert torch.equal(kept, torch.ones(seq_len, seq_len, dtype=torch.bool).tril())


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
# 2176: the smallest T above the budget whose blocks fill whole tiles (544 blocks); 4096: 1024 blocks;
# 2070: not tile aligned, padded to 2176 inside the indexer.
@pytest.mark.parametrize("seq_len", [2176, 4096, 2070])
def test_qsa_indexer_prefill_matches_hf(mesh_device, seq_len):
    args, cfg, hf_indexer, indexer = _device_indexer(mesh_device, seq_len)
    ratio = cfg.indexer_compress_ratio

    torch.manual_seed(1)
    x = torch.randn(1, seq_len, args.dim).to(torch.bfloat16)
    reference = ref.run_qsa_indexer(hf_indexer, cfg, x)[0, 0]  # bool [T, T]

    cos, sin = args.rope_tables.prefill(mesh_device, seq_len)
    x_tt = ttnn.from_torch(x[None], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    kept = _device_kept(mesh_device, indexer.forward_prefill(x_tt, cos, sin), seq_len, f"T={seq_len}")[0, 0]
    _assert_selection_matches_hf(kept, reference, ref.qsa_block_scores(hf_indexer, cfg, x)[0], cfg, f"T={seq_len}")


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
# 128 + 4: short, the indexer stays off. 2048 + 5: the indexer turns on during decode (position 2051 is the first to
# see 513 complete blocks), and position 2051 completes a block. 2176 + 4: sparse from the first step; position 2179
# completes a block. 2070 + 4: the prefill is padded to 2176, so decode overwrites cached padding; position 2071
# completes a block.
# With max_seq_len (default: prefill + steps) the limit is the max_seq_len given to reset_state, not the cache
# capacity (2074 is rounded up to 2176 rows): 2070 + 5 over 2074 must fail at position 2074, and a 2080-token prefill
# over 2074 must fail, although its padded length fits the cache.
@pytest.mark.parametrize(
    "prefill_len, steps, max_seq_len",
    [(128, 4, None), (2048, 5, None), (2176, 4, None), (2070, 4, None), (2070, 5, 2074), (2080, 0, 2074)],
    ids=["128+4", "2048+5", "2176+4", "2070+4", "2070+5-over-2074", "2080-over-2074"],
)
def test_qsa_indexer_decode_matches_hf(mesh_device, expect_error, prefill_len, steps, max_seq_len):
    """Prefill, then decode one token at a time. The HF reference is the full-sequence pass: the indexer is causal,
    so decode position t selects what row t of the full prefill selects."""
    total = prefill_len + steps
    limit = max_seq_len or total
    args, cfg, hf_indexer, indexer = _device_indexer(mesh_device, total)
    indexer.reset_state(limit)

    torch.manual_seed(1)
    x = torch.randn(1, total, args.dim).to(torch.bfloat16)
    reference = ref.run_qsa_indexer(hf_indexer, cfg, x)[0, 0]  # bool [total, total]
    scores = ref.qsa_block_scores(hf_indexer, cfg, x)[0]  # [total, total / ratio]

    def upload(t):
        return ttnn.from_torch(t[None], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    cos, sin = args.rope_tables.prefill(mesh_device, prefill_len)
    if prefill_len > limit:
        with expect_error(AssertionError, f"prefill to {prefill_len} tokens exceeds max_seq_len {limit}"):
            indexer.forward_prefill(upload(x[:, :prefill_len]), cos, sin)
        return
    indexer.forward_prefill(upload(x[:, :prefill_len]), cos, sin)
    # A caller at a different position than the indexer (e.g. a skipped step) must fail before anything changes.
    with expect_error(AssertionError, f"decode position {prefill_len + 1} does not match the indexer's position"):
        indexer.forward_decode(upload(x[:, prefill_len : prefill_len + 1]), pos=prefill_len + 1)

    for t in range(prefill_len, total):
        if t >= limit:
            with expect_error(AssertionError, f"position {t} exceeds max_seq_len {limit}"):
                indexer.forward_decode(upload(x[:, t : t + 1]), pos=t)
            return
        indices = indexer.forward_decode(upload(x[:, t : t + 1]), pos=t)
        row = _device_kept(mesh_device, indices, limit, f"position {t}")[0, 0, 0]
        differ = _assert_decode_step(row, t, reference, scores, cfg, f"position {t}")
        if (prefill_len, steps) == (2048, 5):
            _assert_budget_boundary(row, t, reference, cfg, f"position {t}")
        if (t + 1) // cfg.indexer_compress_ratio > cfg.indexer_budget // cfg.indexer_compress_ratio:
            print(f"QSA indexer decode position {t}: {differ} blocks differ from HF, none beyond the tolerance")

    cached = ttnn.to_torch(indexer._block_cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0]
    worst = _assert_block_cache(cached, ref.qsa_block_keys(hf_indexer, cfg, x)[0], f"{prefill_len}+{steps}")
    print(f"QSA indexer {prefill_len}+{steps}: block cache vs HF pooled keys, worst block PCC {worst:.6f}")


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
# 4096 / 1024: the third chunk crosses the budget (queries 2048..2050 dense, 2051.. sparse), the fourth is all sparse.
# 4224 / 2048: a short last chunk (128). 2070 / 1024: a last chunk of 22 tokens, padded inside the indexer, crossing the
# budget. groups: the scores of a chunk in groups of 64 queries (SCORE_BYTES lowered), as at long sequences.
@pytest.mark.parametrize(
    "seq_len, chunk, groups",
    [(4096, 1024, False), (4224, 2048, False), (2070, 1024, False), (4096, 1024, True)],
    ids=["4096-by-1024", "4224-by-2048", "2070-by-1024", "4096-by-1024-groups"],
)
def test_qsa_indexer_chunked_prefill_matches_hf(mesh_device, monkeypatch, seq_len, chunk, groups):
    """Chunked prefill: each chunk continues the key caches of the previous ones, and its queries score every block
    so far. The rows of all chunks must make the HF selection of the whole prompt, and decode must continue after it."""
    from models.demos.qwen38_flash_next.tt import qsa_indexer as module

    steps = 4
    total = seq_len + steps
    args, cfg, hf_indexer, indexer = _device_indexer(mesh_device, total)
    if groups:
        monkeypatch.setattr(module, "SCORE_BYTES", 4 * cfg.indexer_n_heads * (seq_len // 4) * 64)
    indexer.reset_state(total)

    torch.manual_seed(1)
    x = torch.randn(1, total, args.dim).to(torch.bfloat16)
    reference = ref.run_qsa_indexer(hf_indexer, cfg, x)[0, 0]  # bool [total, total]
    scores = ref.qsa_block_scores(hf_indexer, cfg, x)[0]  # [total, total / ratio]

    def upload(t):
        return ttnn.from_torch(t[None], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    kept = []
    for start in range(0, seq_len, chunk):
        end = min(start + chunk, seq_len)
        cos, sin = args.rope_tables.prefill(mesh_device, end - start, start=start)
        indices = indexer.forward_prefill(upload(x[:, start:end]), cos, sin, start=start)
        kept.append(_device_kept(mesh_device, indices, seq_len, f"chunk {start}..{end}")[0, 0])
    T = seq_len
    what = f"T={seq_len} in chunks of {chunk}"
    _assert_selection_matches_hf(
        torch.cat(kept), reference[:T, :T], scores[:T, : T // cfg.indexer_compress_ratio], cfg, what
    )

    for t in range(seq_len, total):
        row = _device_kept(mesh_device, indexer.forward_decode(upload(x[:, t : t + 1]), pos=t), total, f"position {t}")
        _assert_decode_step(row[0, 0, 0], t, reference, scores, cfg, f"{what}, position {t}")
    cached = ttnn.to_torch(indexer._block_cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0]
    worst = _assert_block_cache(cached, ref.qsa_block_keys(hf_indexer, cfg, x)[0], what)
    print(f"QSA indexer {what}: block cache vs HF pooled keys, worst block PCC {worst:.6f}")


@torch.no_grad()
@pytest.mark.parametrize("mesh_device", [(1, 1)], ids=["1x1"], indirect=True)
def test_qsa_indexer_chunk_must_continue_the_sequence(mesh_device, expect_error):
    """A chunk must start where the sequence ends, on a 128-position tile, after reset_state."""
    args, _, _, indexer = _device_indexer(mesh_device, 1024)
    x = ttnn.from_torch(
        torch.zeros(1, 1, 128, args.dim), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    cos, sin = args.rope_tables.prefill(mesh_device, 128, start=256)
    with expect_error(AssertionError, "a prefill chunk at start > 0 needs reset_state"):
        indexer.forward_prefill(x, cos, sin, start=256)
    indexer.reset_state(1024)
    with expect_error(AssertionError, "chunk start 256 does not continue the sequence at 0"):
        indexer.forward_prefill(x, cos, sin, start=256)
    with expect_error(AssertionError, "chunk start 64 is not a multiple of 128"):
        indexer.forward_prefill(x, cos, sin, start=64)


def _assert_decode_step(row, t, reference, scores, cfg, what):
    """One decode step of one sequence. row: the device selection, bool over the cache positions (True = attended);
    reference: the HF bool mask [T, T]; scores: the fp32 HF block scores [T, T / ratio].
    Returns how many blocks differ from the HF selection (ties and near-ties only, or it fails)."""
    ratio = cfg.indexer_compress_ratio
    k = cfg.indexer_budget // ratio
    n, tail = divmod(t + 1, ratio)  # complete blocks and partial-tail tokens this query sees
    if n <= k:
        # At most k complete blocks (up to position k * ratio + ratio - 2, i.e. 2050 at the real budget): every
        # visible token is kept, as in HF.
        assert row[: t + 1].all() and not row[t + 1 :].any(), f"{what}: should keep exactly 0 .. {t} below the budget"
        assert reference[t, : t + 1].all(), f"{what}: HF should keep every visible token below the budget"
        return 0
    assert not row[t + 1 :].any(), f"{what}: a future or unused cache position is visible"
    kept = row[: t + 1]
    # Each complete block is kept or dropped whole; exactly k of them are kept, plus the whole partial tail.
    per_block = kept[: n * ratio].view(n, ratio)
    assert (per_block.all(-1) | ~per_block.any(-1)).all(), f"{what}: a complete block is only partly kept"
    assert int(per_block.all(-1).sum()) == k, f"{what}: keeps {int(per_block.all(-1).sum())} blocks, not {k}"
    assert kept[n * ratio :].all(), f"{what}: the partial tail block ({tail} tokens) is not kept"
    assert kept.sum() == k * ratio + tail == reference[t, : t + 1].sum(), f"{what}: keeps a wrong number of tokens"
    kept_blocks = torch.zeros(1, scores.shape[-1], dtype=torch.bool)
    kept_blocks[0, :n] = per_block[:, 0]
    errors, _ = _selection_errors(kept_blocks, scores[t : t + 1], k, SCORE_TOL)
    assert errors == 0, f"{what}: {errors} blocks kept/dropped against the HF scores beyond the bf16 tolerance"
    return int((kept_blocks[0, :n] != reference[t, : n * ratio].view(n, ratio)[:, 0]).sum())


def _assert_budget_boundary(row, t, reference, cfg, what):
    """2048 + 5 only: the QSA turn-on at the real budget, with the numbers spelled out. Positions 2048..2050 see 512
    complete blocks (dense causal attention); 2051 and 2052 see 513, of which exactly 512 are kept, plus the tail."""
    ratio = cfg.indexer_compress_ratio
    k = cfg.indexer_budget // ratio
    assert (cfg.indexer_budget, ratio, k) == (2048, 4, 512)
    complete_blocks, tail = divmod(t + 1, ratio)

    if t in (2048, 2049, 2050):
        assert complete_blocks == k
        assert row[: t + 1].all() and not row[t + 1 :].any(), f"{what}: expected every token 0 .. {t}"
        assert reference[t, : t + 1].all(), f"{what}: expected dense causal attention"
        assert not reference[t, t + 1 :].any(), f"{what}: future tokens visible in reference"
        return

    assert t in (2051, 2052)
    assert complete_blocks == 513
    assert tail == t - 2051
    kept = row[: t + 1]
    complete = kept[: complete_blocks * ratio].view(complete_blocks, ratio)
    assert int(complete.all(-1).sum()) == k, f"{what}: expected {k} selected complete blocks"
    assert (complete.all(-1) | ~complete.any(-1)).all(), f"{what}: partial selection of a complete block"
    assert kept[complete_blocks * ratio : t + 1].all(), f"{what}: partial tail is masked"
    assert not row[t + 1 :].any(), f"{what}: causal masking violation"
    assert int(kept.sum()) == k * ratio + tail, f"{what}: incorrect visible token count"


def _assert_block_cache(cached, expected, what):
    """The block cache itself, block by block: blocks pooled in prefill (including padding) and in decode must equal
    the HF pooled keys. This also catches a wrongly pooled block that happens not to change the selection, e.g. the
    prefill's partially padded last block, which decode pools again once it is complete. Returns the worst PCC."""
    worst = min((pcc(cached[b], expected[b]), b) for b in range(expected.shape[0]))
    assert worst[0] >= BLOCK_KEY_PCC, f"{what}: cached block {worst[1]} does not match HF: PCC {worst[0]:.6f}"
    return worst[0]


def _assert_selection_matches_hf(kept, reference, scores, cfg, what):
    """kept / reference: bool token masks [T, T] (device / HF); scores: fp32 HF block scores [T, T / ratio]."""
    T = kept.shape[-1]
    ratio = cfg.indexer_compress_ratio
    causal = torch.ones(T, T, dtype=torch.bool).tril()
    assert not (kept & ~causal).any(), f"{what}: a query sees a future token"
    assert torch.equal(kept.sum(-1), reference.sum(-1)), f"{what}: a query keeps a different number of tokens"

    # Block selection, judged against the fp32 HF scores (a selection is only defined up to ties).
    k = cfg.indexer_budget // ratio
    kept_blocks, ref_blocks = _blocks(kept, ratio), _blocks(reference, ratio)
    differ = int((kept_blocks != ref_blocks).sum())  # blocks kept by one side only (each swap counts twice)
    exact_errors, queries = _selection_errors(kept_blocks, scores, k)
    errors, _ = _selection_errors(kept_blocks, scores, k, SCORE_TOL)
    print(
        f"QSA indexer {what}, {queries} queries above the budget: {differ} blocks differ from HF, "
        f"{exact_errors} of them not exact ties, {errors} beyond {SCORE_TOL:.0%} of the top score"
    )
    assert errors == 0, f"{what}: {errors} blocks kept/dropped against the HF scores beyond the bf16 tolerance"


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("seq_len", [128, 2048, 2051])
def test_qsa_indexer_galaxy_keeps_every_token_below_budget(mesh_device, seq_len):
    args, _, _, indexer = _device_indexer(mesh_device, seq_len)
    x = torch.zeros(mesh_device.shape[0], 1, seq_len, args.dim)
    kept = _device_kept(mesh_device, indexer.forward_prefill(to_rows(mesh_device, x), None, None), seq_len, "prefill")
    assert (kept == torch.ones(seq_len, seq_len, dtype=torch.bool).tril()).all()


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.parametrize("seq_len", [2176, 2070, 4096])
def test_qsa_indexer_galaxy_prefill_matches_hf(mesh_device, seq_len):
    """(8, 4) mesh: replicated indexer, each mesh row prefills its own sequence; every chip's mask must match
    its row's HF selection. The indexer has no CCL, so the 4 chips of a row compute identical masks."""
    args, cfg, hf_indexer, indexer = _device_indexer(mesh_device, seq_len)
    rows = mesh_device.shape[0]

    g = torch.Generator().manual_seed(1)
    x = torch.randn(rows, seq_len, args.dim, generator=g).to(torch.bfloat16)
    cos, sin = args.rope_tables.prefill(mesh_device, seq_len)
    indices = indexer.forward_prefill(to_rows(mesh_device, x[:, None]), cos, sin)
    kept = _device_kept(mesh_device, indices, seq_len, f"T={seq_len}")  # [rows, cols, T, T]

    for r in range(rows):
        reference = ref.run_qsa_indexer(hf_indexer, cfg, x[r : r + 1])[0, 0]
        scores = ref.qsa_block_scores(hf_indexer, cfg, x[r : r + 1])[0]
        for c in range(mesh_device.shape[1]):
            _assert_selection_matches_hf(kept[r, c], reference, scores, cfg, f"T={seq_len} chip ({r}, {c})")


@torch.no_grad()
@parametrize_galaxy()
# The single-chip decode cases on every chip of the Galaxy, with a different sequence per mesh row; 4096 + 4: a long
# prompt where half of the blocks are dropped (position 4099 completes a block).
@pytest.mark.parametrize(
    "prefill_len, steps",
    [(128, 4), (2048, 5), (2176, 4), (2070, 4), (4096, 4)],
    ids=["128+4", "2048+5", "2176+4", "2070+4", "4096+4"],
)
def test_qsa_indexer_galaxy_decode_matches_hf(mesh_device, prefill_len, steps):
    """(8, 4) mesh: prefill, then decode one token at a time; every chip's mask row and block cache must match its
    row's HF reference, with the same checks as the single-chip decode test."""
    total = prefill_len + steps
    args, cfg, hf_indexer, indexer = _device_indexer(mesh_device, total)
    indexer.reset_state(total)
    rows, cols = mesh_device.shape

    g = torch.Generator().manual_seed(1)
    x = torch.randn(rows, total, args.dim, generator=g).to(torch.bfloat16)
    references = [ref.run_qsa_indexer(hf_indexer, cfg, x[r : r + 1])[0, 0] for r in range(rows)]
    scores = [ref.qsa_block_scores(hf_indexer, cfg, x[r : r + 1])[0] for r in range(rows)]

    cos, sin = args.rope_tables.prefill(mesh_device, prefill_len)
    indexer.forward_prefill(to_rows(mesh_device, x[:, None, :prefill_len]), cos, sin)
    for t in range(prefill_len, total):
        indices = indexer.forward_decode(to_rows(mesh_device, x[:, None, t : t + 1]), pos=t)
        masks = _device_kept(mesh_device, indices, total, f"position {t}")  # [rows, cols, 1, total]
        if (prefill_len, steps) == (2048, 5):
            for r in range(rows):
                for c in range(cols):
                    _assert_budget_boundary(masks[r, c, 0], t, references[r], cfg, f"position {t} chip ({r}, {c})")
        differ = max(
            _assert_decode_step(
                masks[r, c, 0],
                t,
                references[r],
                scores[r],
                cfg,
                f"position {t} chip ({r}, {c})",
            )
            for r in range(rows)
            for c in range(cols)
        )
        if (t + 1) // cfg.indexer_compress_ratio > cfg.indexer_budget // cfg.indexer_compress_ratio:
            print(
                f"QSA indexer decode position {t}, all 32 chips: at most {differ} blocks differ from HF, none beyond the tolerance"
            )

    cached = per_device(mesh_device, indexer._block_cache)  # [rows, cols, S / ratio, head_dim]
    worst = min(
        _assert_block_cache(cached[r, c], ref.qsa_block_keys(hf_indexer, cfg, x[r : r + 1])[0], f"chip ({r}, {c})")
        for r in range(rows)
        for c in range(cols)
    )
    print(
        f"QSA indexer {prefill_len}+{steps}, all 32 chips: block cache vs HF pooled keys, worst block PCC {worst:.6f}"
    )


# ------------------------------------------------------------------------------------------- one user per chip
def _chip_tokens(mesh_device, values):
    """values [rows, cols, n, H] -> chip (r, c) holds its user's tokens as [1, 1, n, H] TILE."""
    return per_chip(mesh_device, values.to(torch.bfloat16), ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)


def _slot_lengths(mesh_device, budget, low, high, users):
    """A prompt length per chip in [low, high) on `users` chips (spread over rows and columns, 0 elsewhere); the first
    chips sit at the budget's edges: the last dense query (budget + ratio - 2), the first sparse one, and one that
    turns sparse during decode."""
    rows, cols = mesh_device.shape
    g = torch.Generator().manual_seed(budget)
    lengths = torch.randint(low, high, (rows, cols), generator=g)
    keep = torch.zeros(rows, cols, dtype=torch.bool)
    for i in range(users):
        keep[i % rows, (i + i // rows) % cols] = True
    lengths = torch.where(keep, lengths, torch.zeros_like(lengths))
    for (r, c), n in zip(keep.nonzero().tolist(), (budget + 2, budget + 4, budget - 1)):
        lengths[r, c] = n
    return lengths


@torch.no_grad()
@parametrize_galaxy()
@pytest.mark.skipif(ON_SIMULATOR, reason="hours on the 32-chip simulator")
# budget 256: 32 users of 130..399 tokens, chunks of 128; the real budget: 8 users of 2040..2599, chunks of 1024.
@pytest.mark.parametrize(
    "budget, low, high, chunk, users",
    [(256, 130, 400, 128, 32), (2048, 2040, 2600, 1024, 8)],
    ids=["budget256-32users", "budget2048-8users"],
)
def test_slot_indexer_matches_hf_per_user(mesh_device, budget, low, high, chunk, users):
    """SlotQSAIndexer, one user per chip: the users prefill in two waves (the even columns, then the odd ones while the
    even ones wait), then all decode at their own positions. Every user's prefill rows and decode rows must make its
    own HF selection (up to ties), and its block cache must hold its HF pooled keys."""
    rows, cols = mesh_device.shape
    steps = 5
    lengths = _slot_lengths(mesh_device, budget, low, high, users)
    total = int(lengths.max()) + steps
    os.environ.setdefault("HF_MODEL", "Qwen/Qwen3.8-Flash-Next")
    args = Qwen38FlashNextModelArgs(mesh_device, max_batch_size=1, max_seq_len=-(-total // 128) * 128)
    cfg = ref.text_config(indexer_budget=budget)
    hf_indexer = ref.qsa_indexer(cfg)
    icfg = replace(IndexerConfig.from_args(args), budget=budget)
    indexer = SlotQSAIndexer(mesh_device, icfg, ref.state_dict(hf_indexer))
    indexer.reset_state(args.max_seq_len)
    ratio = icfg.compress_ratio

    g = torch.Generator().manual_seed(7)
    x = torch.randn(rows, cols, total, args.dim, generator=g).to(torch.bfloat16)
    chips = (lengths > 0).nonzero().tolist()
    seqs = {(r, c): x[r, c][None] for r, c in chips}
    reference = {u: ref.run_qsa_indexer(hf_indexer, cfg, s)[0, 0] for u, s in seqs.items()}  # [total, total]
    scores = {u: ref.qsa_block_scores(hf_indexer, cfg, s)[0] for u, s in seqs.items()}

    kept = {tuple(u): [] for u in chips}
    for parity in (0, 1):
        wave = torch.where((torch.arange(cols) % 2 == parity)[None], lengths, torch.zeros_like(lengths))
        longest = int(wave.max())
        for start in range(0, longest, chunk):
            n = min(chunk, -(-(longest - start) // 128) * 128)
            valid = (wave - start).clamp(0, n)
            ends = (wave > start) & (wave <= start + n)
            xs = torch.zeros(rows, cols, n, args.dim)
            for r, c in chips:
                v = int(valid[r, c])
                xs[r, c, :v] = x[r, c, start : start + v]
            piece = PrefillChunk.build(mesh_device, start, n, valid, ends, ratio)
            cos, sin = args.rope_tables.prefill(mesh_device, n, start=start)
            indices = indexer.prefill(_chip_tokens(mesh_device, xs), cos, sin, piece)
            piece.free()
            # Rows past a chip's prompt are unused but may name any position of the chunk.
            keys = max(total, start + n)
            got = _device_kept(mesh_device, indices, keys, f"wave {parity} chunk {start}")  # [rows, cols, n, keys]
            for r, c in chips:
                kept[(r, c)].append(got[r, c, : int(valid[r, c]), :total])
    for (r, c), parts in kept.items():
        L = int(lengths[r, c])
        what = f"user ({r}, {c}) prefill {L}"
        mine = torch.cat(parts)[:, :L]
        if L // ratio <= icfg.block_topk:  # no query drops a block: every one keeps every token, as in HF
            assert torch.equal(mine, torch.ones(L, L, dtype=torch.bool).tril()), f"{what}: not causal below the budget"
            continue
        _assert_selection_matches_hf(mine, reference[(r, c)][:L, :L], scores[(r, c)][:L, : L // ratio], cfg, what)

    active = lengths > 0
    for step in range(steps):
        positions = lengths + step
        xs = torch.zeros(rows, cols, 1, args.dim)
        for r, c in chips:
            xs[r, c, 0] = x[r, c, int(positions[r, c])]
        indices = indexer.decode(_chip_tokens(mesh_device, xs), positions, active)
        got = _device_kept(mesh_device, indices, total, f"decode step {step}")  # [rows, cols, 1, total]
        for r, c in chips:
            t = int(positions[r, c])
            _assert_decode_step(got[r, c, 0], t, reference[(r, c)], scores[(r, c)], cfg, f"user ({r}, {c}) at {t}")

    cached = per_device(mesh_device, indexer._block_cache)  # [rows, cols, S / ratio, head_dim]
    for r, c in chips:
        nb = (int(lengths[r, c]) + steps) // ratio
        expected = ref.qsa_block_keys(hf_indexer, cfg, seqs[(r, c)])[0]
        worst = _assert_block_cache(cached[r, c, :nb], expected[:nb], f"user ({r}, {c}) block cache")
        print(f"user ({r}, {c}): {nb} cached blocks, worst PCC {worst:.6f}")
