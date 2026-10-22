# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""QSA indexer with Flash-Next dims (random weights) against the official HF Qwen4ExpTextQSAIndexer.

Host tests pin down what the device indexer must reproduce: the dense causal mask while a query sees at most
indexer_budget // indexer_compress_ratio complete blocks, and above that the top blocks plus the partial tail.
Device tests (single chip, then the 8x4 Galaxy) compare tt/qsa_indexer.py against that reference mask.
"""
import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen36.tt.attention.rope_tp import rot_mats_prefill
from models.demos.qwen38_flash_next.tests import hf_reference as ref
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc, per_device, to_rows
from models.demos.qwen38_flash_next.tt.model_config import Qwen38FlashNextModelArgs
from models.demos.qwen38_flash_next.tt.qsa_indexer import IndexerConfig, Qwen38QSAIndexer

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
def test_qsa_indexer_is_off_below_budget(mesh_device, seq_len):
    args, _, _, indexer = _device_indexer(mesh_device, seq_len)
    x = ttnn.from_torch(
        torch.zeros(1, 1, seq_len, args.dim), device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT
    )
    assert indexer.forward_prefill(x, None, None) is None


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

    cos, sin = rot_mats_prefill(mesh_device, args.rope_head_dim, seq_len, args.rope_theta)
    x_tt = ttnn.from_torch(x[None], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)
    mask = indexer.forward_prefill(x_tt, cos, sin)
    kept = ttnn.to_torch(mask, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0] == 0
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
    ratio = cfg.indexer_compress_ratio
    k = cfg.indexer_budget // ratio

    torch.manual_seed(1)
    x = torch.randn(1, total, args.dim).to(torch.bfloat16)
    reference = ref.run_qsa_indexer(hf_indexer, cfg, x)[0, 0]  # bool [total, total]
    scores = ref.qsa_block_scores(hf_indexer, cfg, x)[0]  # [total, total / ratio]

    def upload(t):
        return ttnn.from_torch(t[None], device=mesh_device, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT)

    cos, sin = rot_mats_prefill(mesh_device, args.rope_head_dim, prefill_len, args.rope_theta)
    if prefill_len > limit:
        with expect_error(AssertionError, f"prefill of {prefill_len} tokens exceeds max_seq_len {limit}"):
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
        mask = indexer.forward_decode(upload(x[:, t : t + 1]), pos=t)
        what = f"decode position {t}"
        if (t + 1) // ratio <= k:
            assert mask is None, f"{what}: the indexer should be off below the budget"
            continue
        assert mask is not None, f"{what}: the indexer should be on above the budget"
        row = ttnn.to_torch(mask, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0, 0]
        assert (row[t + 1 :] != 0).all(), f"{what}: a future or unused cache position is visible"
        kept = row[: t + 1] == 0
        assert kept.sum() == reference[t, : t + 1].sum(), f"{what}: keeps a different number of tokens than HF"
        n = (t + 1) // ratio
        assert kept[n * ratio :].all(), f"{what}: the partial tail block is not kept"
        kept_blocks = torch.zeros(1, scores.shape[-1], dtype=torch.bool)
        kept_blocks[0, :n] = kept[: n * ratio].view(n, ratio)[:, 0]
        errors, _ = _selection_errors(kept_blocks, scores[t : t + 1], k, SCORE_TOL)
        differ = int((kept_blocks[0, :n] != reference[t, : n * ratio].view(n, ratio)[:, 0]).sum())
        print(f"QSA indexer {what}: {differ} blocks differ from HF, {errors} beyond {SCORE_TOL:.0%} of the top score")
        assert errors == 0, f"{what}: {errors} blocks kept/dropped against the HF scores beyond the bf16 tolerance"

    # The block cache itself, block by block: blocks pooled in prefill (including padding) and in decode must equal
    # the HF pooled keys. This also catches a wrongly pooled block that happens not to change the selection, e.g.
    # the prefill's partially padded last block, which decode pools again once it is complete.
    n = total // ratio
    cached = ttnn.to_torch(indexer._block_cache, mesh_composer=ttnn.ConcatMeshToTensor(mesh_device, dim=0))[0, 0, :n]
    expected = ref.qsa_block_keys(hf_indexer, cfg, x)[0, :n]
    worst = min((pcc(cached[b], expected[b]), b) for b in range(n))
    print(f"QSA indexer {prefill_len}+{steps}: block cache vs HF pooled keys, worst block PCC {worst[0]:.6f}")
    assert worst[0] >= BLOCK_KEY_PCC, f"cached block {worst[1]} does not match HF: PCC {worst[0]:.6f}"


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
def test_qsa_indexer_galaxy_is_off_below_budget(mesh_device, seq_len):
    args, _, _, indexer = _device_indexer(mesh_device, seq_len)
    x = torch.zeros(mesh_device.shape[0], 1, seq_len, args.dim)
    assert indexer.forward_prefill(to_rows(mesh_device, x), None, None) is None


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
    cos, sin = rot_mats_prefill(mesh_device, args.rope_head_dim, seq_len, args.rope_theta)
    mask = indexer.forward_prefill(to_rows(mesh_device, x[:, None]), cos, sin)
    kept = per_device(mesh_device, mask) == 0  # [rows, cols, T, T]

    for r in range(rows):
        reference = ref.run_qsa_indexer(hf_indexer, cfg, x[r : r + 1])[0, 0]
        scores = ref.qsa_block_scores(hf_indexer, cfg, x[r : r + 1])[0]
        for c in range(mesh_device.shape[1]):
            _assert_selection_matches_hf(kept[r, c], reference, scores, cfg, f"T={seq_len} chip ({r}, {c})")
