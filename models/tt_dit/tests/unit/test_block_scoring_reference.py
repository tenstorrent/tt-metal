# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""CPU-only checks of the block scoring reference against the paper's definitions and hand-made cases."""

import math

import pytest
import torch

from models.tt_dit.layers import block_scoring_reference as ref

PATCH_SIZES = (8, 16, 32)
HEADS, LENGTH, DIM = 2, 512, 16


def _qkv(seed: int = 0, length: int = LENGTH) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(HEADS, length, DIM, generator=gen, dtype=torch.float64) for _ in range(3))
    return q, k, v


def _integer_qk() -> tuple[torch.Tensor, torch.Tensor]:
    index = torch.arange(HEADS * LENGTH * DIM, dtype=torch.float64).reshape(HEADS, LENGTH, DIM)
    return (index * 7) % 11 - 5, (index * 5) % 13 - 6


def _planted_qk(block_size: int, shift: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Query block ``u`` points at key block ``(u + shift) % blocks`` and at no other."""
    gen = torch.Generator().manual_seed(7)
    blocks = LENGTH // block_size
    basis = torch.linalg.qr(torch.randn(DIM, DIM, generator=gen, dtype=torch.float64)).Q
    centers = 8.0 * basis[:blocks]
    block = torch.arange(LENGTH) // block_size
    noise = 0.1 * torch.randn(2, HEADS, LENGTH, DIM, generator=gen, dtype=torch.float64)
    return centers[(block + shift) % blocks] + noise[0], centers[block] + noise[1]


def _paper_sampling_matrix(patch_size: int) -> torch.Tensor:
    sampling = torch.zeros(patch_size, patch_size, dtype=torch.float64)
    for row in range(patch_size):
        first = patch_size - 2 - 2 * (row % (patch_size // 2))
        sampling[row, first] = sampling[row, first + 1] = 1.0
    return sampling


def _diagonals(layout: torch.Tensor) -> int:
    rows = torch.arange(layout.shape[0])[:, None]
    return torch.unique(rows - layout).numel()


def _relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return float((actual - expected).abs().max() / expected.abs().max())


def _token_mask_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask: torch.Tensor, block_size: int
) -> torch.Tensor:
    rows = torch.arange(q.shape[1]) // block_size
    cols = torch.arange(k.shape[1]) // block_size
    m_s = torch.where(block_mask[:, rows][:, :, cols], 0.0, -math.inf)
    return torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1]) + m_s, dim=-1) @ v


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_layout_samples_two_adjacent_columns_per_row_and_every_column_twice(patch_size):
    layout = ref.dual_band_layout(patch_size)
    assert layout.shape == (patch_size, 2)
    assert torch.equal(layout[:, 1], layout[:, 0] + 1)
    assert layout.min() >= 0 and layout.max() <= patch_size - 1
    assert torch.equal(torch.bincount(layout.flatten(), minlength=patch_size), torch.full((patch_size,), 2))
    assert torch.equal(layout[: patch_size // 2], layout[patch_size // 2 :])
    assert torch.equal(_paper_sampling_matrix(patch_size).nonzero()[:, 1].reshape(patch_size, 2), layout)


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_layout_closed_form_equals_algorithm_1_search(patch_size):
    searched = ref.search_dual_band_layout(patch_size)
    assert torch.equal(searched, ref.dual_band_layout(patch_size))
    first_start = int(searched[0, 0])
    row_shift = int(searched[1, 0] - searched[0, 0]) % patch_size
    assert first_start == row_shift == patch_size - 2


def test_layout_hits_13_of_15_diagonals_for_patch_size_8():
    assert _diagonals(ref.dual_band_layout(8)) == 13
    anti_diagonal = (7 - torch.arange(8))[:, None]
    assert _diagonals(anti_diagonal) == 8


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_patch_score_of_one_hot_rows_is_the_sampling_matrix(patch_size):
    eye = torch.eye(patch_size, dtype=torch.float64)
    q = eye.repeat_interleave(patch_size, dim=0)[:, :, None]
    k = eye.repeat(patch_size, 1)[:, :, None]
    expected = _paper_sampling_matrix(patch_size)
    for scores in (ref.dba_patch_scores_direct(q, k, patch_size), ref.dba_patch_scores_folded(q, k, patch_size)):
        assert torch.equal(scores.reshape(patch_size, patch_size), expected)


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_direct_scores_are_the_sampled_sum_of_the_full_product(patch_size):
    q, k, _ = _qkv()
    patches = LENGTH // patch_size
    full = (q @ k.transpose(-1, -2)).reshape(HEADS, patches, patch_size, patches, patch_size)
    expected = torch.einsum("hminj,ij->hmn", full, _paper_sampling_matrix(patch_size))
    assert _relative_error(ref.dba_patch_scores_direct(q, k, patch_size), expected) <= 1e-10


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_folded_scores_equal_direct_scores_on_random_inputs(patch_size):
    q, k, _ = _qkv()
    direct = ref.dba_patch_scores_direct(q, k, patch_size)
    folded = ref.dba_patch_scores_folded(q, k, patch_size)
    assert folded.shape == (HEADS, LENGTH // patch_size, LENGTH // patch_size)
    assert _relative_error(folded, direct) <= 1e-10


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_folded_scores_equal_direct_scores_exactly_on_integer_inputs(patch_size):
    q, k = _integer_qk()
    direct = ref.dba_patch_scores_direct(q, k, patch_size)
    assert direct.abs().max() > 0
    assert torch.equal(ref.dba_patch_scores_folded(q, k, patch_size), direct)


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_folded_tensors_have_the_algorithm_2_shape(patch_size):
    q, k, _ = _qkv()
    q_folded, k_folded = ref.dba_fold(q, k, patch_size)
    assert q_folded.shape == k_folded.shape == (HEADS, LENGTH // patch_size, patch_size // 2 * DIM)
    assert torch.equal(q_folded[0, 3, :DIM], q[0, 3 * patch_size] + q[0, 3 * patch_size + patch_size // 2])
    assert torch.equal(k_folded[0, 3, :DIM], k[0, 4 * patch_size - 2] + k[0, 4 * patch_size - 1])


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_softmax_rows_sum_to_one_and_block_weight_rows_to_block_over_patch(patch_size):
    q, k, _ = _qkv()
    probs = ref.dba_block_weights(q, k, patch_size, block_size=patch_size)
    assert probs.shape == (HEADS, LENGTH // patch_size, LENGTH // patch_size)
    assert (probs.sum(-1) - 1.0).abs().max() <= 1e-12
    weights = ref.dba_block_weights(q, k, patch_size, block_size=128)
    assert weights.shape == (HEADS, LENGTH // 128, LENGTH // 128)
    assert (weights.sum(-1) / (128 / patch_size) - 1.0).abs().max() <= 1e-12


@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_block_weights_match_the_definition(patch_size):
    q, k = _planted_qk(block_size=128, shift=1)
    scaled = ref.dba_patch_scores_direct(q, k, patch_size) / (2 * patch_size * math.sqrt(DIM))
    probs = torch.softmax(scaled, dim=-1)
    per_block = 128 // patch_size
    expected = torch.zeros(HEADS, LENGTH // 128, LENGTH // 128, dtype=torch.float64)
    for u in range(LENGTH // 128):
        for v in range(LENGTH // 128):
            rows = slice(u * per_block, (u + 1) * per_block)
            cols = slice(v * per_block, (v + 1) * per_block)
            expected[:, u, v] = probs[:, rows, cols].sum(dim=(1, 2))
    assert _relative_error(ref.dba_block_weights(q, k, patch_size, 128), expected) <= 1e-12


@pytest.mark.parametrize("tau", [0.3, 0.9, 0.99, 1.0])
def test_top_p_keeps_the_shortest_prefix_that_reaches_tau(tau):
    gen = torch.Generator().manual_seed(1)
    weights = torch.rand(3, 12, 20, generator=gen, dtype=torch.float64) ** 2
    mask, counts = ref.select_top_p(weights, tau)
    assert mask.dtype == torch.bool and mask.shape == weights.shape
    assert torch.equal(counts, mask.sum(-1))
    assert counts.min() >= 1
    total = weights.sum(-1)
    kept = (weights * mask).sum(-1)
    smallest_kept = weights.masked_fill(~mask, math.inf).amin(-1)
    largest_dropped = weights.masked_fill(mask, -math.inf).amax(-1)
    assert (kept >= tau * total - 1e-12).all()
    assert (kept - smallest_kept < tau * total).all()
    assert (largest_dropped <= smallest_kept).all()
    assert bool(mask.all()) == (tau == 1.0)


def test_top_p_hand_made_four_block_example():
    row = [0.5, 0.125, 0.25, 0.125]
    weights = torch.tensor([[row, [8 * w for w in row]]], dtype=torch.float64)
    expected = {
        0.5: [True, False, False, False],
        0.75: [True, False, True, False],
        0.8: [True, True, True, False],
        0.9: [True, True, True, True],
        1.0: [True, True, True, True],
    }
    for tau, kept in expected.items():
        mask, counts = ref.select_top_p(weights, tau)
        assert mask.tolist() == [[kept, kept]], tau
        assert counts.tolist() == [[sum(kept), sum(kept)]], tau


def test_top_p_ties_take_the_lower_key_block_first():
    flat = torch.full((1, 1, 4), 0.25, dtype=torch.float64)
    assert ref.select_top_p(flat, 0.5)[0].tolist() == [[[True, True, False, False]]]
    pairs = torch.tensor([[[0.125, 0.375, 0.375, 0.125]]], dtype=torch.float64)
    assert ref.select_top_p(pairs, 0.375)[0].tolist() == [[[False, True, False, False]]]
    assert ref.select_top_p(pairs, 0.875)[0].tolist() == [[[True, True, True, False]]]


def test_top_p_with_tau_one_keeps_every_block_with_non_zero_weight():
    rows = [[0.5, 0.0, 0.25, 0.0, 0.25], [0.0, 0.0, 3.0, 0.0, 0.0], [1.0, 2.0, 3.0, 4.0, 5.0]]
    weights = torch.tensor([rows], dtype=torch.float64)
    mask, counts = ref.select_top_p(weights, 1.0)
    assert torch.equal(mask, weights > 0)
    assert counts.tolist() == [[3, 1, 5]]
    q, k, _ = _qkv()
    dba_weights = ref.dba_block_weights(q, k, 16, 64)
    assert dba_weights.min() > 0
    assert ref.select_top_p(dba_weights, 1.0)[0].all()


def test_top_p_always_keeps_at_least_one_block():
    gen = torch.Generator().manual_seed(2)
    weights = torch.rand(2, 6, 9, generator=gen, dtype=torch.float64)
    weights[0, 0] = 0.0
    mask, counts = ref.select_top_p(weights, 1e-9)
    assert (counts == 1).all()
    assert mask[0, 0].tolist() == [True] + [False] * 8
    assert mask.gather(-1, weights.argmax(-1, keepdim=True)).all()


def test_top_p_rejects_bad_arguments():
    weights = torch.ones(1, 2, 2, dtype=torch.float64)
    for tau in (0.0, 1.5):
        with pytest.raises(ValueError):
            ref.select_top_p(weights, tau)
    with pytest.raises(ValueError):
        ref.select_top_p(-weights, 0.9)


def test_top_k_keeps_ties_at_the_kth_value():
    scores = torch.tensor([[[3.0, 1.0, 2.0, 2.0, 0.0], [5.0, 4.0, 3.0, 2.0, 1.0]]], dtype=torch.float64)
    mask, counts = ref.select_top_k(scores, 2)
    assert mask.tolist() == [[[True, False, True, True, False], [True, True, False, False, False]]]
    assert counts.tolist() == [[3, 2]]


def test_dba_top_p_finds_the_planted_blocks():
    q, k = _planted_qk(block_size=128, shift=1)
    mask, counts = ref.select_top_p(ref.dba_block_weights(q, k, 16, 128), 0.9)
    blocks = LENGTH // 128
    planted = torch.eye(blocks, dtype=torch.bool).roll(1, dims=1).expand(HEADS, blocks, blocks)
    assert torch.equal(mask, planted)
    assert (counts == 1).all()


def test_expand_block_mask_turns_every_bit_into_a_square():
    mask = torch.tensor([[[True, False], [False, True]]])
    expected = [[True, True, False, False]] * 2 + [[False, False, True, True]] * 2
    assert ref.expand_block_mask(mask, 2).tolist() == [expected]


def test_sparse_attention_is_the_same_with_the_expanded_64_token_mask():
    q, k, v = _qkv()
    gen = torch.Generator().manual_seed(3)
    blocks = LENGTH // 128
    random_mask = (torch.rand(HEADS, blocks, blocks, generator=gen) < 0.5) | torch.eye(blocks, dtype=torch.bool)
    dba_mask, _ = ref.select_top_p(ref.dba_block_weights(q, k, 16, 128), 0.6)
    for mask in (random_mask, dba_mask):
        assert 0.0 < mask.float().mean() < 1.0
        coarse = ref.block_sparse_attention(q, k, v, mask, 128)
        fine = ref.block_sparse_attention(q, k, v, ref.expand_block_mask(mask, 2), 64)
        assert coarse.shape == fine.shape == (HEADS, LENGTH, DIM)
        assert (fine - coarse).abs().max() <= 1e-12


def test_sparse_attention_with_an_all_ones_mask_equals_dense_attention():
    q, k, v = _qkv()
    dense = ref.dense_attention(q, k, v)
    for block_size in (64, 128):
        ones = torch.ones(HEADS, LENGTH // block_size, LENGTH // block_size, dtype=torch.bool)
        assert (ref.block_sparse_attention(q, k, v, ones, block_size) - dense).abs().max() <= 1e-12
    builtin = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    assert (dense - builtin).abs().max() <= 1e-12


def test_sparse_attention_matches_the_token_mask_definition():
    q, k, v = _qkv()
    gen = torch.Generator().manual_seed(4)
    blocks = LENGTH // 64
    mask = (torch.rand(HEADS, blocks, blocks, generator=gen) < 0.3) | torch.eye(blocks, dtype=torch.bool)
    expected = _token_mask_attention(q, k, v, mask, 64)
    assert (ref.block_sparse_attention(q, k, v, mask, 64) - expected).abs().max() <= 1e-12


def test_sparse_attention_rejects_a_query_block_that_keeps_nothing():
    q, k, v = _qkv()
    mask = torch.ones(HEADS, LENGTH // 128, LENGTH // 128, dtype=torch.bool)
    mask[1, 2] = False
    with pytest.raises(ValueError):
        ref.block_sparse_attention(q, k, v, mask, 128)


def test_subblock_scores_hand_made_example():
    q_means = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    k_means = torch.tensor([math.log(2), 0.0, 0.0, 0.0, math.log(3), math.log(3), 0.0, 0.0], dtype=torch.float64)
    even = (torch.arange(128) % 2 == 0).to(torch.float64)
    q = torch.zeros(1, 128, 4, dtype=torch.float64)
    k = torch.zeros(1, 128, 4, dtype=torch.float64)
    q[0, :, 0] = 4.0 * q_means.repeat_interleave(16) * (1.0 - even)
    k[0, :, 0] = 2.0 * k_means.repeat_interleave(16) * even
    scores = ref.subblock_block_scores(q, k, sub_size=16, block_size=64)
    expected = torch.tensor([[[17.0, 20.0], [16.0, 16.0]]], dtype=torch.float64).log()
    assert scores.shape == (1, 2, 2)
    assert (scores - expected).abs().max() <= 1e-12


def test_subblock_scores_match_the_definition():
    q, k, _ = _qkv()
    scores = ref.subblock_block_scores(q, k, sub_size=16, block_size=64)
    blocks = LENGTH // 64
    assert scores.shape == (HEADS, blocks, blocks)
    for head in range(HEADS):
        for u in (0, blocks - 1):
            for v in (0, 3):
                q_bar = q[head, u * 64 : (u + 1) * 64].reshape(4, 16, DIM).mean(1)
                k_bar = k[head, v * 64 : (v + 1) * 64].reshape(4, 16, DIM).mean(1)
                pairs = torch.stack([q_bar[a] @ k_bar[b] / math.sqrt(DIM) for a in range(4) for b in range(4)])
                assert abs(float(scores[head, u, v] - pairs.exp().sum().log())) <= 1e-12


def test_subblock_top_k_keeps_k_blocks_per_row():
    q, k = _planted_qk(block_size=64, shift=3)
    scores = ref.subblock_block_scores(q, k)
    blocks = LENGTH // 64
    for top_k in (1, 3):
        mask, counts = ref.select_top_k(scores, top_k)
        assert (counts == top_k).all()
        assert torch.equal(mask.sum(-1), counts)
        assert mask.gather(-1, scores.argmax(-1, keepdim=True)).all()
    planted = torch.eye(blocks, dtype=torch.bool).roll(3, dims=1).expand(HEADS, blocks, blocks)
    assert torch.equal(ref.select_top_k(scores, 1)[0], planted)


def test_both_modes_run_through_one_pre_pass_with_the_same_shapes():
    q, k, _ = _qkv()
    for mode in (ref.DBA, ref.SUBBLOCK):
        assert ref.scaled_cell_scores(q, k, mode).shape == (HEADS, LENGTH // 16, LENGTH // 16)
        assert ref.block_scores(q, k, mode, block_size=64).shape == (HEADS, LENGTH // 64, LENGTH // 64)
    dba_mask, dba_counts = ref.block_mask_prepass(q, k, ref.DBA, block_size=64, tau=0.9)
    sub_mask, sub_counts = ref.block_mask_prepass(q, k, ref.SUBBLOCK, block_size=64, top_k=3)
    assert dba_mask.shape == sub_mask.shape == (HEADS, LENGTH // 64, LENGTH // 64)
    assert torch.equal(dba_mask, ref.select_top_p(ref.dba_block_weights(q, k, 16, 64), 0.9)[0])
    assert torch.equal(sub_mask, ref.select_top_k(ref.subblock_block_scores(q, k), 3)[0])
    assert torch.equal(dba_counts, dba_mask.sum(-1)) and torch.equal(sub_counts, sub_mask.sum(-1))
    with pytest.raises(ValueError):
        ref.block_mask_prepass(q, k, ref.DBA, block_size=64)
    with pytest.raises(ValueError):
        ref.block_scores(q, k, "mean", block_size=64)


def test_dtype_is_selectable_and_float64_by_default():
    q, k, v = (x.float() for x in _qkv())
    assert ref.dba_block_weights(q, k).dtype == torch.float64
    assert ref.dense_attention(q, k, v).dtype == torch.float64
    single = ref.dba_block_weights(q, k, dtype=torch.float32)
    assert single.dtype == torch.float32
    assert _relative_error(single.double(), ref.dba_block_weights(q, k)) <= 1e-4
    assert ref.subblock_block_scores(q, k, dtype=torch.float32).dtype == torch.float32
    ones = torch.ones(HEADS, LENGTH // 64, LENGTH // 64, dtype=torch.bool)
    assert ref.block_sparse_attention(q, k, v, ones, 64, dtype=torch.float32).dtype == torch.float32


def test_lengths_must_divide_into_patches_and_blocks():
    q, k, _ = _qkv(length=LENGTH + 8)
    with pytest.raises(ValueError):
        ref.dba_patch_scores_folded(q, k, 16)
    with pytest.raises(ValueError):
        ref.dba_block_weights(q, k, 8, 128)
    with pytest.raises(ValueError):
        ref.dba_block_weights(*_qkv()[:2], patch_size=32, block_size=48)
    with pytest.raises(ValueError):
        ref.dual_band_layout(7)
