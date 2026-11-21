"""Sparse MoE: Sparse MoE token-padding tests."""

import pytest

from models.demos.qwen38_flash_next.tt.sparse_moe import SPARSE_TOKEN_MULTIPLE, padded_sparse_tokens, takes_sparse_path


@pytest.mark.parametrize(
    "n,expected",
    [
        (0, 0),
        (1, 64),
        (63, 64),
        (64, 64),
        (65, 128),
        (1000, 1024),
        (1024, 1024),
        (1025, 1088),
        (1920, 1920),
    ],
)
def test_sparse_moe_padding_alignment(n, expected, expect_error):
    assert padded_sparse_tokens(n) == expected
    assert padded_sparse_tokens(n) % SPARSE_TOKEN_MULTIPLE == 0


@pytest.mark.parametrize("n", [-1, -64, -1025])
def test_sparse_moe_negative_token_count(n, expect_error):
    with expect_error(ValueError, "Token count must be non-negative"):
        padded_sparse_tokens(n)


@pytest.mark.parametrize("n", [1000, 1024, 1025, 1087, 1920])
def test_sparse_moe_padding_sentinel_contract(n, expect_error):
    import torch

    from models.demos.qwen38_flash_next.tt.sparse_moe import deepseek_expert_ids, sparse_padding_plan

    rows, cols, epd, top_k = 8, 4, 16, 10
    n_experts = rows * cols * epd

    valid, padded, padding = sparse_padding_plan(n)

    original = torch.arange(valid * top_k, dtype=torch.int64).reshape(valid, top_k) % n_experts

    padded_indices = torch.full(
        (padded, top_k),
        n_experts,
        dtype=torch.int64,
    )
    padded_indices[:valid] = original

    mapping = deepseek_expert_ids(rows, cols, epd)
    converted = torch.full_like(padded_indices, n_experts)
    converted[:valid] = mapping[original]

    assert padded - valid == padding
    assert torch.equal(converted[:valid], mapping[original])
    assert torch.all(converted[valid:] == n_experts)

    # Sentinel assignments must not contribute to expert histograms.
    valid_histogram = torch.bincount(converted[:valid].flatten(), minlength=n_experts)
    padded_histogram = torch.bincount(converted.flatten(), minlength=n_experts + 1)[:n_experts]

    assert torch.equal(valid_histogram, padded_histogram)
    assert int(padded_histogram.sum()) == valid * top_k


@pytest.mark.parametrize(
    "tokens,expected",
    [
        (1000, False),
        (1023, False),
        (1024, True),
        (1025, True),
        (1056, True),
        (1087, True),
        (1088, True),
        (1920, True),
        (2049, True),
    ],
)
def test_sparse_moe_sparse_eligibility_with_padding(tokens, expected):
    assert takes_sparse_path(tokens) is expected
