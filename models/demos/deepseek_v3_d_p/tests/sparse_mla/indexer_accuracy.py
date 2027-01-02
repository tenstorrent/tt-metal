# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""GLM indexer observations in token order, independent of CPU or trace provenance."""

import torch
from loguru import logger

from models.demos.common.prefill.long_context_accuracy.topk_selection import topk_hits, topk_recall
from tt_py_test_utils_common.measure.accuracy import measure_accuracy


def measure_index_keys(expected, actual, *, name, pcc_threshold, nrmse_threshold):
    """Check one natural-basis [tokens, head_dim] region, preserving both GLM key components."""
    assert expected.shape == actual.shape and expected.ndim == 2
    return measure_accuracy(
        expected.float().unflatten(-1, (2, -1)),
        actual.float().unflatten(-1, (2, -1)),
        slice_dim=1,
        name=name,
        pcc_threshold=pcc_threshold,
        nrmse_threshold=nrmse_threshold,
    )


def assert_index_selection(expected, actual, *, recall_threshold, start_pos=0):
    """Require exact coverage of short prefixes. Only rows with actual pruning contribute to recall."""
    assert actual.shape == expected.shape
    rows, k = actual.shape
    visible = torch.arange(start_pos + 1, start_pos + rows + 1)
    assert start_pos + rows > k, "Top-K accuracy needs queries with more than K candidates"
    assert torch.equal((actual >= 0).sum(1), visible.clamp_max(k))
    assert (actual < visible[:, None]).all(), "Future index selected"
    ordered = actual.sort(dim=1).values
    assert ((ordered[:, 1:] != ordered[:, :-1]) | (ordered[:, 1:] < 0)).all(), "Duplicate index selected"
    expected = expected.long()
    recall = topk_recall(topk_hits(actual, expected), expected)
    short = max(k - start_pos, 0)
    assert (recall[:short] == 1).all(), "Missing key in a short prefix"
    pruned = recall[short:]
    logger.info(
        f"Top-K recall on {len(pruned)} competitive rows: mean={pruned.mean():.6f}, p01={pruned.quantile(.01):.6f}"
    )
    assert pruned.mean() >= recall_threshold
    return pruned
