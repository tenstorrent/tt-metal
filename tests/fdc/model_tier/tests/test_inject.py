# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tests.fdc.model_tier.inject import (
    SENTINEL,
    StageLayout,
    check_device_contract,
    make_selection,
    per_chip_counts,
    to_global_host,
    water_fill,
)
from tests.fdc.model_tier.load_plan import STAGES, kv_stripe

L = StageLayout(sp=8, tp=4, chunk=5120)
PREFIX = 527360


def test_layout_stripes():
    assert L.stripe_rows == 160 and L.num_chips == 32
    assert int(L.owner_chip(torch.tensor(5119))) == 31
    assert int(L.owner_chip(torch.tensor(PREFIX + 7 * 160))) == 7
    for chip in range(L.num_chips):
        q = L.query_rows(chip)
        assert (L.owner_chip(torch.arange(q.start, q.stop)) == chip).all()


def test_stripe_matches_load_plan_8x4():
    for chip in range(L.num_chips):
        assert kv_stripe(L.coord(chip), STAGES["8x4"]) == chip


def test_water_fill():
    assert water_fill([10] * 4, 8) == [2, 2, 2, 2]
    assert water_fill([1, 10, 0, 10], 9) == [1, 4, 0, 4]
    assert sum(water_fill([3, 3], 100)) == 6


def test_avg_no_prefix_spreads_evenly():
    sel = make_selection("avg", start=0, rows=L.chunk, topk=2048, layout=L, seed=1)
    check_device_contract(sel.indices, 0)
    counts = per_chip_counts(sel.indices, L)
    assert int(counts.min()) > 0
    assert sel.self_fallback_rows == 0


@pytest.mark.parametrize("targets", [[0], [4], [0, 1, 4, 5, 8, 9, 12, 13]])
def test_hot_no_prefix_stays_on_targets(targets):
    sel = make_selection("hot", start=0, rows=L.chunk, topk=2048, layout=L, targets=targets, seed=2)
    check_device_contract(sel.indices, 0)
    counts = per_chip_counts(sel.indices, L)
    off = [c for c in range(L.num_chips) if c not in targets]
    # Rows before the first target stripe can only attend to their own position.
    assert int(counts[off].sum()) == sel.self_fallback_rows
    assert sel.self_fallback_rows == min(targets) * L.stripe_rows


def test_hot_long_prefix_is_full_and_contained():
    sel = make_selection("hot", start=PREFIX, rows=L.chunk, topk=2048, layout=L, targets=[7], seed=3)
    assert sel.self_fallback_rows == 0 and sel.short_rows == 0
    counts = per_chip_counts(sel.indices, L)
    assert int(counts[7]) == L.chunk * 2048 == int(counts.sum())


def test_global_host_puts_each_chips_rows_on_it():
    idx = torch.arange(L.chunk).unsqueeze(1).repeat(1, 2)
    host = to_global_host(idx, L)
    assert host.shape == (1, 1, 8 * 160, 4 * 2)
    s, t = L.coord(9)
    block = host[0, 0, s * 160 : (s + 1) * 160, t * 2 : (t + 1) * 2]
    assert torch.equal(block[:, 0], torch.arange(9 * 160, 10 * 160))


def test_contract_rejects_future_and_empty_rows():
    bad = torch.full((2, 4), SENTINEL, dtype=torch.long)
    bad[0, 0] = 0
    with pytest.raises(AssertionError, match="all-sentinel"):  # allow-pytest.raises: --noconftest
        check_device_contract(bad, 0)
    bad[1, 0] = 5
    with pytest.raises(AssertionError, match="past its query"):  # allow-pytest.raises: --noconftest
        check_device_contract(bad, 0)
