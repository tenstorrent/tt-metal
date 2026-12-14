# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: the cache-only vs bank comparison (tests/test_m4_cache_only_vs_bank.compare_ffn_tensors).

On silicon (2026-12-13, reports/07 section 6) 155/156 FFN device tensors were identical and the 156th was
routed_expert.weight_address_table, which holds each live copy's own DRAM addresses. The test's assert predated
that exclusion; this pins the fixed comparison: the address table is excluded, anything else differing fails.
"""

from __future__ import annotations

from models.demos.minimax_m4.tests.test_m4_cache_only_vs_bank import compare_ffn_tensors

ADDR = "ffn.experts.routed_expert.weight_address_table"


def _sets(n=155, differ=()):
    a = {f"ffn.t{i}": i for i in range(n)}
    a[ADDR] = 1000
    b = dict(a)
    b[ADDR] = 2000  # two live copies: different buffer addresses
    for k in differ:
        b[k] = -1
    return a, b


def test_verified_state_passes():
    a, b = _sets()
    addr, bad = compare_ffn_tensors(a, b, lambda x, y: x == y)
    assert addr == [ADDR] and bad == []
    assert len(a) - len(addr) - len(bad) == 155


def test_other_tensor_difference_fails():
    a, b = _sets(differ=["ffn.t7"])
    _, bad = compare_ffn_tensors(a, b, lambda x, y: x == y)
    assert bad == ["ffn.t7"]


def test_missing_address_table_or_key_mismatch_fails(expect_error):
    a, b = _sets()
    del a[ADDR], b[ADDR]
    with expect_error(AssertionError, "address table"):
        compare_ffn_tensors(a, b, lambda x, y: x == y)
    a, b = _sets()
    b["extra"] = 0
    with expect_error(AssertionError, "tensor sets differ"):
        compare_ffn_tensors(a, b, lambda x, y: x == y)
