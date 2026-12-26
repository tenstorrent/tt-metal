# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-READ-VALUE (CONTRACT.md §OP-READ-VALUE): read_value<T>(t, index) on the tensor at buffer 1's front (B, a UInt32
tile). Word INDEX is a tile count N, word INDEX+1 a flag (odd: write the tiles in reverse order); N and the flag drive
the loop count and addresses on unpack, math and pack, so a thread that got another value hangs or mis-writes.

LLK 1.0 usage reproduced: read_tile_value(cb, tile, element_offset) (unpack reads, mailboxes to math and pack); the
uint16 cases read the uint32 word and take the half. Hybrid: LLK2 dataflow + read_value, LLK1 copy/pack.
"""

from __future__ import annotations

import pytest
from helpers.llk_params import DestAccumulation
from llk2_common import assert_matches, assert_negative_control, impl_params
from llk2_infra_common import (
    READ,
    F,
    copy_golden,
    param_operand,
    reorder_tiles,
    run_infra,
    tile_slice,
)

OP = "OP-READ-VALUE"
HEADERS = (
    "compute_api/sync.h",
    "compute_api/dataflow.h",
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
)
IMPLS = impl_params("infra", *HEADERS)
TOTAL = 6  # tiles in A (one tile row)
# (word16, index, n, flag)
CASES = [
    (False, 0, 6, 0),
    (False, 2, 3, 1),
    (False, 5, 1, 0),
    (True, 0, 4, 1),
    (True, 4, 5, 0),
]
IDS = [f"{'u16' if w else 'u32'}-index{i}-n{n}-flag{f}" for w, i, n, f in CASES]


def _words(word16, index, n, flag):
    if not word16:
        return {index: n, index + 1: flag}
    words = {}
    for k, v in ((index, n), (index + 1, flag)):
        words[k // 2] = words.get(k // 2, 0) | (v << (16 * (k % 2)))
    return words


def _run(impl, word16, index, n, flag):
    b = param_operand(_words(word16, index, n, flag))
    src, res = run_infra(
        impl,
        READ,
        F.Float16_b,
        F.Float16_b,
        DestAccumulation.No,
        TOTAL,
        1,
        b_operand=b,
        index=index,
        word16=word16,
    )
    golden = copy_golden(src, F.Float16_b)
    order = list(range(n))
    expect = reorder_tiles(tile_slice(golden, 0, n), order[::-1] if flag & 1 else order)
    return expect, tile_slice(res, 0, n), golden


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_llk2_read_value(impl, case):
    expect, got, _ = _run(impl, *case)
    assert_matches(expect, got, F.Float16_b, exact=True)


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_read_value_negctl_flag_ignored(impl):
    """With flag = 1 the tiles go out reversed: the forward-order golden (a thread that read flag 0) must fail."""
    expect, got, golden = _run(impl, False, 0, 3, 1)
    assert_matches(expect, got, F.Float16_b, exact=True)
    assert_negative_control(tile_slice(golden, 0, 3), got, F.Float16_b, exact=True)
