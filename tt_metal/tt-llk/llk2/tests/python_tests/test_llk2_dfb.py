# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP-DATAFLOW (CONTRACT.md §OP-DATAFLOW): wait_front<S>(buffer) / reserve_back<S>(buffer) Tensors whose release()
pops / pushes, on tt-metal's DataflowBuffer (test stand-in: helpers/llk2_test_dataflow_buffer.h, built from LLK 1.0 /
ckernel primitives). Each block: A (preloaded buffer 0) -> copy -> pack into MID (buffer 16, capacity one block: the
packer must wait for the unpacker's pop, pointers wrap every block) -> copy -> pack into Res (buffer 8).

LLK 1.0 usage reproduced: cb_wait_front / cb_pop_front / cb_reserve_back / cb_push_back + get_read_ptr/get_write_ptr
around copy_tile / pack_tile. Hybrid: LLK2 dataflow Tensors, their `address` fed to LLK1 copy/pack.
"""

from __future__ import annotations

import pytest
from helpers.llk_params import DestAccumulation
from llk2_common import (
    assert_matches,
    assert_negative_control,
    equivalence,
    impl_params,
)
from llk2_infra_common import DATAFLOW, F, copy_golden, reorder_tiles, run_infra

OP = "OP-DATAFLOW"
HEADERS = (
    "compute_api/dataflow.h",
    "compute_api/copy.h",
    "compute_api/dest.h",
    "compute_api/pack.h",
)
IMPLS = impl_params("infra", *HEADERS)
# (fmt, dest_acc, tiles per block, blocks): same in/out format (MID is read back with the input's unpack config).
CASES = [
    (F.Float16_b, DestAccumulation.No, 1, 4),
    (F.Float16_b, DestAccumulation.No, 4, 3),
    (F.Float32, DestAccumulation.Yes, 2, 3),
    (F.Bfp8_b, DestAccumulation.No, 2, 2),
]
IDS = [f"{f.name}-dest32_{d.name}-tiles{t}xblocks{b}" for f, d, t, b in CASES]


@pytest.mark.parametrize("impl", IMPLS)
@pytest.mark.parametrize("case", CASES, ids=IDS)
def test_llk2_dfb_round_trip(impl, case):
    fmt, dest_acc, tiles, blocks = case
    src, res = run_infra(impl, DATAFLOW, fmt, fmt, dest_acc, tiles, blocks)
    assert_matches(copy_golden(src, fmt), res, fmt, exact=True)
    equivalence(
        f"{OP}-{fmt.name}-{dest_acc.name}-{tiles}x{blocks}",
        impl,
        res,
        fmt,
        bitwise_expected=True,
    )


@pytest.mark.negative_control
@pytest.mark.parametrize("impl", IMPLS)
def test_llk2_dfb_negctl_pointer_not_advanced(impl):
    """A golden where every block is block 0 (a read pointer that never advances) must fail."""
    tiles, blocks = 1, 4
    src, res = run_infra(
        impl, DATAFLOW, F.Float16_b, F.Float16_b, DestAccumulation.No, tiles, blocks
    )
    golden = copy_golden(src, F.Float16_b)
    assert_matches(golden, res, F.Float16_b, exact=True)
    assert_negative_control(
        reorder_tiles(golden, [0, 0, 0, 0]), res, F.Float16_b, exact=True
    )
