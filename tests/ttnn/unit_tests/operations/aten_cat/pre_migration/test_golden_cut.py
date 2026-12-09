# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut for ``aten_cat``: a compact slice of ``eval/golden_tests/aten_cat`` run every port round.

Every value of every SUPPORTED axis appears in at least one case (dtype bfloat16 / float32 / int32; TILE; cat_dim
outer / h / w; n_inputs one / two / many; dim_alignment and alignment tile_aligned / non_aligned), combined freely,
plus the smallest (kv_append_decode) and the largest (unet_skip, 1920 output tiles) of the golden INPUTS and the third
(rotary_q). Each case is built and checked exactly as the golden suite does (``helpers.make_inputs`` /
``upload_inputs`` with poisoned tile padding, ``pytorch_aten_cat`` as the reference, ``check_new_buffer`` and the
bit-exact ``check_exact`` with its zero-padding check), but the operation is called through the ``aten_cat_op``
route fixture (``conftest.py``), so the native run checks the registered C++ op under the generic_op guard.
INVALID and EXCLUSIONS are empty: no cell is left out. The single-device op has no mesh topology to cover.
"""

from __future__ import annotations

import pytest
import ttnn

from eval.golden_tests.aten_cat.feature_spec import CASES, INPUTS
from eval.golden_tests.aten_cat.helpers import (
    FILLS,
    POISON,
    STALE,
    check_exact,
    check_new_buffer,
    dirty_output_dram,
    make_inputs,
    pytorch_aten_cat,
    to_holder,
    upload_inputs,
)

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
_NAME = {BF16: "bfloat16", F32: "float32", I32: "int32"}

assert {CASES[n] for n in ("unet_skip", "rotary_q", "kv_append_decode")} == set(INPUTS), "golden INPUTS changed"


def _cut(name, dtype, **extras):
    return pytest.param(CASES[name], dtype, extras, id=f"{name}-{_NAME[dtype]}")


def _shapes(case_id, shapes, dim, dtype, **extras):
    return pytest.param((tuple(map(tuple, shapes)), dim), dtype, extras, id=f"{case_id}-{_NAME[dtype]}")


CUT = [
    _cut("unet_skip", BF16),  # the largest golden INPUT: outer, two, tile_aligned, tile_aligned (1920 tiles)
    _cut("kv_append_decode", F32),  # the smallest golden INPUT: h, two, dim non_aligned
    _cut("rotary_q", I32),  # the third golden INPUT: w, two, tile_aligned
    _cut("paged_kv_64", BF16),  # many (64, the most), h, every other input starting mid-tile
    _cut("kv_first_update", BF16),  # one: an empty (0,) input skipped, the output a copy
    _cut("rotary_q_15", BF16),  # w, alignment non_aligned (15 valid rows per tile)
    _cut("input_ids", I32, values="int64"),  # w, both non_aligned, int64 held in int32
    _cut("rows_5_seams_113", I32),  # h, many (5), every seam mid-tile, partial last tile column
    _cut("mask_stack_15", BF16, values="bool"),  # outer, partial along both dims, bool held in bfloat16
    _cut("hidden_states_stack", BF16),  # outer, many (29)
    _cut("gptj_rotary_stack", BF16),  # w, size-1 inputs, rank 5
    _cut("rotary_emb", F32, same=True),  # float32, one tensor passed twice
    # test_regression.py's special values and padding fills (each input its own fill, stale output DRAM)
    _shapes("h_seam_special", [(1, 2, 46, 64), (1, 2, 1, 64)], -2, F32, special=True),
    _shapes("w_seam_special", [(1, 2, 32, 48), (1, 2, 32, 16)], -1, BF16, special=True),
    _shapes(
        "w_three_partial_fills",
        [(1, 2, 15, 20), (1, 2, 15, 30), (1, 2, 15, 13)],
        -1,
        BF16,
        fills="distinct",
        dirty_output=True,
    ),
    _shapes("rank1_fills", [(5,), (40,)], 0, I32, fills="distinct", dirty_output=True),
]


@pytest.mark.parametrize(("inputs", "dtype", "extras"), CUT)
def test_golden_cut(device, aten_cat_op, inputs, dtype, extras):
    shapes, dim = inputs
    layout = ttnn.TILE_LAYOUT
    cpu = make_inputs(inputs, dtype, extras, seed=0)
    expected = to_holder(pytorch_aten_cat(cpu, dim))
    fills = FILLS[dtype] if extras.get("fills") == "distinct" else [POISON[dtype]]
    tt = upload_inputs(cpu, device, dtype=dtype, layout=layout, same=extras.get("same", False), fills=fills)
    stale = None
    if extras.get("dirty_output"):
        dirty_output_dram(expected.shape, device, dtype=dtype, layout=layout)
        stale = STALE[dtype]
    out = aten_cat_op(tt, dim)
    if aten_cat_op.mode == "source":
        assert aten_cat_op.last_dispatches == 1, f"{aten_cat_op.last_dispatches} generic_op dispatches"
    check_new_buffer(out, tt)
    check_exact(out, expected, dtype=dtype, expected_layout=layout, shapes=shapes, dim=dim, fills=fills, stale=stale)
