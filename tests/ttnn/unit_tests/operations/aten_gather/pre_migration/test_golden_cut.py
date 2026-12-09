# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_gather, run through the acceptance suite's route-selected entry.

Every value of every axis in the op's SUPPORTED (dtype bfloat16 / float32 / int32; layout TILE; mode embedding /
index_select / gather; dim_kind rows / cols / outer; index_rows one / many; alignment tile_aligned / non_aligned)
appears in at least one case, combined freely across cases. The golden INPUTS (roberta_positions, beam_reorder,
attn_topk: the smallest and the largest included) run once each, in different dtypes; the rest are the golden loose
cases that do the most work per call (the Qwen3 table lookups, OPT's 2048 output tiles, top-p over the vocabulary) and
one per remaining kernel path. Inputs, reference and check are the golden suite's own (eval/golden_tests/aten_gather/
helpers.py): random bit patterns, poisoned tile padding, a bit-exact compare and zeros in the output's tile padding.
"""

import pytest
import ttnn

from eval.golden_tests.aten_gather.feature_spec import CASES
from eval.golden_tests.aten_gather.helpers import (
    check_exact,
    index_size,
    make_index,
    make_values,
    pytorch_aten_gather,
    upload_index,
    upload_x,
)
from tests.ttnn.unit_tests.operations.aten_gather.pre_migration.test_acceptance import aten_gather_op  # noqa: F401

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32

# (golden case name, dtype, extras: "index" pattern / "values" kind as in the golden feature_spec)
CUT = [
    # golden INPUTS, one dtype each
    pytest.param("roberta_positions", F32, {}, id="roberta_positions-f32"),  # embedding rows one aligned
    pytest.param("beam_reorder", I32, {}, id="beam_reorder-i32"),  # index_select outer one aligned
    pytest.param("attn_topk", BF16, {}, id="attn_topk-bf16"),  # gather cols many aligned
    # the heaviest calls (perf targets and the widest grids)
    pytest.param("qwen3_decode", BF16, {}, id="qwen3_decode-bf16"),
    pytest.param("qwen3_prefill", BF16, {}, id="qwen3_prefill-bf16"),
    pytest.param("opt_positions", BF16, {}, id="opt_positions-bf16"),
    pytest.param("topp_sort", F32, {"index": "perm"}, id="topp_sort-f32"),
    pytest.param("sort_values", BF16, {"index": "perm"}, id="sort_values-bf16"),
    # one per remaining kernel path / axis value
    pytest.param("t5_bias", BF16, {}, id="t5_bias-bf16"),  # embedding many non_aligned
    pytest.param("rotary_dim80", BF16, {"index": "sorted"}, id="rotary_dim80-bf16"),  # rows non_aligned
    pytest.param("channel_select", BF16, {}, id="channel_select-bf16"),  # index_select cols
    pytest.param("cols_partial", BF16, {}, id="cols_partial-bf16"),  # index_select cols non_aligned
    pytest.param("outer_partial", I32, {}, id="outer_partial-i32"),  # index_select outer non_aligned
    pytest.param("take_rows", BF16, {}, id="take_rows-bf16"),  # gather rows many
    pytest.param("gather_rank5", BF16, {}, id="gather_rank5-bf16"),  # gather outer many
    pytest.param("topk_sampling", F32, {"index": "topk"}, id="topk_sampling-f32"),  # gather cols one non_aligned
]


@pytest.mark.parametrize("name,dtype,extras", CUT)
def test_golden_cut(name, dtype, extras, device, aten_gather_op):
    inputs = CASES[name]
    mode, x_shape, dim, _ = inputs
    x = make_values(x_shape, dtype, values=extras.get("values", "random"), seed=0)
    index = make_index(inputs, extras.get("index", "random"), seed=1)
    expected = pytorch_aten_gather(x, dim, index, mode)
    tx = upload_x(x, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    ti = upload_index(index, device, size=index_size(inputs), layout=ttnn.TILE_LAYOUT)
    out = aten_gather_op(tx, dim, ti, mode=mode)
    if aten_gather_op.mode == "source":
        assert aten_gather_op.last_dispatches == 1
    check_exact(out, expected, x=x, dim=dim, index=index, mode=mode, dtype=dtype, expected_layout=ttnn.TILE_LAYOUT)
