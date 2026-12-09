# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_strided_copy, checked with the golden suite's own reference and tolerances.

Every value of every SUPPORTED axis appears in at least one case (dtype bfloat16 / float32 / int32; layout TILE; view
kind rows / expand / slice / transpose / general; alignment tile_aligned / h_non_aligned / w_non_aligned), plus the
smallest (k_transpose: 64 output tiles) and the largest (qwen3_head_split: 256 output tiles) of the golden INPUTS, the
largest loose case (head_merge: 512 output tiles), the shared-staging case the by-hand sweep found
(qwen3_head_split_t40), and test_regression.py's special bit patterns (NaN payloads, +-inf, -0.0, subnormals). The
views are eval/golden_tests/aten_strided_copy/feature_spec.py's own; storage, src padding poison, reference and
check (helpers.check_exact: bit-exact values, zero tile padding) are its helpers. The op is called through the
acceptance suite's route fixture, so the cut runs on the source and on the native route alike.
"""

import importlib

import pytest
import ttnn

from eval.golden_tests.aten_strided_copy.feature_spec import VIEWS, torch_view
from eval.golden_tests.aten_strided_copy.helpers import (
    check_exact,
    create_ttnn_input_tensor,
    make_storage,
    pytorch_aten_strided_copy,
)

# the acceptance suite's route fixture (source / native selection and the native generic_op guard)
aten_strided_copy_op = importlib.import_module(
    "tests.ttnn.unit_tests.operations.aten_strided_copy.pre_migration.test_acceptance"
).aten_strided_copy_op

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32

# test_regression.py's special-value views: a Llama-style head split and a K^T
_SPECIAL_ROWS = torch_view((1, 32, 256), lambda q: q.view(1, 32, 2, 128).transpose(1, 2))
_SPECIAL_KT = torch_view((1, 2, 64, 96), lambda k: k.transpose(-2, -1))


def _cut(inputs, dtype, case_id, values="random"):
    return pytest.param(inputs, dtype, values, id=case_id)


CUT = [
    # golden INPUTS: the largest (rows / h_non_aligned) in two dtypes, the smallest (transpose / tile_aligned) in two
    _cut(VIEWS["qwen3_head_split"], BF16, "qwen3_head_split-bf16"),
    _cut(VIEWS["qwen3_head_split"], I32, "qwen3_head_split-i32"),
    _cut(VIEWS["k_transpose"], BF16, "k_transpose-bf16"),
    _cut(VIEWS["k_transpose"], F32, "k_transpose-f32"),
    # the other two INPUTS: expand / tile_aligned, slice / tile_aligned
    _cut(VIEWS["repeat_kv"], I32, "repeat_kv-i32"),
    _cut(VIEWS["rotary_half_hi"], F32, "rotary_half_hi-f32"),
    # loose cases: rows / tile_aligned, the largest loose case, the shared-staging case, expand / h_non_aligned,
    # transpose / h_non_aligned, rows and slice / w_non_aligned, general in 2- and 4-byte elements
    _cut(VIEWS["llama_head_split"], BF16, "llama_head_split-bf16"),
    _cut(VIEWS["head_merge"], BF16, "head_merge-bf16"),
    _cut(VIEWS["qwen3_head_split_t40"], BF16, "qwen3_head_split_t40-bf16"),
    _cut(VIEWS["bias_rows"], BF16, "bias_rows-bf16"),
    _cut(VIEWS["k_transpose_window"], BF16, "k_transpose_window-bf16"),
    _cut(VIEWS["head_split_dim80"], BF16, "head_split_dim80-bf16"),
    _cut(VIEWS["cols_from_16"], F32, "cols_from_16-f32"),
    _cut(VIEWS["step_cols"], BF16, "step_cols-bf16"),
    _cut(VIEWS["nhwc_to_nchw"], I32, "nhwc_to_nchw-i32"),
    # test_regression.py's special bit patterns through a row copy and a transpose
    _cut(_SPECIAL_ROWS, BF16, "special_head_split-bf16", "special"),
    _cut(_SPECIAL_KT, BF16, "special_k_transpose-bf16", "special"),
    _cut(_SPECIAL_KT, F32, "special_k_transpose-f32", "special"),
]


@pytest.mark.parametrize("inputs,dtype,values", CUT)
def test_golden_cut(device, aten_strided_copy_op, inputs, dtype, values):
    src_shape, size, stride, storage_offset = inputs
    storage = make_storage(src_shape, dtype, values=values, seed=0)
    expected = pytorch_aten_strided_copy(storage, size, stride, storage_offset)
    src = create_ttnn_input_tensor(storage, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    out = aten_strided_copy_op(src, list(size), list(stride), storage_offset)
    check_exact(out, expected, dtype=dtype, expected_layout=ttnn.TILE_LAYOUT)
