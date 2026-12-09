# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Golden coverage cut of aten_strided_copy, run every migration round (the golden suite itself runs once, at the end).

Every value of every SUPPORTED axis appears in at least one case (values combined across cases, not their product):
dtype bfloat16 / float32 / int32, layout TILE, view_kind rows / expand / slice / transpose / general, alignment
tile_aligned / h_non_aligned / w_non_aligned. The cut holds all four golden INPUTS (the smallest, k_transpose: 65536
elements; the largest, qwen3_head_split: 262144 elements, also in float32, the most bytes per call), and the golden
regression's special bit patterns (NaN payloads, infinities, -0.0, subnormals) through a transpose. Each case is built
and checked by the golden suite's own helpers: make_storage, create_ttnn_input_tensor (src padding poisoned), the
reference pytorch_aten_strided_copy and check_exact (bit for bit, zero tile padding: the op's tolerance is exact).
The golden suite has no INVALID cells and EXCLUSIONS is empty. One chip only: the op is single-device.
"""

import pytest
import ttnn

from aten_strided_copy_pm_cases import acceptance_route  # this directory, put on sys.path by conftest.py
from eval.golden_tests.aten_strided_copy.feature_spec import VIEWS, torch_view
from eval.golden_tests.aten_strided_copy.helpers import (
    check_exact,
    create_ttnn_input_tensor,
    make_storage,
    pytorch_aten_strided_copy,
)

# The acceptance suite's route selection: the same fixture, source or native.
aten_strided_copy_op = acceptance_route().aten_strided_copy_op

BF16, F32, I32 = ttnn.bfloat16, ttnn.float32, ttnn.int32
_KT_REGRESSION = torch_view((1, 2, 64, 96), lambda k: k.transpose(-2, -1))  # test_regression.py's K^T

# (inputs, dtype, values) and the axis values each case contributes
CUT = [
    pytest.param(VIEWS["qwen3_head_split"], BF16, "random", id="qwen3_head_split-bf16"),  # largest INPUT; rows, h_non
    pytest.param(VIEWS["qwen3_head_split"], F32, "random", id="qwen3_head_split-f32"),  # largest, 4-byte
    pytest.param(VIEWS["repeat_kv"], I32, "random", id="repeat_kv-i32"),  # expand, tile_aligned
    pytest.param(VIEWS["rotary_half_hi"], F32, "random", id="rotary_half_hi-f32"),  # slice, tile_aligned
    pytest.param(VIEWS["k_transpose"], BF16, "random", id="k_transpose-bf16"),  # smallest INPUT; transpose
    pytest.param(VIEWS["k_transpose"], I32, "random", id="k_transpose-i32"),  # transpose, 4-byte
    pytest.param(VIEWS["llama_head_split"], BF16, "random", id="llama_head_split-bf16"),  # rows, tile_aligned
    pytest.param(VIEWS["k_transpose_window"], F32, "random", id="k_transpose_window-f32"),  # transpose, h_non
    pytest.param(VIEWS["cols_from_16"], F32, "random", id="cols_from_16-f32"),  # slice, w_non_aligned
    pytest.param(VIEWS["step_cols"], BF16, "random", id="step_cols-bf16"),  # general
    pytest.param(VIEWS["nhwc_to_nchw"], I32, "random", id="nhwc_to_nchw-i32"),  # general, 4-byte
    pytest.param(_KT_REGRESSION, BF16, "special", id="k_transpose_special-bf16"),  # special bits, transposed
    pytest.param(_KT_REGRESSION, F32, "special", id="k_transpose_special-f32"),
]


@pytest.mark.parametrize(("inputs", "dtype", "values"), CUT)
def test_golden_cut(aten_strided_copy_op, device, inputs, dtype, values):
    src_shape, size, stride, storage_offset = inputs
    storage = make_storage(src_shape, dtype, values=values, seed=0)
    expected = pytorch_aten_strided_copy(storage, size, stride, storage_offset)
    src = create_ttnn_input_tensor(storage, device, dtype=dtype, layout=ttnn.TILE_LAYOUT)
    out = aten_strided_copy_op(src, list(size), list(stride), storage_offset)
    assert aten_strided_copy_op.mode == "native" or aten_strided_copy_op.last_dispatches == 1
    check_exact(out, expected, dtype=dtype, expected_layout=ttnn.TILE_LAYOUT)
