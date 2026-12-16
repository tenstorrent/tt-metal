# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""aten_layer_norm golden cases by planner regime, around the exact width split's row limit (2026-12-13: the split only
while 4 x tile-rows <= width tiles, kExactSplitRowsPerWidth). Each case is checked as the golden cut checks it
(ln_reference.run_and_check: torch.native_layer_norm in float64 on the CPU, eval.metrics.DEFAULT_TOLERANCES for x's
dtype, zeros in every output's tile padding, the inputs untouched).

The regimes (aten_layer_norm_planner.cpp planner_split_group; tile-rows = leading dims x ceil(H / 32), wt = width in
tiles, the 110-core grid of a p150b):
- split: 2 x tile-rows <= cores, wt >= 16 and 4 x tile-rows < wt: each tile-row over g = min(sqrt(wt), cores /
  tile-rows) cores with the statistics combined across them;
- whole rows, formerly split: 4 x tile-rows >= wt with tile-rows <= cores / 2 (Whisper's encoder, BERT);
- whole rows: tile-rows > cores / 2, or wt < 16;
- wide: rows no single core holds (the exact split's wide groups; not affected by the limit).
- wide, many tile-rows: the wide groups with more tile-rows per core than one block holds, the width split unevenly
  (the last member's slice narrower: 5120 = 54 / 54 / 52 tiles). Before 2026-12-16 the last member streamed its
  narrower rows through a ring sized for the wider slice: its reader ran past the input CB (into the CBs above it, then
  past L1) while its compute read from the wrapped pointer -- NaN / inf / 1e19 outputs and device hangs
  (aten_layer_norm_program_factory.cpp: such a core now gets a ring of its own rows). Wan2.2's DiT norm3 is
  [1, 7800, 5120].
"""

import pytest
import ttnn

from tests.ttnn.unit_tests.operations.aten_layer_norm.pre_migration.ln_reference import run_and_check
from tests.ttnn.unit_tests.operations.aten_layer_norm.pre_migration.test_acceptance import (  # noqa: F401
    aten_layer_norm_op,
)

BF16, FP32 = ttnn.bfloat16, ttnn.float32

# (x shape, k, dtype, affine, stats); tile-rows / wt / regime in the comment
REGIME_CASES = [
    # split
    pytest.param((1, 77, 768), 1, BF16, "weight_bias", True, id="split_clip_1x77x768"),  # 3 / 24: g 4
    pytest.param((2, 77, 2048), 1, BF16, "weight", False, id="split_2x77x2048"),  # 6 / 64: g 8
    pytest.param((1, 128, 3072), 1, BF16, "weight_bias", False, id="split_1x128x3072"),  # 4 / 96: g 9
    pytest.param((1, 1, 1280), 1, FP32, "weight", True, id="split_decode_1x1x1280_fp32"),  # 1 / 40: g 6
    pytest.param((1, 288, 1280), 1, BF16, "weight_bias", True, id="split_limit_9rows_wt40"),  # 9 / 40: 36 < 40
    # whole rows, formerly split
    pytest.param((1, 320, 1280), 1, BF16, "weight_bias", True, id="whole_limit_10rows_wt40"),  # 10 / 40: 40 = 40
    pytest.param((2, 77, 768), 1, FP32, "weight_bias", True, id="whole_limit_2x77x768_fp32"),  # 6 / 24: 24 = 24
    pytest.param((1, 1500, 1280), 1, BF16, "weight_bias", True, id="whole_whisper_1x1500x1280"),  # 47 / 40
    pytest.param((1, 1500, 1280), 1, FP32, "weight_bias", False, id="whole_whisper_1x1500x1280_fp32"),  # 47 / 40
    pytest.param((8, 128, 768), 1, BF16, "weight_bias", False, id="whole_bert_8x128x768"),  # 32 / 24
    pytest.param((1, 512, 768), 1, FP32, "bias", True, id="whole_bert_1x512x768_fp32"),  # 16 / 24
    pytest.param((2, 300, 2048), 1, BF16, "none", True, id="whole_2x300x2048_h_pad"),  # 20 / 64: 80 > 64
    pytest.param((4, 100, 1000), 1, BF16, "weight_bias", True, id="whole_4x100x1000_w_pad"),  # 16 / 32 (partial)
    # whole rows
    pytest.param((8, 512, 1024), 1, BF16, "weight_bias", True, id="whole_bge_8x512x1024"),  # 128 / 32
    pytest.param((60, 25, 1280), 1, BF16, "weight", False, id="whole_60x25x1280"),  # 60 / 40: > cores / 2
    # wide
    pytest.param((2, 32, 16384), 1, BF16, "weight_bias", True, id="wide_2x32x16384"),  # 2 / 512
    # wide, many tile-rows; comment: tile-rows / wt, slice / last slice (tiles), tile-rows per core / block height
    pytest.param((1, 7800, 5120), 1, BF16, "weight_bias", False, id="rows_wan_1x7800x5120"),  # 244/160 54/52 7/5
    pytest.param((1, 2228, 5120), 1, FP32, "weight_bias", True, id="rows_1x2228x5120_fp32"),  # 70/160 54/52 2/1
    pytest.param((1, 9548, 5120), 1, FP32, "weight_bias", False, id="rows_1x9548x5120_fp32"),  # 299/160 54/52 9/1
    pytest.param((1, 4424, 4096), 1, FP32, "weight_bias", True, id="rows_1x4424x4096_fp32"),  # 139/128 43/42 4/3
    pytest.param((1, 5400, 4096), 1, FP32, "weight", False, id="rows_1x5400x4096_fp32_w"),  # 169/128 43/42 5/4
    pytest.param((1, 7800, 8192), 1, FP32, "none", True, id="rows_1x7800x8192_fp32_none"),  # 244/256 86/84 7/2
    pytest.param((1, 6132, 8192), 1, BF16, "weight", False, id="rows_1x6132x8192_w"),  # 192/256 52/48 9/7
    pytest.param((1, 7000, 5000), 1, FP32, "weight_bias", False, id="rows_1x7000x5000_w_pad"),  # 219/157 32/29 10/4
    pytest.param((4, 1950, 5120), 1, BF16, "weight_bias", True, id="rows_4x1950x5120_h_pad"),  # 244/160 54/52 7/5
    pytest.param((3, 2600, 5120), 1, FP32, "bias", False, id="rows_3x2600x5120_fp32_b"),  # 246/160 54/52 7/2
]


@pytest.mark.parametrize(("shape", "k", "dtype", "affine", "stats"), REGIME_CASES)
def test_planner_regime(aten_layer_norm_op, device, shape, k, dtype, affine, stats):
    run_and_check(aten_layer_norm_op, device, shape, k, dtype, affine, stats=stats, seed=sum(shape))
