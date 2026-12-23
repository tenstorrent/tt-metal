# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CI subset of reduce_explicit_modes.py: one or a few cases per explicit reduce() parameter that
test_reduce_algorithm_example.py does not cover."""

import pytest

from tests.ttnn.unit_tests.kernel_lib.reduce.reduce_explicit_modes import ALL_CASES, check_case

pytestmark = pytest.mark.use_module_device

SMOKE_CASES = (
    "reload-FoldViaAdd-REDUCE_ROW-NoWaitNoPop-calls3",
    "reload-FoldViaAdd-REDUCE_COL-NoWaitNoPop-calls3",
    "reload-CopySeedPairs-REDUCE_ROW-NoWaitNoPop-calls3",
    "reload-CopySeedPairs-REDUCE_COL-NoWaitNoPop-calls3",
    "reload-CopySeedSfpuAdd-REDUCE_ROW-NoWaitNoPop-calls3",
    "reload-CopySeedSfpuAdd-REDUCE_COL-NoWaitNoPop-calls3",
    "reload-CopySeedPairs-partial-REDUCE_ROW",
    "reload-CopySeedPairs-partial-REDUCE_COL",
    "skip-SUM-REDUCE_ROW-NoWaitNoPop-calls2",
    "skip-SUM-REDUCE_COL-NoWaitNoPop-calls2",
    "skip-SUM-REDUCE_SCALAR-NoWaitNoPop-calls2",
    "chunk-Native-BulkWaitBulkPop-chunk2",
    "chunk-TileSum-BulkWaitBulkPop-chunk2",
    "chunk-Native-int32-chunk2",
    "algorithm-TileSum-SUM-REDUCE_COL-BulkWaitBulkPop-calls1",
    "algorithm-TileSum-SUM-REDUCE_ROW-BulkWaitBulkPop-calls2",
    "algorithm-TileSum-SUM-REDUCE_COL-BulkWaitBulkPop-calls2",
    "offset-Native-partial-REDUCE_COL",
    "offset-TileSum-partial-REDUCE_COL",
    "streamed-input-TileSum-REDUCE_ROW-cb3-partial5-calls2",
    "streamed-input-TileSum-REDUCE_COL-cb3-partial5-calls2",
    "stride-TileSum-REDUCE_ROW-NoWaitNoPop",
    "stride-TileSum-REDUCE_COL-NoWaitNoPop",
    "regression-post-exp-REDUCE_COL-BulkWaitBulkPop",
    "no-auxiliary-fp32-SUM-REDUCE_ROW-calls1",
    "sfpu-scale-int32-REDUCE_ROW-calls3",
    "sfpu-scale-int32-REDUCE_COL-calls3",
    "sfpu-scale-fp32-REDUCE_ROW-calls3",
    "sfpu-scale-fp32-REDUCE_COL-calls1-post-exp",
    "partial-mask-LoFi-bf16-REDUCE_ROW",
    "partial-mask-LoFi-bf16-REDUCE_COL",
    "partial-mask-LoFi-fp32-REDUCE_ROW",
    "partial-mask-LoFi-fp32-REDUCE_COL",
)

_CASES_BY_NAME = {case.name: case for case in ALL_CASES}


@pytest.mark.parametrize("name", SMOKE_CASES)
def test_reduce_explicit_smoke(device, name):
    check_case(device, _CASES_BY_NAME[name])
