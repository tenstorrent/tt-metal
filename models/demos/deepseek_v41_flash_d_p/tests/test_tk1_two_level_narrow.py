# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""TK.1: the fork test ttnn/ttnn/bringup/ds41/topk_large_indices/tests/unit/test_two_level_narrow.py (the narrow
two-level top-k, k <= 512 at K' 512) on the resident runner's held mesh (a shareable test file must live under models/,
core/batch.shareable; 0 model loads).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_tk1_two_level_narrow.py"
"""

import importlib.util
from pathlib import Path

_F = (
    Path(__file__).resolve().parents[4]
    / "ttnn/ttnn/bringup/ds41/topk_large_indices/tests/unit/test_two_level_narrow.py"
)
_S = importlib.util.spec_from_file_location("ds41_topk_two_level_narrow", _F)
_M = importlib.util.module_from_spec(_S)
_S.loader.exec_module(_M)

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)

test_two_level_narrow = _M.test_two_level_narrow
test_two_level_narrow_tensor_length_and_repeat = _M.test_two_level_narrow_tensor_length_and_repeat
test_two_level_wide_unchanged = _M.test_two_level_wide_unchanged
