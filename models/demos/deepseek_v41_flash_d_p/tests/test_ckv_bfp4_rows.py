# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""MB.4: the fork test of ttnn.bringup.ds41.ckv_bfp4_rows (ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/tests/unit/test_ckv_bfp4_rows.py)
run on the resident runner's held mesh (only model test files share a batch process, core/batch.shareable).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_ckv_bfp4_rows.py"
"""

import importlib.util
from pathlib import Path

_FORK_TEST = (
    Path(__file__).resolve().parents[4] / "ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/tests/unit/test_ckv_bfp4_rows.py"
)
_spec = importlib.util.spec_from_file_location("ds41_fork_test_ckv_bfp4_rows", _FORK_TEST)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
# (loaded by path: importing ttnn.bringup.ds41.<op>.tests would make the folder shadow the op ttnn.bringup.ds41.<op>)
test_ckv_bfp4_rows = _mod.test_ckv_bfp4_rows
test_ckv_bfp4_rows_refusals = _mod.test_ckv_bfp4_rows_refusals

BATCH_SHARED = True  # (a mesh-only op test: 0 model loads)
