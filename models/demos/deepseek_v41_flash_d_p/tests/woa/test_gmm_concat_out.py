# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""P1.4: the fork test of ttnn.bringup.ds41.grouped_matmul(concat_out=True) (wo_a writes the concatenated groups itself,
ttnn/ttnn/bringup/ds41/grouped_matmul/tests/unit/test_grouped_matmul_concat_out.py) on the resident runner's held mesh
(only model test files share a batch process, core/batch.shareable).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/woa/test_gmm_concat_out.py"
"""

import importlib.util
from pathlib import Path

_FORK_TEST = (
    Path(__file__).resolve().parents[5]
    / "ttnn/ttnn/bringup/ds41/grouped_matmul/tests/unit/test_grouped_matmul_concat_out.py"
)
_spec = importlib.util.spec_from_file_location("ds41_fork_test_grouped_matmul_concat_out", _FORK_TEST)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
# (loaded by path: importing ttnn.bringup.ds41.<op>.tests would make the folder shadow the op ttnn.bringup.ds41.<op>)
test_concat_out_same_bytes = _mod.test_concat_out_same_bytes

BATCH_SHARED = True  # (a mesh-only op test: 0 model loads)
