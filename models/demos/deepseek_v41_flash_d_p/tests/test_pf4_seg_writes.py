# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""PF.4 (PACKED_SEG_WRITES=multi): the fork tests of the two multi-target options, run on the resident runner's held mesh
(only model test files share a batch process, core/batch.shareable):
- ttnn.bringup.ds41.update_padded_kv_cache_targets == the per-segment windowed calls, byte for byte
  (ttnn/ttnn/bringup/ds41/update_padded_kv_cache/tests/unit/test_targets.py);
- ttnn.bringup.ds41.ckv_bfp4_rows_targets == the per-segment ckv_bfp4_rows calls, byte for byte
  (ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/tests/unit/test_ckv_bfp4_rows_targets.py).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_pf4_seg_writes.py"
"""

import importlib.util
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[4]


def _fork_test(rel: str, name: str):
    # (loaded by path: importing ttnn.bringup.ds41.<op>.tests would make the folder shadow the op, DS41-474)
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_upkv = _fork_test(
    "ttnn/ttnn/bringup/ds41/update_padded_kv_cache/tests/unit/test_targets.py", "ds41_fork_test_upkv_targets"
)
_rows = _fork_test(
    "ttnn/ttnn/bringup/ds41/ckv_bfp4_rows/tests/unit/test_ckv_bfp4_rows_targets.py", "ds41_fork_test_rows_targets"
)
test_targets_equal_per_segment = _upkv.test_targets_equal_per_segment
test_targets_refusals = _upkv.test_targets_refusals
test_ckv_bfp4_rows_targets = _rows.test_ckv_bfp4_rows_targets
test_ckv_bfp4_rows_targets_refusals = _rows.test_ckv_bfp4_rows_targets_refusals

BATCH_SHARED = True  # (mesh-only op tests: 0 model loads)
