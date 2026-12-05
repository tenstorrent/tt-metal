# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""DT.1: the gather engine's DERIVE kind (the table from a template and the chunk header) vs the host-built table on
every chip, random plan shapes and headers (deepseek_v41_flash_d_p's tests/test_gather_table_derive.py, run here as is;
the resident runner runs the model's copy: fork tests under ttnn/ttnn/bringup are not batch-shareable). Needs a
2D-fabric mesh (the model's 8x4)."""

import importlib.util
from pathlib import Path

BATCH_SHARED = True
_ROOT = Path(__file__).resolve().parents[7]
_spec = importlib.util.spec_from_file_location(
    "dt1_test_gather_table_derive", _ROOT / "models/demos/deepseek_v41_flash_d_p/tests/test_gather_table_derive.py"
)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)

test_gather_table_derive = _mod.test_gather_table_derive
