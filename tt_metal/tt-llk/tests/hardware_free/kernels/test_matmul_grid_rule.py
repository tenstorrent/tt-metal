# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The python mirrors of the matmul grid rules (matmul_prod_keys.grid_main_cell and the cell tables beside it) equal matmul_grid_main_form and the cell tables of llk_matmul_forms.h and
matmul_harness_forms.h, so drift between them fails here.

The headers are compiled on the host against a stub of llk_defs.h (check_matmul_grid_rule.py in python_tests).
"""

import os
import shutil

import pytest

os.environ.setdefault("CHIP_ARCH", "blackhole")


@pytest.mark.timeout(
    3000
)  # the check compiles and runs several million cells on the host (about 5 minutes of CPU)
@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_matmul_grid_rule_matches_header():
    import check_matmul_grid_rule

    assert check_matmul_grid_rule.main() == 0
