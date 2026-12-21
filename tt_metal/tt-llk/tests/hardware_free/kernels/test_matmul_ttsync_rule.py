# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The python mirror of the ttsync unpack rule (matmul_prod_keys.matmul_unpack_ttsync_cell) equals matmul_unpack_ttsync_cell of llk_matmul_forms.h, so drift between them fails here.

The header is compiled on the host against a stub of llk_defs.h (check_matmul_ttsync_rule.py in python_tests).
"""

import os
import shutil

import pytest

os.environ.setdefault("CHIP_ARCH", "blackhole")


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host g++")
def test_matmul_ttsync_rule_matches_header():
    import check_matmul_ttsync_rule

    assert check_matmul_ttsync_rule.main() == 0
