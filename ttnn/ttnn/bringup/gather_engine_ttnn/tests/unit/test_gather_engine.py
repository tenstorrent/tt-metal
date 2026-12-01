# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The gather engine's op test run from the op's folder (model_bringup: deepseek_v41_flash_d_p GS.1's single-request
pieces, unicast and F_MCAST): random records on every chip, drains and paced regions, three chunks in a row, checked
byte for byte against the host on every chip, then equal to high_bw_all_gather's output. Needs a 2D-fabric mesh (the
model's 8x4). The batching branch runs GE.1's packed-chunk op test here."""

import importlib.util
from pathlib import Path

_F = Path(__file__).resolve().parents[6] / "models/demos/deepseek_v41_flash_d_p/tests/test_single_gather_op.py"
_spec = importlib.util.spec_from_file_location("gs1_test_single_gather_op", _F)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
test_single_gather_op = _mod.test_single_gather_op
