# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The gather engine's op test (deepseek_v41_flash_d_p GE.1) run from the op's folder: random records on every chip,
every table shape the model writes (a history piece, an out-of-band tails piece, a key piece on a column group), drains
and paced regions, checked byte for byte against the host on every chip. Needs a 2D-fabric mesh (the model's 8x4)."""

import importlib.util
from pathlib import Path

_F = Path(__file__).resolve().parents[6] / "models/demos/deepseek_v41_flash_d_p/tests/packed/test_gather_engine_op.py"
_spec = importlib.util.spec_from_file_location("ge1_test_gather_engine_op", _F)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
test_gather_engine_op = _mod.test_gather_engine_op
