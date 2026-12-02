# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The gather engine's SELECT program (kind 2; deepseek_v41_flash_d_p IX.2, the selective history fetch) run from the
op's folder: random records on every chip, every chip's clustered top-k rows (sentinel tails), several launches in a
row at several slab sizes; the remapped top-k rows and the compact history buffer checked byte for byte against the
host on every chip. Needs a 2D-fabric mesh (the model's 8x4)."""

import importlib.util
from pathlib import Path

_F = Path(__file__).resolve().parents[6] / "models/demos/deepseek_v41_flash_d_p/tests/packed/test_selective_fetch_op.py"
_spec = importlib.util.spec_from_file_location("ix2_test_selective_fetch_op", _F)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
test_selective_fetch_op = _mod.test_selective_fetch_op
