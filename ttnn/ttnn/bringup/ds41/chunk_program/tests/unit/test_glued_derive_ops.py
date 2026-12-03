# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""deepseek_v41_flash_d_p's op test test_glued_derive_ops run from the fork's folder (PK8.1): every layout kind the model sends (random
glued / chip-aligned layouts, 1-token, idle, replay and split segments, up to tt/packed.GLUED_MAX = 8 segments) on
ttnn.bringup.ds41.chunk_program, checked byte for byte against the host functions on every chip. Needs the model's 8x4 2D-fabric
mesh and BRINGUP_CHUNK=8192 for the 8-segment layouts."""

import importlib.util
from pathlib import Path

_F = Path(__file__).resolve().parents[7] / "models/demos/deepseek_v41_flash_d_p/tests/packed/test_glued_derive_ops.py"
_spec = importlib.util.spec_from_file_location("pk81_test_glued_derive_ops", _F)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
test_glued_derive_ops = _mod.test_glued_derive_ops
