# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""deepseek_v41_flash_d_p's op test of the kind SNAP_ONCE (SN.1) run from the fork's folder: every chip's slab bytes
against the host and against the per-segment kinds (SNAP_MULTI / SNAP_DYN), 1..8 segments, chip-aligned and random
block owners, ND-sharded (32- and 2-row shards) and interleaved slabs; one program a slab geometry; device us a call.
Needs a 2D-fabric mesh of 2 chips or more (the model's 8x4)."""

import importlib.util
from pathlib import Path

_F = Path(__file__).resolve().parents[7] / "models/demos/deepseek_v41_flash_d_p/tests/test_sn1_snapshot_once.py"
_spec = importlib.util.spec_from_file_location("sn1_test_snapshot_once", _F)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
test_snapshot_once_bytes = _mod.test_snapshot_once_bytes
test_snapshot_once_timing = _mod.test_snapshot_once_timing
