# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP.1 (FABRIC_PROGRAMS=mesh): the ds41 fabric ops' byte tests with their per-chip programs merged into mesh programs,
mesh only (no model; the resident runner's held mesh): gather_engine ENGINE (test_gather_engine_op), chunk_program
OWNED_SEND (test_owned_send_ops) and DERIVE (test_glued_derive_ops), layer_send GLUED (test_glued_ops) and SNAP_ONCE
(test_sn1_snapshot_once: bytes vs the host and vs the per-segment kinds). Every chip's bytes against the host (the
per-chip programs' recorded truth), and each op's builds checked merged (op1_mesh_programs.py). The forks' tests/unit
test_*mesh_program.py run the same from the fork folders.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task OP.1 --cmd "BRINGUP_CHUNK=8192 \\
        scripts/run_safe_pytest.sh --run-all --no-precompile \\
        models/demos/deepseek_v41_flash_d_p/tests/test_op1_mesh_programs.py"
"""

import pytest

from models.demos.deepseek_v41_flash_d_p.tests import op1_mesh_programs as _op1
from models.demos.deepseek_v41_flash_d_p.tests import test_sn1_snapshot_once as _once
from models.demos.deepseek_v41_flash_d_p.tests.packed import test_gather_engine_op as _ge
from models.demos.deepseek_v41_flash_d_p.tests.packed import test_glued_derive_ops as _derive
from models.demos.deepseek_v41_flash_d_p.tests.packed import test_glued_ops as _glued
from models.demos.deepseek_v41_flash_d_p.tests.packed import test_owned_send_ops as _owned

BATCH_SHARED = True  # (mesh-only op tests: 0 model loads)
BATCH_LAYERS = "executed"

NAMES = (
    "gather_engine",
    "chunk_program OWNED_SEND",
    "chunk_program DERIVE",
    "layer_send GLUED",
    "layer_send SNAP_ONCE",
)


@pytest.fixture(autouse=True)
def _mesh(monkeypatch):
    yield from _op1.mesh_programs(monkeypatch, NAMES)


test_gather_engine_op = _ge.test_gather_engine_op
test_owned_send_ops = _owned.test_owned_send_ops
test_glued_derive_ops = _derive.test_glued_derive_ops
test_glued_ops = _glued.test_glued_ops
test_snapshot_once_bytes = _once.test_snapshot_once_bytes
