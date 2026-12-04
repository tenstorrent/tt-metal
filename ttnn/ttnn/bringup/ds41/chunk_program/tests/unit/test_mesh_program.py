# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP.1: chunk_program's per-chip kinds with mesh_program=True (FABRIC_PROGRAMS=mesh): OWNED_SEND (the owned history
send, test_owned_send_ops: 4 x 8 chips, idle chips, 1 + 31, six mixed, tails, inside a gather region) and DERIVE (the
glued derive, test_glued_derive_ops: every layout kind, up to 8 segments), every chip's bytes checked against the host,
the builds checked merged (one program a build on the 8x4 torus). Needs the model's 8x4 2D-fabric mesh and
BRINGUP_CHUNK=8192 for the 8-segment layouts."""

import importlib.util
from pathlib import Path

import pytest

BATCH_SHARED = True
_ROOT = Path(__file__).resolve().parents[7]


def _load(rel, name):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_T = "models/demos/deepseek_v41_flash_d_p/tests/"
_op1 = _load(_T + "op1_mesh_programs.py", "op1_mesh_programs")
_owned = _load(_T + "packed/test_owned_send_ops.py", "op1_test_owned_send_ops")
_derive = _load(_T + "packed/test_glued_derive_ops.py", "op1_test_glued_derive_ops")


@pytest.fixture(autouse=True)
def _mesh(monkeypatch):
    yield from _op1.mesh_programs(monkeypatch, ("chunk_program OWNED_SEND", "chunk_program DERIVE"))


test_owned_send_ops = _owned.test_owned_send_ops
test_glued_derive_ops = _derive.test_glued_derive_ops
