# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP.1: layer_send with mesh_program=True (FABRIC_PROGRAMS=mesh): GLUED (test_glued_ops: the glued window region,
carries, ring pieces; its first / last chip differ in structure, so a few mesh rectangles) and SNAP_ONCE
(test_sn1_snapshot_once: 1..8 segments, every owner pattern, sharded and interleaved slabs; one program a build on the
8x4 torus), every chip's bytes checked against the host (and SNAP_ONCE against the per-segment kinds). Needs a 2D-fabric
mesh (the model's 8x4)."""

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
_glued = _load(_T + "packed/test_glued_ops.py", "op1_test_glued_ops")
_once = _load(_T + "test_sn1_snapshot_once.py", "op1_test_sn1_snapshot_once")


@pytest.fixture(autouse=True)
def _mesh(monkeypatch):
    yield from _op1.mesh_programs(monkeypatch, ("layer_send GLUED", "layer_send SNAP_ONCE"))


test_glued_ops = _glued.test_glued_ops
test_snapshot_once_bytes = _once.test_snapshot_once_bytes
