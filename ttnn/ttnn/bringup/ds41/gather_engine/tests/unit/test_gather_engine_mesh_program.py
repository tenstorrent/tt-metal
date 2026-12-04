# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""OP.1: the gather engine's op test (deepseek_v41_flash_d_p GE.1) with mesh_program=True (FABRIC_PROGRAMS=mesh): the
ENGINE kind's 32 per-chip programs merged into one mesh program (per-device runtime args, common/mesh_program.hpp),
every chip's bytes checked against the host (drains, paced regions, every table shape), and the builds checked merged
(one program a build on the 8x4 torus). Needs a 2D-fabric mesh (the model's 8x4)."""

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
_ge = _load(_T + "packed/test_gather_engine_op.py", "op1_test_gather_engine_op")


@pytest.fixture(autouse=True)
def _mesh(monkeypatch):
    yield from _op1.mesh_programs(monkeypatch, ("gather_engine",))


test_gather_engine_op = _ge.test_gather_engine_op
