# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.ring_indexer_score (block_keys 32 + block_max_compute, and block_keys 8; main's block_max_output,
plain and qk_transposed) on the spec's mesh: the checks of test_block_max_compute.py and test_block_max_output.py
(exact against torch's block max, sentinel bytes past kv_len) without the 2x2
parametrization, so they run on the resident runner's held mesh (any box, 0 model loads). Builds compute_indexer_score,
reader_indexer_score and writer_indexer_score: the op-level compile check after a rebase (P1.1, API port onto
d8954a394ca).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile ttnn/ttnn/bringup/ds41/indexer_score/tests/unit/test_held_mesh.py"
"""

import importlib.util
from pathlib import Path

import pytest

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bmc = _load("test_block_max_compute")
bmo = _load("test_block_max_output")

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)


@mesh_parametrize
@pytest.mark.parametrize("ratio", [2, 1], ids=["r2", "r1"])
def test_block_max_compute_held_mesh(mesh_device, ratio):
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("indexer_score is Blackhole-only")
    assert bmc.check_block_max_compute(mesh_device, ratio=ratio)["cases"] >= 4
    assert bmo.check_block_max_output(mesh_device, ratio=ratio)["cases"] >= 8
