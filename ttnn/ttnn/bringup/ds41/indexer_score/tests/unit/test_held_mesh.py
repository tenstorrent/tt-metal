# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""ttnn.bringup.ds41.ring_indexer_score (block_keys 32 + block_max_compute, and block_keys 8) on the spec's mesh: the
checks of test_block_max_compute.py (exact against torch's block max, sentinel bytes past kv_len) without the 2x2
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

_spec = importlib.util.spec_from_file_location("block_max_compute", Path(__file__).parent / "test_block_max_compute.py")
bmc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bmc)

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)


@mesh_parametrize
@pytest.mark.parametrize("ratio", [2, 1], ids=["r2", "r1"])
def test_block_max_compute_held_mesh(mesh_device, ratio):
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("indexer_score is Blackhole-only")
    assert bmc.check_block_max_compute(mesh_device, ratio=ratio)["cases"] >= 4
