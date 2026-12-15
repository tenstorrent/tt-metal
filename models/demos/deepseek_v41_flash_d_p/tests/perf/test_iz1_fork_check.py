# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IZ.1: the indexer_score fork's held-mesh check (ttnn/ttnn/bringup/ds41/indexer_score/tests/unit/
test_block_max_output.py:check_block_max_output: ring_indexer_score's scores and main's block maxima exact against
torch, the three kernels built; MW.1 removed PB.FBM's block_max_compute this checked before) as a model test file, so the resident runner can run it on its held mesh
(0 model loads; the runner shares only model test files). Run after IZ.1 added the diagnostic phase timers
(INDEXER_SCORE_ZONES, off by default) to the kernels.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_fork_check.py"
"""

import importlib.util
from pathlib import Path

import pytest

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

_REPO = Path(__file__).resolve().parents[5]
_spec = importlib.util.spec_from_file_location(
    "block_max_output", _REPO / "ttnn/ttnn/bringup/ds41/indexer_score/tests/unit/test_block_max_output.py"
)
bmo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bmo)

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)


@mesh_parametrize
@pytest.mark.parametrize("ratio", [2, 1], ids=["r2", "r1"])
def test_iz1_fork_check(mesh_device, ratio):
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("indexer_score is Blackhole-only")
    assert bmo.check_block_max_output(mesh_device, ratio=ratio)["cases"] >= 8
