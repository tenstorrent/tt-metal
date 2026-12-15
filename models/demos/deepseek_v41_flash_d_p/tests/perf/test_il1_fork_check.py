# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""IL.1: the indexer_score fork's held-mesh checks of qk_transposed / qk_lofi
(ttnn/ttnn/bringup/ds41/indexer_score/tests/unit/test_qk_transposed.py: check_qk_transposed, the refusals) and of the
default path (test_block_max_compute.py: check_block_max_compute, and main's block maxima, test_block_max_output.py:
check_block_max_output; scores and block maxes exact) as a model test file,
so the resident runner can run them on its held mesh (0 model loads; the runner shares only model test files).

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_il1_fork_check.py"
"""

import importlib.util
from pathlib import Path

import pytest

import ttnn
from models.demos.common.bringup.testing.harness import mesh_parametrize

_REPO = Path(__file__).resolve().parents[5]
_UNIT = _REPO / "ttnn/ttnn/bringup/ds41/indexer_score/tests/unit"


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, _UNIT / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qkt = _load("test_qk_transposed")
bmc = _load("test_block_max_compute")
bmo = _load("test_block_max_output")

BATCH_SHARED = True  # (a mesh-only op test: the resident runner's held mesh)


@mesh_parametrize
@pytest.mark.parametrize("ratio, sq, qc", [(2, 128, 128), (2, 64, 32), (1, 64, 64)], ids=["r2q128", "r2q32", "r1q64"])
def test_il1_qk_transposed(mesh_device, ratio, sq, qc):
    if mesh_device is None:
        pytest.skip("device test")
    if not ttnn.device.is_blackhole():
        pytest.skip("indexer_score is Blackhole-only")
    st = qkt.check_qk_transposed(mesh_device, ratio=ratio, sq=sq, qc=qc)
    print(f"IL1T r{ratio} sq{sq} qc{qc}: {st}", flush=True)
    assert st["cases"] >= 4


@mesh_parametrize
def test_il1_qk_transposed_refusals(mesh_device, expect_error):
    if mesh_device is None:
        pytest.skip("device test")
    qkt.check_qk_transposed_refusals(mesh_device, expect_error)


@mesh_parametrize
@pytest.mark.parametrize("ratio", [2, 1], ids=["r2", "r1"])
def test_il1_default_path(mesh_device, ratio):
    if mesh_device is None:
        pytest.skip("device test")
    assert bmc.check_block_max_compute(mesh_device, ratio=ratio)["cases"] >= 4
    assert bmo.check_block_max_output(mesh_device, ratio=ratio)["cases"] >= 8  # main's block maxima (IX.4)
