# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""P1.5d: ttnn.bringup.high_bw_all_gather after its re-sync to main d8954a394ca (#66143), at the model's shapes, on the
held mesh (BATCH_SHARED: 0 model loads).

The model's call (tt/history_gather.prefetch_gather_range, PACKED_LONG_HIDE=on): ROW_MAJOR uint8 records of 320 B,
the whole mesh (cluster_axis None), one ~1M history item = 16,256 rows a chip, gathered in pieces [a, b) with
gathered_dim_start, on the gather sub-device's column. Every chip's output against torch (exact: a data move), 3
repeats each exact (so bit-identical to each other and to the pre-sync fork, which matched torch too); the default
(no start) against the stock op (main's program) byte for byte. Smallest shape first.

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \\
        --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_hbag_resync.py"
"""

import importlib.util
from pathlib import Path

import pytest

from models.demos.common.bringup.testing.harness import mesh_parametrize

BATCH_SHARED = True
BATCH_LAYERS = "executed"

_F = Path(__file__).resolve().parents[4] / "ttnn/ttnn/bringup/high_bw_all_gather_ttnn/tests/unit/test_range_gather.py"
_spec = importlib.util.spec_from_file_location("p15d_test_range_gather", _F)
_rg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rg)


@mesh_parametrize(timeout_s=900)
def test_hbag_resync(mesh_device):
    if mesh_device is None:
        pytest.skip("device test")
    import ttnn

    mesh = mesh_device
    sp, tp = tuple(mesh.shape)
    if sp * tp < 2:
        pytest.skip("a gather needs two chips")
    # (rows a chip, pieces): smallest first; the last is one ~1M history item in the PB.6L split (~half, quarter, rest)
    cases = [
        (2048, [(0, 700), (700, 1500), (1500, 2048)]),
        (16256, [(0, 8128), (8128, 12192), (12192, 16256)]),
    ]
    fails = []
    try:
        from models.demos.deepseek_v41_flash_d_p.tt import cores
        from models.demos.deepseek_v41_flash_d_p.tt.gather_hide import Split

        cores.init_caps(mesh)
        split = Split.of(mesh)
    except Exception as e:  # noqa: BLE001
        split = None
        print(f"[hbag_resync] no gather sub-device: {e}")
    for R, ranges in cases:
        for rep in range(3):
            # whole grid
            bad = _rg._case(mesh, None, R, 320, ranges, ttnn.uint8, seed=R)
            print(f"[hbag_resync] R {R} ranges {ranges} repeat {rep} (whole grid): bad chips {bad[:4]}")
            if bad:
                fails.append((R, rep, "grid", bad[:4]))
            if split is not None:
                mesh.load_sub_device_manager(split.mgr)
                try:
                    bad = _rg._case(mesh, None, R, 320, ranges, ttnn.uint8, split.sub, seed=R)
                finally:
                    mesh.clear_loaded_sub_device_manager()
                print(f"[hbag_resync] R {R} ranges {ranges} repeat {rep} (gather column): bad chips {bad[:4]}")
                if bad:
                    fails.append((R, rep, "column", bad[:4]))
    assert not fails, fails
