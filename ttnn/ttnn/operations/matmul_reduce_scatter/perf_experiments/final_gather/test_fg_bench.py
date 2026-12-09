# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""final_gather bench: runs LOOSE_CASES (FG_CASES, default "0,16") on base_op and cand_op back to back, golden-checked,
FG_ITERS calls each (the profiler reads after each variant). Zones are summarized by wt_zones.py."""
import os
import sys
from pathlib import Path

import pytest
import ttnn

sys.path.insert(0, str(Path(__file__).parent))
import wt_ops  # noqa: E402

from eval.golden_tests.matmul_reduce_scatter.feature_spec import LOOSE_CASES  # noqa: E402
from eval.golden_tests.matmul_reduce_scatter.helpers import prepare_matmul_reduce_scatter  # noqa: E402

CASES = [int(i) for i in os.environ.get("FG_CASES", "0").split(",")]
VARIANTS = os.environ.get("FG_VARIANTS", "zone_op,abl_nowrite").split(",")
ITERS = int(os.environ.get("FG_ITERS", "2"))
FAB = LOOSE_CASES[0]["extras"]["fabric_config"]
SHAPE = LOOSE_CASES[0]["extras"]["mesh_shape"]


@pytest.mark.parametrize("mesh_shape,fabric_config", [(SHAPE, FAB)])
def test_fg(mesh_shape, fabric_config, mesh_device):
    for ci in CASES:
        case = LOOSE_CASES[ci]
        axes = {k: v for k, v in case.items() if k not in ("inputs", "extras")}
        for v in VARIANTS:
            mod = wt_ops.load("zone_op")
            mod.matmul_reduce_scatter_program_descriptor.FG_NOWRITE = v == "abl_nowrite"
            op = mod.matmul_reduce_scatter
            call, check = prepare_matmul_reduce_scatter(
                case["inputs"], mesh_device=mesh_device, extras=case["extras"], op=op, **axes
            )
            out = None
            for _ in range(ITERS):
                out = call()
            ttnn.synchronize_device(mesh_device)
            if v.startswith("abl_"):  # ablation: wrong output by design, evidence only
                print(f"FG_RUN case={ci} variant={v} iters={ITERS} (ablation, unchecked)", flush=True)
            else:
                check(out)
                print(f"FG_RUN case={ci} variant={v} iters={ITERS} PASS", flush=True)
            if hasattr(ttnn, "ReadDeviceProfiler"):
                ttnn.ReadDeviceProfiler(mesh_device)
