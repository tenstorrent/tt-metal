# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Op counts on the 32-chip simulator: the hardware-free proxy metric of the benchmark (bench.py --count-ops).

A pytest wrapper so that sim/run_sim.sh can stage the simulator and run it:

  bash models/demos/qwen38_flash_next/sim/run_sim.sh \
      models/demos/qwen38_flash_next/perf/test_sim_op_count.py

Seeded random weights with all 512 experts (the MoE issues ops per local expert, so fewer experts would change the
count), layers 0-2 (GDN, GDN + PLE, GDN): the attention layers need SDPA, which the simulator does not run, so
their per-layer count comes from a hardware --count-ops run and the full-model extrapolation is marked incomplete
until then. Env: QWEN38_OP_COUNT_ISL (default 128), QWEN38_OP_COUNT_OUT (default generated/qwen38_bench/sim_op_count).
"""

import os
from pathlib import Path

import pytest

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR


@pytest.mark.timeout(4 * 5400)
@pytest.mark.skipif(not ON_SIMULATOR, reason="simulator op counts: run through sim/run_sim.sh")
def test_sim_op_count():
    from models.demos.qwen38_flash_next.perf import bench

    root = Path(__file__).resolve().parents[4]
    out = os.environ.get("QWEN38_OP_COUNT_OUT", str(root / "generated/qwen38_bench/sim_op_count"))
    bench.main(
        [
            "--count-ops",
            "--random-weights",
            "--n-layers",
            "3",
            "--isl",
            os.environ.get("QWEN38_OP_COUNT_ISL", "128"),
            "--label",
            "sim_op_count",
            "--out",
            out,
        ]
    )
    assert (Path(out) / "op_counts.json").exists()
