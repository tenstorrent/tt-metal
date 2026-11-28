# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""pytest plugin: run any all_gather_rms_norm test / harness against this experiment's private copy of the op
(perf_experiments/stats_handoff/op, its own kernels/), so the live op files are never edited.

    scripts/run_safe_pytest.sh -p ttnn.operations.all_gather_rms_norm.perf_experiments.stats_handoff.swap_plugin ...

The swap happens at configure time (before collection): sys.modules["ttnn.operations.all_gather_rms_norm"] is the
copy, so every `from ttnn.operations.all_gather_rms_norm import ...` binds the copy's names.
"""

import importlib
import os
import sys


def pytest_configure(config):
    if os.environ.get("AGRN_SH_LIVE") == "1":  # measure the live op (baseline in the same session)
        return
    pkg = os.environ.get("AGRN_SH_PKG", "op")  # op: the knob-gated exploration copy; rec: the recommended patch
    copy = importlib.import_module(f"ttnn.operations.all_gather_rms_norm.perf_experiments.stats_handoff.{pkg}")
    sys.modules["ttnn.operations.all_gather_rms_norm"] = copy
    import ttnn.operations as ops

    ops.all_gather_rms_norm = copy
    sys.stderr.write(f"[stats_handoff swap] using op copy at {copy.__file__}\n")
