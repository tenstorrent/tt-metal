# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""The operator's case bench (generated/meta/gen_typecast/bench/bench_cases.py: suite runner + reference check on
launch 1, 12 launches) with endpoint.install() applied (EP_WR / EP_RD env)."""

import importlib.util
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))
import endpoint  # noqa: E402

endpoint.install()
_root = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "gen_bench_cases", _root / "generated/meta/gen_typecast/bench/bench_cases.py"
)
_bc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bc)
test_bench = _bc.test_bench
