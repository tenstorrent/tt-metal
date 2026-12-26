# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Import the landing_order minimal (graduation) copy of all_gather_rms_norm by file path (never the real op)."""
import importlib.util
import sys
from pathlib import Path

PKG = (
    Path(__file__).resolve().parents[7]
    / "ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/landing_order/agrms_lo_min"
)


def load():
    name = "agrms_lo_min_copy"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, PKG / "__init__.py", submodule_search_locations=[str(PKG)])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
