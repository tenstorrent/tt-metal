# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Load the stats_chain_fast copy of all_gather_rms_norm by file path (never the real op)."""
import importlib.util
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[7]
PKG_DIR = _ROOT / "ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/stats_chain_fast/agrms_scf"


def load():
    if "agrms_scf" in sys.modules:
        return sys.modules["agrms_scf"]
    spec = importlib.util.spec_from_file_location(
        "agrms_scf", PKG_DIR / "__init__.py", submodule_search_locations=[str(PKG_DIR)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["agrms_scf"] = mod
    spec.loader.exec_module(mod)
    return mod
