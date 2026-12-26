# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Loads the arrival_inc_coarse HEAD+p1 copy of all_gather_rms_norm by file path (the real op stays untouched)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[7]
PKG_DIR = ROOT / "ttnn/ttnn/operations/all_gather_rms_norm/perf_experiments/arrival_inc_coarse/agrms_head_p1"


def load():
    name = "agrms_head_p1"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, PKG_DIR / "__init__.py", submodule_search_locations=[str(PKG_DIR)]
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod
