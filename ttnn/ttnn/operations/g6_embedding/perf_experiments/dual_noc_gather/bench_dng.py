# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Runs the campaign case bench (generated/meta/g6_embedding/bench/bench_cases.py) with the op's
descriptor builder swapped for dng_descriptor (env DNG_MODE / DNG_SPLIT). Nothing in the op changes."""
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[6]
_spec = importlib.util.spec_from_file_location(
    "g6_bench_cases", ROOT / "generated/meta/g6_embedding/bench/bench_cases.py"
)
_bench = importlib.util.module_from_spec(_spec)
sys.modules["g6_bench_cases"] = _bench
_spec.loader.exec_module(_bench)

sys.path.insert(0, str(Path(__file__).parent))
import dng_descriptor  # noqa: E402

pytestmark = _bench.pytestmark


@pytest.fixture(autouse=True)
def _install_variant():
    dng_descriptor.install()
    yield


test_bench = _bench.test_bench
