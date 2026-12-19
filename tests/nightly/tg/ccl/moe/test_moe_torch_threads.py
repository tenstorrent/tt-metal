# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Importing the MoE test modules must not change torch's thread count.

Pytest imports every collected module, so a module-level ``torch.set_num_threads``
changes the thread count for every other test in the process, including ones that
compute bf16 goldens on the CPU.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]

MODULES = [
    f"tests.nightly.tg.ccl.moe.{path.stem}"
    for path in sorted(HERE.glob("test_*.py"))
    if path.name != Path(__file__).name
] + ["tests.ttnn.unit_tests.operations.ccl.blackhole_CI.box.nightly.test_moe_compute_multi_card"]


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="needs more than one CPU to see a thread count change")
def test_import_keeps_torch_thread_count():
    # A fresh process, so each module is imported here and not already cached.
    script = (
        "import importlib, json, sys, torch\n"
        "start = torch.get_num_threads()\n"
        "changed = {}\n"
        "for name in sys.argv[1:]:\n"
        "    torch.set_num_threads(start)\n"
        "    importlib.import_module(name)\n"
        "    if torch.get_num_threads() != start:\n"
        "        changed[name] = [start, torch.get_num_threads()]\n"
        "print(json.dumps(changed))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, *MODULES],
        cwd=REPO_ROOT,
        env=dict(os.environ, OMP_NUM_THREADS="1"),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    changed = json.loads(result.stdout.splitlines()[-1])
    assert changed == {}, f"importing these modules changed torch's thread count (before, after): {changed}"


@pytest.fixture(scope="module")
def omp_thread_limit_2():
    # Module scope, so the limit is set before the per-test fixture in conftest.py reads it.
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("OMP_THREAD_LIMIT", "2")
        yield


@pytest.mark.skipif((os.cpu_count() or 1) < 3, reason="needs more than two CPUs")
def test_thread_count_within_omp_thread_limit(omp_thread_limit_2):
    # Asking for more threads than OMP_THREAD_LIMIT can give wrong CPU bfloat16 matmuls on some torch builds.
    assert torch.get_num_threads() == 2
