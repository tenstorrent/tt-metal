# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A module's perf_gate_keep(params) on the perf runner (helpers/llk_pytest_plugin.py: _thin_sweep).

On the perf runner (--perf-splits) the ids a module's perf_gate_keep turns down are left out, whether or not the test is marked llk_sweep.
Without --perf-splits the hook is not consulted, and LLK_SWEEP_ALL=1 keeps every id. Each test collects a small module in a child pytest.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

PYTHON_TESTS = Path(__file__).resolve().parents[2] / "python_tests"

# run_hardware_free.sh passes --timeout=120; the child has to give up first.
TIMEOUT_SECONDS = 90

GATED = """import pytest


def perf_gate_keep(params):
    return params["x"] % 2 == 0


@pytest.mark.parametrize("x", range(6))
def test_gated(x):
    pass
"""

PERF = ("--perf-splits", "1", "--perf-group", "1")


def collected(tmp_path, *args, **env):
    (tmp_path / "test_gated.py").write_text(GATED)
    child = {k: v for k, v in os.environ.items() if not k.startswith("LLK_SWEEP")}
    child.pop("LLK_HARDWARE_FREE_RUN_ID", None)
    child.update(CHIP_ARCH="blackhole", LLK_HARDWARE_FREE="1", **env)
    with tempfile.TemporaryDirectory(prefix="llk-gate-child-") as scratch:
        child["RUNNER_TEMP"] = scratch
        try:
            out = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-c",
                    "pytest.ini",
                    "--rootdir=.",
                    "--confcutdir=.",
                    "-p",
                    "helpers.llk_pytest_plugin",
                    "-p",
                    "no:cacheprovider",
                    "--collect-only",
                    "-q",
                    str(tmp_path),
                    *args,
                ],
                cwd=PYTHON_TESTS,
                env=child,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_SECONDS,
            )
        except subprocess.TimeoutExpired as hung:
            pytest.fail(
                f"the child pytest did not finish within {TIMEOUT_SECONDS}s: {hung.stdout!r} {hung.stderr!r}"
            )
    assert out.returncode in (0, 5), out.stdout[-2000:] + out.stderr[-2000:]
    return [
        m.group(1)
        for line in out.stdout.splitlines()
        if (m := re.match(r".*::test_gated\[(\d+)\]$", line.strip()))
    ]


def test_the_perf_runner_leaves_out_the_ids_the_gate_turns_down(tmp_path):
    assert collected(tmp_path, *PERF) == ["0", "2", "4"]


def test_a_run_without_the_perf_runner_does_not_consult_the_gate(tmp_path):
    assert collected(tmp_path) == ["0", "1", "2", "3", "4", "5"]


def test_llk_sweep_all_keeps_every_id_on_the_perf_runner(tmp_path):
    assert collected(tmp_path, *PERF, LLK_SWEEP_ALL="1") == [
        "0",
        "1",
        "2",
        "3",
        "4",
        "5",
    ]
