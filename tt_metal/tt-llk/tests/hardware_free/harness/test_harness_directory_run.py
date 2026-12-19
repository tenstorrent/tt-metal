# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A directory run of the harness collects test_sweep_thinning.py (helpers/llk_pytest_plugin.py: pytest_ignore_collect, _is_sweep_module).

run_hardware_free.sh reaches the harness by its directory, with no LLK_SWEEP_* set, and a directory run leaves out the modules that carry the
llk_sweep mark. The check lives here, not in test_sweep_thinning.py, because a test in a file that a directory run drops does not run and
cannot fail. This file sets no mark and names no llk_sweep assignment, so it is collected whatever the detector does with the other file.
"""

import ast
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parent
PYTHON_TESTS = HARNESS.parents[1] / "python_tests"
GUARDED = "test_sweep_thinning.py"

# run_hardware_free.sh passes --timeout=120; the child has to give up first, so that its output is reported rather than lost with it.
TIMEOUT_SECONDS = 90


def test_a_directory_run_of_the_harness_collects_the_sweep_thinning_tests():
    defined = {
        node.name
        for node in ast.parse((HARNESS / GUARDED).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }
    child = {k: v for k, v in os.environ.items() if not k.startswith("LLK_SWEEP")}
    # Own artefact tree: children of tests running side by side must not wipe each other's order_records folder.
    child.pop("LLK_HARDWARE_FREE_RUN_ID", None)
    child.update(CHIP_ARCH="blackhole", LLK_HARDWARE_FREE="1")
    with tempfile.TemporaryDirectory(prefix="llk-harness-child-") as scratch:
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
                    str(HARNESS),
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
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    collected = {
        line.split("::", 1)[1].split("[", 1)[0]
        for line in out.stdout.splitlines()
        if "::" in line and line.split("::", 1)[0].endswith(GUARDED)
    }
    assert collected == defined, out.stdout[-2000:]
