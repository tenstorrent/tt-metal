# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

# An example that needs special hardware either runs, or exits 77 with one line saying what it needs.
# No CI job runs this file yet (the T3K job runs the binaries directly); run it by hand after building with
# --build-programming-examples.

import os
import subprocess
from pathlib import Path

import pytest

TT_METAL_HOME = Path(os.environ.get("TT_METAL_HOME", Path(__file__).resolve().parents[3]))
SKIP_EXIT_CODE = 77


@pytest.mark.timeout(600)
@pytest.mark.parametrize(
    "example",
    [
        "distributed/distributed_program_dispatch",
        "distributed/distributed_buffer_rw",
        "distributed/distributed_eltwise_add",
        "distributed/distributed_trace_and_events",
    ],
)
def test_example_runs_or_skips(example):
    binary = TT_METAL_HOME / "build" / "programming_examples" / example
    assert binary.exists(), f"{binary} is not built (build with --build-programming-examples)"

    result = subprocess.run([str(binary)], cwd=TT_METAL_HOME, capture_output=True, text=True, timeout=600)
    if result.returncode == SKIP_EXIT_CODE:
        reasons = [line for line in result.stdout.splitlines() if line.startswith("This example needs")]
        assert len(reasons) == 1, result.stdout
        pytest.skip(reasons[0])
    assert result.returncode == 0, f"exit code {result.returncode}\n{result.stdout}\n{result.stderr}"
