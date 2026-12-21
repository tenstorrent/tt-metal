# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A module's LLK_SWEEP_KEEP under LLK_SWEEP_STRIDE (helpers/llk_pytest_plugin.py: _thin_sweep).

Under a stride a module-marked study keeps the ids whose hash is a multiple of n and the ids its LLK_SWEEP_KEEP names. Without a stride the
set is not consulted. Each test collects a small module in a child pytest.
"""

import os
import re
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import pytest

PYTHON_TESTS = Path(__file__).resolve().parents[2] / "python_tests"

# run_hardware_free.sh passes --timeout=120; the child has to give up first.
TIMEOUT_SECONDS = 90

KEPT = "test_study[3]"

STUDY = f"""import pytest

pytestmark = pytest.mark.llk_sweep
LLK_SWEEP_KEEP = frozenset(["{KEPT}"])


@pytest.mark.parametrize("x", range(12))
def test_study(x):
    pass
"""


def collected(tmp_path, **env):
    (tmp_path / "test_study.py").write_text(STUDY)
    child = {k: v for k, v in os.environ.items() if not k.startswith("LLK_SWEEP")}
    child.pop("LLK_HARDWARE_FREE_RUN_ID", None)
    child.update(CHIP_ARCH="blackhole", LLK_HARDWARE_FREE="1", **env)
    with tempfile.TemporaryDirectory(prefix="llk-keep-child-") as scratch:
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
        line.strip().split("::", 1)[1]
        for line in out.stdout.splitlines()
        if re.match(r".*::test_study\[\d+\]$", line.strip())
    ]


def test_a_stride_keeps_the_hashed_ids_and_the_named_ones(tmp_path):
    hashed = [
        f"test_study[{i}]"
        for i in range(12)
        if zlib.crc32(f"test_study.py::test_study[{i}]".encode()) % 3 == 0
    ]
    assert (
        KEPT not in hashed
    ), "pick another KEPT: the test needs an id only the set keeps"
    assert collected(tmp_path, LLK_SWEEP_STRIDE="3") == sorted(
        {*hashed, KEPT}, key=lambda i: int(i[11:-1])
    )


def test_a_default_run_does_not_consult_the_set(tmp_path):
    assert collected(tmp_path) == []
