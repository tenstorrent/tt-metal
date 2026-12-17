# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A module's slice test yields to its study test, so no perf configuration is timed twice in one report.

perf_pack_api.py has the study (test_perf_pack_api, marked llk_sweep) and a slice of it (test_perf_pack_api_slice) that runs without the mark.
These tests collect the module in a child pytest, as a run would select it.
"""

import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

PYTHON_TESTS = Path(__file__).resolve().parents[2] / "python_tests"
MODULE = PYTHON_TESTS / "perf_pack_api.py"
STUDY = "test_perf_pack_api"
SLICE = "test_perf_pack_api_slice"

pytestmark = pytest.mark.skipif(
    not MODULE.exists(), reason="perf_pack_api.py is absent"
)


def collect(target="perf_pack_api.py", **env):
    """The parameter part of every collected id of the module, by test name."""
    child = {k: v for k, v in os.environ.items() if not k.startswith("LLK_SWEEP")}
    # The children of tests running side by side must not share this session's artefact tree: a hardware-free session wipes its
    # order_records folder on startup, so a shared run id makes concurrent children fail with FileExistsError.
    child.pop("LLK_HARDWARE_FREE_RUN_ID", None)
    child.update(CHIP_ARCH="blackhole", LLK_HARDWARE_FREE="1", **env)
    with tempfile.TemporaryDirectory(prefix="llk-slice-child-") as scratch:
        child["RUNNER_TEMP"] = scratch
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
                target,
            ],
            cwd=PYTHON_TESTS,
            env=child,
            capture_output=True,
            text=True,
            timeout=600,
        )
    assert out.returncode in (0, 5), out.stdout[-2000:] + out.stderr[-2000:]
    ids = {STUDY: set(), SLICE: set()}
    for line in out.stdout.splitlines():
        m = re.match(r".*::(test_perf_pack_api(?:_slice)?)\[(.*)\]$", line.strip())
        if m:
            ids[m.group(1)].add(m.group(2))
    return ids


def test_a_directory_style_run_runs_the_whole_slice():
    ids = collect()
    assert len(ids[SLICE]) == 32
    assert not ids[STUDY]


def test_the_full_study_times_each_configuration_once():
    full = collect(LLK_SWEEP_ALL="1")
    slice_only = collect(f"perf_pack_api.py::{SLICE}")
    assert len(slice_only[SLICE]) == 32
    # no slice id is selected next to the study, and no configuration of the slice is lost: the study times it
    assert not full[SLICE]
    assert len(full[STUDY]) == 120
    assert slice_only[SLICE] <= full[STUDY]


def test_a_strided_run_times_no_configuration_twice():
    ids = collect(LLK_SWEEP_STRIDE="3")
    assert ids[STUDY]
    assert not ids[SLICE] & ids[STUDY]
