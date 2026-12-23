# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The optional warm must preserve the real run and use discovery-specific timeouts. No device is opened."""

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.plugins import mock_warm_driver as driver

REPO = Path(__file__).resolve().parents[4]
pytestmark = pytest.mark.mock_warm(skip=True)


def _run(tmp_path, source, *args):
    (tmp_path / "pytest.ini").write_text("[pytest]\nmarkers =\n    mock_warm: discovery settings\n")
    test_file = tmp_path / "test_child.py"
    test_file.write_text(source)
    env = dict(os.environ)
    for key in ("TT_METAL_MOCK_CLUSTER_DESC_PATH", "TT_METAL_SIMULATOR", "TT_METAL_EMULE_MODE", "PYTEST_ADDOPTS"):
        env.pop(key, None)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            str(test_file),
            "-c",
            str(tmp_path / "pytest.ini"),
            "-p",
            "tests.plugins.mock_warm_driver",
            "-p",
            "no:cacheprovider",
            "-s",
            *args,
        ],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.parametrize("warm_timeout", [None, 7])
def test_discovery_overrides_the_real_tests_timeout(tmp_path, warm_timeout):
    ids = tmp_path / "node_ids.txt"
    ids.write_text("test_child.py::test_timeout\n")
    marker = "" if warm_timeout is None else f"@pytest.mark.mock_warm(timeout={warm_timeout})"
    _run(
        tmp_path,
        f"""import pytest
import pytest_timeout

@pytest.mark.timeout(1000, method="thread")
{marker}
def test_timeout(request):
    settings = pytest_timeout._get_item_settings(request.node)
    assert settings.timeout == {30 if warm_timeout is None else warm_timeout}
    assert settings.method == "signal"
""",
        f"--mock-warm-node-ids={ids}",
    )


def test_unusable_warm_directory_does_not_stop_the_real_tests(tmp_path):
    warm_dir = tmp_path / "occupied"
    warm_dir.write_text("a file, not a directory")
    output = _run(tmp_path, "def test_real():\n    print('REAL_TEST_RAN')\n", f"--mock-warm-dir={warm_dir}")
    assert "warm failed: FileExistsError" in output
    assert "REAL_TEST_RAN" in output


def test_warm_only_runs_no_real_test(tmp_path):
    warm_dir = tmp_path / "occupied"
    warm_dir.write_text("a file, not a directory")
    source = "def test_real():\n    print('REAL_TEST_RAN')\n"
    output = _run(tmp_path, source, f"--mock-warm-dir={warm_dir}", "--mock-warm-only")
    assert "warm failed: FileExistsError" in output
    assert "REAL_TEST_RAN" not in output


def test_capture_cannot_outwait_a_short_jobs_warm_budget(tmp_path, monkeypatch):
    options = {"mock_warm_descriptor": None, "mock_warm_timeout": None, "mock_warm_job_timeout": 3}
    config = SimpleNamespace(getoption=options.get, pluginmanager=SimpleNamespace(get_plugin=lambda name: None))

    def stalled_capture(command, **kwargs):
        assert kwargs["timeout"] == 60
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(driver.subprocess, "run", stalled_capture)
    assert driver._capture(config, tmp_path) is None


@pytest.mark.parametrize("capture_seconds", [20, 60])
def test_capture_consumes_the_discovery_budget(tmp_path, monkeypatch, capture_seconds):
    options = {"mock_warm_dir": str(tmp_path), "mock_warm_timeout": 60}
    config = SimpleNamespace(getoption=options.get, pluginmanager=SimpleNamespace(get_plugin=lambda name: None))
    session = SimpleNamespace(config=config, items=[SimpleNamespace(nodeid="test_child.py::test_real")])
    monkeypatch.setattr(driver, "_inert_reason", lambda config: None)
    clock = iter([100, 100 + capture_seconds])
    monkeypatch.setattr(driver.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(driver, "_capture", lambda config, warm_dir: "captured.yaml")
    limits = []
    monkeypatch.setattr(driver, "_run_warm", lambda config, warm_dir, ids, descriptor, limit: limits.append(limit))
    driver.pytest_collection_finish(session)
    assert limits == ([40] if capture_seconds == 20 else [])
