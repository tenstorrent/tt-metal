# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The optional warm must preserve the real run and use discovery-specific timeouts. No board is opened."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.plugins import mock_warm_driver as driver

REPO = Path(__file__).resolve().parents[4]
N150 = REPO / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/wormhole_N150.yaml"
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
        timeout=300,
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


def _warm_with(tmp_path, monkeypatch, script, limit):
    """_run_warm with a shell script in place of the warm's pytest; returns what the driver said."""
    python = tmp_path / "python"
    python.write_text(f"#!/bin/bash\n{script}\n")
    python.chmod(0o755)
    ids = tmp_path / "node_ids.txt"
    ids.write_text("test_child.py::test_real\n")
    said = []
    reporter = SimpleNamespace(write_line=said.append)
    config = SimpleNamespace(
        getoption={"mock_warm_timeout": limit}.get,
        pluginmanager=SimpleNamespace(get_plugin=lambda name: reporter),
        rootpath=tmp_path,
    )
    monkeypatch.setattr(driver.sys, "executable", str(python))
    driver._run_warm(config, tmp_path, ids, "captured.yaml", limit)
    return "\n".join(said)


def _is_running(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def test_a_crashed_warm_leaves_no_compiler_running(tmp_path, monkeypatch):
    said = _warm_with(tmp_path, monkeypatch, f"sleep 60 & echo $! > {tmp_path}/compiler; exit 139", limit=30)
    assert "ended with rc 139" in said
    pid = int((tmp_path / "compiler").read_text())
    deadline = time.monotonic() + 5
    while _is_running(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not _is_running(pid)


def test_a_slow_build_that_makes_progress_is_not_killed(tmp_path, monkeypatch):
    marker = tmp_path / "mock_warm.json.build_started"
    monkeypatch.setattr(driver, "STUCK_BUILD_S", 3)
    script = f"trap '' INT; for i in $(seq 16); do touch {marker}; sleep 0.5; done"
    said = _warm_with(tmp_path, monkeypatch, script, limit=1)
    assert "then built what it had queued" in said


def test_a_stuck_build_is_killed(tmp_path, monkeypatch):
    script = f"trap '' INT; touch {tmp_path}/mock_warm.json.build_started; sleep 60"
    monkeypatch.setattr(driver, "STUCK_BUILD_S", 3)
    said = _warm_with(tmp_path, monkeypatch, script, limit=2)
    assert "its build ended no kernel for 3 s: killed" in said


WARM_THEN_REAL = """
import os
from pathlib import Path


def test_op():
    if os.environ.get("TT_METAL_MOCK_CLUSTER_DESC_PATH"):
        import torch
        import ttnn

        device = ttnn.open_device(device_id=0)
        ttnn.exp(ttnn.from_torch(torch.rand(1, 1, 32, 32), layout=ttnn.TILE_LAYOUT, device=device))
        ttnn.close_device(device)
    else:
        print("REAL_TEST_RAN with", len(list(Path(os.environ["TT_METAL_CACHE"]).glob("*/kernels/**/*.elf"))), "elfs")
"""


def test_the_warm_fills_the_cache_before_the_real_test(tmp_path, monkeypatch):
    """Parent, warm process and real test in one run. The real half opens no device: the outer pytest may hold it."""
    descriptor = tmp_path / "n150.yaml"
    descriptor.write_text(N150.read_text())
    Path(f"{descriptor}.snapshot.yaml").write_text("format: tt-metal-mock-board-snapshot\nversion: 1\n")
    monkeypatch.setenv("TT_METAL_CACHE", str(tmp_path / "cache"))
    # The warm process starts in the root of the tests, here not the repo.
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")])))
    warm_dir = tmp_path / "warm"
    output = _run(tmp_path, WARM_THEN_REAL, f"--mock-warm-descriptor={descriptor}", f"--mock-warm-dir={warm_dir}")
    assert "warm ended with rc 0" in output, output + (warm_dir / "warm.log").read_text()[-3000:]
    report = json.loads((warm_dir / "mock_warm.json").read_text())
    assert report["caught"] == {"ran to its end": 1}
    assert report["report"]["built"] > 0 and report["report"]["failed"] == 0
    elfs = int(output.split("REAL_TEST_RAN with ")[1].split()[0])
    assert elfs > 0
    assert output.index("real run starts") < output.index("REAL_TEST_RAN")
