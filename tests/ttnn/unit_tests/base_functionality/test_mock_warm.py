# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""The mock-warm plugin (tests/plugins/mock_warm.py), run in a pytest process of its own on one failing test: on a
mock the failure is caught and the test's kernels end up in the kernel cache; without a mock the plugin is inert and a
failing test still fails. Without a mock the test opens no device: on a board the outer pytest may hold it, and the
inner one then waits out the timeout (300 s on CI)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[4]

# Each case runs pytest in a process of its own: the mock cache warm gains no kernel from it.
pytestmark = pytest.mark.mock_warm(skip=True)
N150 = REPO / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/wormhole_N150.yaml"

FAILING_TEST = """
import torch
import ttnn


def test_fails_after_an_op():
    device = ttnn.open_device(device_id=0)
    try:
        tensor = ttnn.from_torch(torch.rand(1, 1, 32, 32), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
        ttnn.exp(tensor)
    finally:
        ttnn.close_device(device)
    assert False, "a deliberately failing test"
"""

FAILING_TEST_WITHOUT_A_DEVICE = """
def test_fails():
    assert False, "a deliberately failing test"
"""


def _run(tmp_path, mock, backend=None):
    (tmp_path / "pytest.ini").write_text("[pytest]\n")
    (tmp_path / "test_failing.py").write_text(FAILING_TEST if mock else FAILING_TEST_WITHOUT_A_DEVICE)
    env = dict(os.environ, TT_METAL_CACHE=str(tmp_path / "cache"))
    for key in (
        "TT_METAL_SIMULATOR",
        "TT_METAL_EMULE_MODE",
        "TT_METAL_EMULE_SOC_DESC_PATH",
        "TT_METAL_VISIBLE_DEVICES",
        "TT_VISIBLE_DEVICES",
    ):
        env.pop(key, None)
    if mock:
        env["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = str(N150)
    else:
        env.pop("TT_METAL_MOCK_CLUSTER_DESC_PATH", None)
    if backend is not None:
        env["TT_METAL_MOCK_CLUSTER_DESC_PATH"] = str(N150)
        env[backend] = "1"
    command = [sys.executable, "-m", "pytest", str(tmp_path / "test_failing.py"), "-c", str(tmp_path / "pytest.ini")]
    command += ["-p", "tests.plugins.mock_warm", "-p", "no:cacheprovider", "-s"]
    return subprocess.run(command, cwd=REPO, env=env, capture_output=True, text=True, timeout=600)


def test_mock_warm_catches_a_failure_and_builds_its_kernels(tmp_path, monkeypatch):
    monkeypatch.setenv("TT_METAL_SIMULATOR", "/unused/simulator")
    monkeypatch.setenv("TT_METAL_EMULE_MODE", "1")
    monkeypatch.setenv("TT_METAL_EMULE_SOC_DESC_PATH", "/unused/soc.yaml")
    monkeypatch.setenv("TT_METAL_VISIBLE_DEVICES", "99")
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "99")
    result = _run(tmp_path, mock=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "1 passed" in result.stdout
    assert "caught in test bodies (NOT real outcomes): {'assertion': 1}" in result.stdout
    assert "failed 0 dropped 0 listed 0" in result.stdout
    elfs = list((tmp_path / "cache").glob("*/kernels/**/*.elf"))
    assert elfs, "no kernel binary in the cache after the warm"


def test_mock_warm_builds_the_kernels_of_a_watcher_run(tmp_path, monkeypatch):
    # The watcher changes the kernel builds, so a warm for a watcher run needs it on; there is nothing to poll on a mock.
    monkeypatch.setenv("TT_METAL_WATCHER", "1")
    result = _run(tmp_path, mock=True)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    assert "failed 0 dropped 0 listed 0" in result.stdout
    assert list((tmp_path / "cache").glob("*/kernels/**/*.elf")), "no kernel binary in the cache after the warm"


@pytest.mark.parametrize("backend", [None, "TT_METAL_SIMULATOR", "TT_METAL_EMULE_MODE"])
def test_without_a_mock_the_failing_test_still_fails(tmp_path, backend):
    result = _run(tmp_path, mock=False, backend=backend)
    assert result.returncode == 1, result.stdout[-3000:] + result.stderr[-3000:]
    assert "MOCK_WARM: inert" in result.stdout
    assert "1 failed" in result.stdout
