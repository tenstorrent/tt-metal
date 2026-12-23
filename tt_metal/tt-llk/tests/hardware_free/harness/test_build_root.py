# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Where a session builds, and which of its artefacts another session can reuse.

The shared objects are skipped when their done marker exists, so two sessions must
only share a shared directory when they would build the same objects into it.
"""

from __future__ import annotations

import os
import stat

import pytest
from helpers.chip_architecture import ChipArchitecture
from helpers.test_config import PRIVATE_DIR_MODE, TestConfig


@pytest.fixture
def session_paths(monkeypatch, tmp_path):
    """``setup_paths`` assigns class attributes only: put the session's own back afterwards, removing any
    it sets for the first time, and keep its build root under *tmp_path*."""
    for name in {*vars(TestConfig), *TestConfig.__annotations__}:
        if name.isupper():
            monkeypatch.setattr(
                TestConfig, name, getattr(TestConfig, name, None), raising=False
            )
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path))


def test_each_architecture_has_its_own_shared_dir(session_paths, tmp_path):
    """A Wormhole and a Blackhole session on one build root must not reuse each other's firmware."""
    shared = {}
    for arch in (ChipArchitecture.WORMHOLE, ChipArchitecture.BLACKHOLE):
        TestConfig.CHIP_ARCH = arch
        TestConfig.setup_paths(tmp_path)
        shared[arch] = (TestConfig.SHARED_DIR, TestConfig.PROFILER_SHARED_DIR)

    wormhole, blackhole = shared.values()
    assert not set(wormhole) & set(blackhole)


@pytest.fixture
def default_root(monkeypatch, tmp_path):
    """The default build root, outside CI and outside a hardware-free session, under *tmp_path*."""
    for name in ("RUNNER_TEMP", "LLK_HARDWARE_FREE", "TT_METAL_ENABLE_GATHERING"):
        monkeypatch.delenv(name, raising=False)
    root = tmp_path / TestConfig.DEFAULT_ARTEFACTS_PATH.name
    monkeypatch.setattr(TestConfig, "DEFAULT_ARTEFACTS_PATH", root)
    return root


def test_the_default_root_is_per_user():
    assert TestConfig.DEFAULT_ARTEFACTS_PATH.name == f"tt-llk-build-{os.getuid()}"


def test_the_default_root_is_private(default_root):
    assert TestConfig.resolve_artefacts_path() == default_root
    assert stat.S_IMODE(default_root.stat().st_mode) == PRIVATE_DIR_MODE


def test_the_default_root_is_private_after_setup_mode_removes_it(
    session_paths, default_root, tmp_path, monkeypatch
):
    """setup_mode removes the build root; create_build_directories must make it private again."""
    monkeypatch.setattr(TestConfig, "_BUILD_DIRS_CREATED", False)
    monkeypatch.setattr(TestConfig, "_PENDING_WORKER_INDEX", None)
    TestConfig.setup_paths(tmp_path)
    TestConfig.setup_mode("master", compile_consumer=False, compile_producer=False)
    assert not default_root.exists()

    umask = os.umask(0o022)
    try:
        TestConfig.create_build_directories()
    finally:
        os.umask(umask)

    assert stat.S_IMODE(default_root.stat().st_mode) == PRIVATE_DIR_MODE


def test_an_open_default_root_is_made_private(default_root):
    default_root.mkdir(mode=0o777)
    default_root.chmod(0o777)

    TestConfig.resolve_artefacts_path()

    assert stat.S_IMODE(default_root.stat().st_mode) == PRIVATE_DIR_MODE


def test_a_default_root_owned_by_another_user_is_refused(default_root, monkeypatch):
    default_root.mkdir()
    uid = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: uid + 1)

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        RuntimeError, match="not a directory owned by this user"
    ):
        TestConfig.resolve_artefacts_path()


@pytest.mark.parametrize("target", ["directory", "dangling", "file"])
def test_a_default_root_that_is_not_a_directory_is_refused(
    default_root, tmp_path, target
):
    elsewhere = tmp_path / "elsewhere"
    if target == "directory":
        elsewhere.mkdir()
    if target == "file":
        default_root.touch()
    else:
        default_root.symlink_to(elsewhere)

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        RuntimeError, match="not a directory owned by this user"
    ):
        TestConfig.resolve_artefacts_path()
