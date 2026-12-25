# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The SFPI toolchain is installed apart from the harness (``helpers/toolchain.py``).

Where it is looked for, which release it is, and what happens when that is not
the release ``LLK_HOME`` pins. Host-only: the toolchains are stand-ins, a script
for a compiler that prints a banner.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from helpers import test_config, toolchain
from helpers.test_config import BuildMode, TestConfig

LLK_ROOT = Path(__file__).resolve().parents[3]
MINIMUM = ".".join(map(str, toolchain.MIN_SFPI_VERSION))
NEWER = f"{toolchain.MIN_SFPI_VERSION[0] + 1}.0.0"
OLDER = f"{toolchain.MIN_SFPI_VERSION[0] - 1}.99.0"
# A trial build of NEWER, as SFPI names one it built from a release.
TRIAL = f"{NEWER}-commute"
# A trial built from no release, which names none: nothing orders it, and only its name tells it apart.
UNNUMBERED = "replay-69849"


def _sfpi(root: Path, version: str = NEWER, mark: str = "tenstorrent/sfpi:") -> Path:
    """A stand-in SFPI install at ``root`` whose compiler reports ``version``."""
    compiler = root / "compiler/bin/riscv-tt-elf-g++"
    compiler.parent.mkdir(parents=True)
    compiler.write_text(
        f"#!/bin/sh\necho 'riscv-tt-elf-g++ ({mark}{version}) 15.1.0'\n"
    )
    compiler.chmod(0o755)
    return root


def _llk_home(root: Path, pinned: str | None = None, base: str = "") -> Path:
    """A tree whose ``tests/sfpi-version`` pins ``pinned``, built from release ``base``."""
    (root / "tests").mkdir(parents=True)
    if pinned:
        (root / "tests/sfpi-version").write_text(
            f"# sfpi trial {pinned}\nsfpi_version='{pinned}'\nsfpi_base='{base}'\n"
        )
    return root


@pytest.fixture(autouse=True)
def warnings(monkeypatch, tmp_path) -> list[str]:
    """The warnings of a test, which sees no toolchain or variable of this machine."""
    monkeypatch.delenv(toolchain.SFPI_ROOT_ENV, raising=False)
    monkeypatch.delenv(toolchain.SFPI_STRICT_ENV, raising=False)
    monkeypatch.setattr(toolchain, "SYSTEM_SFPI_ROOT", tmp_path / "no-system-sfpi")
    messages = []

    class Recorder:
        @staticmethod
        def warning(message, *arguments):
            messages.append(message.format(*arguments))

    monkeypatch.setattr(toolchain, "logger", Recorder)
    return messages


def test_where_the_toolchain_is_taken_from(monkeypatch, tmp_path):
    """The system install, before it the one in ``LLK_HOME``, before both the named one."""
    llk_home = _llk_home(tmp_path / "llk")
    system = _sfpi(tmp_path / "system")
    monkeypatch.setattr(toolchain, "SYSTEM_SFPI_ROOT", system)
    assert toolchain.find_sfpi_root(llk_home) == system

    in_tree = _sfpi(llk_home / "tests/sfpi")
    assert toolchain.find_sfpi_root(llk_home) == in_tree

    # Relative, and made absolute: the compile runs in $LLK_HOME/tests.
    _sfpi(tmp_path / "named")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(toolchain.SFPI_ROOT_ENV, "named")
    assert toolchain.find_sfpi_root(llk_home) == tmp_path / "named"


def test_a_named_toolchain_that_is_missing_is_not_replaced(monkeypatch, tmp_path):
    """A wrong ``LLK_SFPI_ROOT`` must fail, not quietly build with the in-tree toolchain."""
    llk_home = _llk_home(tmp_path / "llk")
    _sfpi(llk_home / "tests/sfpi")
    monkeypatch.setenv(toolchain.SFPI_ROOT_ENV, str(tmp_path / "typo"))

    assert toolchain.find_sfpi_root(llk_home) is None
    assert toolchain.session_sfpi_root(llk_home) == tmp_path / "typo"
    assert str(tmp_path / "typo") in toolchain.missing_sfpi_message(llk_home)


@pytest.mark.parametrize(
    "version, name, release",
    [
        ("7.95.0[1101]", "7.95.0", (7, 95, 0)),
        ("7.95.0", "7.95.0", (7, 95, 0)),
        # A trial is named for the release it was built from, and is ordered by it.
        ("7.95.0-replay-69849[1101]", "7.95.0-replay-69849", (7, 95, 0)),
        # A trial of no release: its name is all there is to go on.
        (f"{UNNUMBERED}[1101]", UNNUMBERED, None),
    ],
)
def test_the_build_is_asked_of_the_compiler(tmp_path, version, name, release):
    found = toolchain.installed_sfpi_version(_sfpi(tmp_path, version))

    assert (str(found), found.name, found.release) == (version, name, release)


def test_a_compiler_that_is_not_sfpi_is_named(tmp_path):
    """A RuntimeError, which the plugin turns into a usage error, not a traceback."""
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        RuntimeError, match="is not an SFPI compiler"
    ):
        toolchain.installed_sfpi_version(_sfpi(tmp_path, mark="GCC "))


@pytest.mark.parametrize(
    "version, pinned, strict, warned, refused",
    [
        (MINIMUM, None, False, 0, None),
        (f"{NEWER}[5]", NEWER, False, 0, None),
        # Reported, not refused: a toolchain newer than the pin is why it is installed separately.
        (NEWER, MINIMUM, False, 1, None),
        (NEWER, MINIMUM, True, 0, "not the build LLK_HOME pins"),
        # A trial is a build like any other: the pinned one passes, another is drift.
        (f"{TRIAL}[1174]", TRIAL, False, 0, None),
        (f"{TRIAL}[1174]", TRIAL, True, 0, None),
        (f"{TRIAL}[1174]", NEWER, False, 1, None),
        (f"{UNNUMBERED}[1174]", UNNUMBERED, True, 0, None),
        (f"{UNNUMBERED}[1174]", TRIAL, False, 1, None),
        # An rc is the release it is named for, which is enough to pass the minimum.
        (f"{NEWER}-rc1[7]", NEWER, True, 0, "not the build LLK_HOME pins"),
        # Strict passes only what is shown to be the pinned build.
        (f"{NEWER}[5]", NEWER, True, 0, None),
        (NEWER, None, True, 0, "no readable pin"),
        (NEWER, "trial", True, 0, "not the build LLK_HOME pins"),
        (OLDER, None, False, 0, "older than"),
        # The release a trial was built from orders it, so an old one is refused as well.
        (f"{OLDER}-commute", None, False, 0, "older than"),
    ],
)
def test_what_the_harness_requires_of_a_build(
    monkeypatch, tmp_path, warnings, version, pinned, strict, warned, refused
):
    root = _sfpi(tmp_path / "sfpi", version)
    llk_home = _llk_home(tmp_path / "llk", pinned)
    if strict:
        monkeypatch.setenv(toolchain.SFPI_STRICT_ENV, "1")

    if refused:
        with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
            RuntimeError, match=refused
        ):
            toolchain.check_sfpi(root, llk_home)
    else:
        toolchain.check_sfpi(root, llk_home)
    assert len(warnings) == warned


@pytest.mark.parametrize(
    "pinned, base, release",
    [
        ("8.7.0", "", (8, 7, 0)),
        # A trial: sfpi_base carries the release, whether or not the name repeats it.
        ("8.7.0-commute", "8.7.0", (8, 7, 0)),
        (UNNUMBERED, "8.7.0", (8, 7, 0)),
        (UNNUMBERED, "", None),
    ],
)
def test_the_pinned_build_is_read_from_sfpi_version(tmp_path, pinned, base, release):
    """``sfpi-version`` names the build and the release it was built from; a banner need not."""
    pin = toolchain.pinned_sfpi_build(_llk_home(tmp_path, pinned, base))

    assert (pin.name, pin.release) == (pinned, release)


def test_a_tree_that_pins_nothing_readable_has_no_pin(tmp_path):
    """Missing, or a file that names no build: a pin nothing can be checked against."""
    assert toolchain.pinned_sfpi_build(_llk_home(tmp_path / "bare")) is None

    tree = _llk_home(tmp_path / "unreadable", "8.7.0")
    (tree / "tests/sfpi-version").write_text("# sfpi release 8.7.0\n")
    assert toolchain.pinned_sfpi_build(tree) is None


def test_this_tree_pins_a_build_the_harness_accepts():
    """The harness's minimum must never overtake the release its own tree builds with.

    A tree may pin a trial toolchain, which is ordered by the release it was built from, or by
    nothing at all when it names none; only a release this reads can be checked.
    """
    pinned = toolchain.pinned_sfpi_build(LLK_ROOT)

    assert pinned is not None, "this tree's tests/sfpi-version names no sfpi_version"
    assert pinned.release is None or pinned.release >= toolchain.MIN_SFPI_VERSION


@pytest.fixture
def session(monkeypatch, tmp_path) -> Path:
    """``TestConfig`` as a producer session with ``LLK_HOME`` at ``tmp_path/llk`` and a toolchain in it."""
    llk_home = _llk_home(tmp_path / "llk", pinned=NEWER)
    root = _sfpi(llk_home / "tests/sfpi")
    (tmp_path / "artefacts").mkdir()
    for name, value in {
        "LLK_ROOT": llk_home,
        "SFPI_ROOT": root,
        "GXX": str(root / "compiler/bin/riscv-tt-elf-g++"),
        "ARTEFACTS_DIR": tmp_path / "artefacts",
        "BUILD_MODE": BuildMode.PRODUCE,
    }.items():
        monkeypatch.setattr(TestConfig, name, value, raising=False)
    return tmp_path


def test_the_include_flag_follows_the_toolchain(session, monkeypatch):
    """Relative for the in-tree toolchain, which is also how every variant id spells it."""
    assert TestConfig.sfpi_include_flag() == "-Isfpi/include"

    monkeypatch.setattr(TestConfig, "SFPI_ROOT", session / "elsewhere")
    assert TestConfig.sfpi_include_flag() == f"-I{session}/elsewhere/include"


def test_the_variant_id_does_not_follow_the_toolchain(session, monkeypatch):
    """A consumer with another toolchain root, or none, must find the ELFs a producer built."""

    def variant_id() -> str:
        monkeypatch.setattr(
            TestConfig, "INCLUDES", [TestConfig.sfpi_include_flag(), "-I../common"]
        )
        configuration = TestConfig(
            "sources/eltwise_unary_datacopy_test.cpp", skip_build_header=True
        )
        configuration.generate_variant_hash()
        return configuration.variant_id

    in_tree = variant_id()
    monkeypatch.setattr(TestConfig, "SFPI_ROOT", session / "elsewhere")
    assert variant_id() == in_tree


def test_a_hash_only_session_keeps_the_stamp_of_the_producer(session, monkeypatch):
    """--check-variant-collapse keeps the ELFs it inspects, so it must not restamp them."""
    stamp = session / "artefacts/sfpi.version"
    stamp.write_text("the producer's\n")
    monkeypatch.setattr(TestConfig, "HASH_ONLY", True)

    TestConfig.check_toolchain()
    assert stamp.read_text() == "the producer's\n"


def test_a_session_without_a_toolchain_fails_only_where_it_compiles(
    session, monkeypatch
):
    """Host-only sessions never compile; they must still start."""
    monkeypatch.setattr(TestConfig, "GXX", str(session / "absent/g++"))

    TestConfig.check_toolchain()
    assert not (session / "artefacts/sfpi.version").exists()
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        RuntimeError, match="No SFPI toolchain found"
    ):
        TestConfig.require_toolchain()


@pytest.mark.parametrize("mode", [BuildMode.CONSUME, BuildMode.DEFAULT])
def test_a_session_that_may_never_compile_starts_with_a_compiler_it_cannot_use(
    session, monkeypatch, warnings, mode
):
    """A consumer and host-only tests never run the compiler; an old one is theirs to hear of, not to stop on."""
    old = _sfpi(session / "old", OLDER)
    monkeypatch.setattr(TestConfig, "SFPI_ROOT", old)
    monkeypatch.setattr(TestConfig, "GXX", str(old / "compiler/bin/riscv-tt-elf-g++"))
    monkeypatch.setattr(TestConfig, "BUILD_MODE", mode)

    TestConfig.check_toolchain()
    assert len(warnings) == 1 and "older than" in warnings[0]
    assert not (session / "artefacts/sfpi.version").exists()
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        RuntimeError, match="older than"
    ):
        TestConfig.require_toolchain()

    # A producer compiles for certain: it is stopped before it starts.
    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.PRODUCE)
    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        RuntimeError, match="older than"
    ):
        TestConfig.check_toolchain()


def test_a_consumer_reports_elfs_of_another_release(session, monkeypatch, warnings):
    """Consuming never rebuilds, so nothing else would notice ELFs left by an earlier toolchain."""
    built_with = session / "artefacts/sfpi.version"
    TestConfig.check_toolchain()
    assert built_with.read_text().strip() == NEWER

    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.CONSUME)
    TestConfig.check_toolchain()
    assert not warnings

    built_with.write_text(f"{MINIMUM}\n")
    TestConfig.check_toolchain()
    assert len(warnings) == 1 and "were built with SFPI" in warnings[0]
    # The record is the producer's; a consumer must not rewrite it to match itself.
    assert built_with.read_text().strip() == MINIMUM


def test_a_consumer_reports_elfs_of_another_harness_build(
    session, monkeypatch, warnings
):
    """Firmware sources and linker scripts are in no variant id; only this record tells two harness builds apart."""
    monkeypatch.setattr(test_config, "logger", toolchain.logger)
    # Two builds of the harness: the same names, another memory map.
    for build in ("producer", "consumer"):
        (session / build / "ld").mkdir(parents=True)
        (session / build / "ld/sections.ld").write_text(f"the {build}'s")
    monkeypatch.setattr(TestConfig, "HELPERS", session / "producer")
    built_with = session / "artefacts/harness-helpers.sha256"

    TestConfig.check_harness_build()
    recorded = built_with.read_text()
    monkeypatch.setattr(TestConfig, "BUILD_MODE", BuildMode.CONSUME)
    TestConfig.check_harness_build()
    assert not warnings

    monkeypatch.setattr(TestConfig, "HELPERS", session / "consumer")
    TestConfig.check_harness_build()
    assert len(warnings) == 1 and "built with another harness" in warnings[0]
    # The record is the producer's; a consumer must not rewrite it to match itself.
    assert built_with.read_text() == recorded


def test_installer_does_not_replace_a_directory_that_is_not_sfpi(tmp_path):
    """``--dest`` is replaced as a whole; a mistyped one must not cost somebody a directory."""
    (tmp_path / "install_sfpi.sh").symlink_to(LLK_ROOT / "tests/install_sfpi.sh")
    (tmp_path / "work").mkdir()
    (tmp_path / "work/notes.txt").write_text("keep me")

    result = subprocess.run(
        ["bash", "install_sfpi.sh", "--dest", "work"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0 and "not an SFPI install" in result.stderr
    assert (tmp_path / "work/notes.txt").read_text() == "keep me"


def test_installer_replaces_what_is_left_of_its_own_default(tmp_path):
    """``tests/sfpi`` is the installer's own: an interrupted install of it must not need deleting by hand."""
    (tmp_path / "install_sfpi.sh").symlink_to(LLK_ROOT / "tests/install_sfpi.sh")
    info = tmp_path / "sfpi-info.sh"
    # No package hash: the run ends where it would download, past the check of the destination.
    info.write_text(f'#!/bin/sh\necho "sfpi_version={NEWER} sfpi_hash="\n')
    info.chmod(0o755)
    (tmp_path / "sfpi/compiler").mkdir(parents=True)
    (tmp_path / "sfpi/compiler/half-extracted").write_text("")

    result = subprocess.run(
        ["bash", "./install_sfpi.sh"], cwd=tmp_path, capture_output=True, text=True
    )

    assert "not an SFPI install" not in result.stderr
    assert result.returncode != 0 and "is not available" in result.stderr


def test_installer_runs_from_a_checkout_path_with_a_space(tmp_path):
    """``sfpi-info.sh`` reads ``sfpi-version`` through an unquoted ``$0``, as the stand-in here does."""
    tests = tmp_path / "a checkout/tests"
    tests.mkdir(parents=True)
    (tests / "install_sfpi.sh").symlink_to(LLK_ROOT / "tests/install_sfpi.sh")
    (tests / "sfpi-version").write_text(f"sfpi_version={NEWER}\n")
    info = tests / "sfpi-info.sh"
    info.write_text(
        '#!/bin/sh\n. $(dirname $0)/sfpi-version\necho "sfpi_version=$sfpi_version sfpi_hash="\n'
    )
    info.chmod(0o755)
    # Installed already, so the run ends before anything is downloaded.
    (tests / "sfpi").mkdir()
    (tests / "sfpi/sfpi.version").write_text(f"{NEWER}\n")

    result = subprocess.run(
        ["bash", "./install_sfpi.sh"], cwd=tests, capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
    assert f"already at the correct version: {NEWER}" in result.stdout
