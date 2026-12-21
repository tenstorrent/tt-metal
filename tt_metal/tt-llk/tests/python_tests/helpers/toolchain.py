# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The SFPI toolchain a session compiles with: where it is and which build it is.

SFPI is released far more often than the harness changes, so the harness does
not carry or pin it. It takes the toolchain from ``LLK_SFPI_ROOT`` or finds it,
reads the build from the compiler and requires only ``MIN_SFPI_VERSION``. A
build other than the one ``LLK_HOME`` pins (``tests/sfpi-version``) is
reported, and is an error only with ``LLK_SFPI_STRICT=1``; so is, under that
variable, a tree with no pin to check the toolchain against.

Releases are not the only builds SFPI ships: a trial toolchain is named for the
release it was built from (``8.7.0-commute``) or for no release at all
(``replay-69849``). That name is what ``sfpi-version`` pins and what the
compiler reports, so builds are told apart by name. The release that orders a
build against the minimum is read out of its name, and for the pin out of
``sfpi_base`` when the name holds none.
"""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple, Optional

from .logger import logger

SFPI_ROOT_ENV = "LLK_SFPI_ROOT"
SFPI_STRICT_ENV = "LLK_SFPI_STRICT"

# Where the SFPI deb and rpm packages install; tt-metal's JIT falls back to it as well (jit_build/build.cpp).
SYSTEM_SFPI_ROOT = Path("/opt/tenstorrent/sfpi")

# The first release that knows every flag the harness passes: 8.1.0 rejects Quasar's
# -mcpu=tt-qsr32-vector-tensix (TestConfig.QUASAR_VECTOR_MCPU).
MIN_SFPI_VERSION = (8, 2, 0)

_COMPILER = Path("compiler") / "bin" / "riscv-tt-elf-g++"
# ``riscv-tt-elf-g++ --version`` starts ``riscv-tt-elf-g++ (tenstorrent/sfpi:8.7.0[1178]) 16.2.0``:
# the build's name, then the build number in brackets.
_BANNER_MARK = "tenstorrent/sfpi:"


def _release_of(name: str) -> Optional[tuple[int, ...]]:
    """The MAJOR.MINOR.MICRO an SFPI build's name starts with, or None when it names no release.

    A release is its own name (``8.7.0``); a trial carries the release it was built from
    (``8.7.0-commute``), or no release at all (``replay-69849``). An ``-rc`` build is the one
    name this reads generously: it is the work before its release, not after it.
    """
    numbers = name.partition("-")[0].split(".")
    if len(numbers) == 3 and all(number.isdecimal() for number in numbers):
        return tuple(int(number) for number in numbers)
    return None


class SfpiVersion(NamedTuple):
    """An SFPI build as its compiler reports it."""

    text: str  # as printed, e.g. "8.7.0-commute[1174]"
    name: str  # the build, without its build number: "8.7.0-commute", as a tree pins it
    # None for a build whose name holds no release: nothing orders it against the minimum.
    release: Optional[tuple[int, ...]]

    def __str__(self) -> str:
        return self.text


class SfpiPin(NamedTuple):
    """The SFPI build a tree pins, as its ``tests/sfpi-version`` gives it."""

    name: str  # sfpi_version, the build to install
    # The release sfpi_version names, else the one sfpi_base does: a trial's base release,
    # which the compiler's banner need not carry. None when neither names one.
    release: Optional[tuple[int, ...]]


def in_tree_sfpi_root(llk_home: Path) -> Path:
    """Where ``tests/setup_testing_env.sh`` of a tt-llk tree installs SFPI."""
    return Path(llk_home) / "tests" / "sfpi"


def candidate_sfpi_roots(llk_home: Path) -> list[Path]:
    """The roots a toolchain is looked for in, in order.

    ``LLK_SFPI_ROOT`` alone when it is set: a named toolchain that is missing
    must not be replaced by another one silently.
    """
    explicit = os.environ.get(SFPI_ROOT_ENV)
    if explicit:
        # Absolute: the compile runs in $LLK_HOME/tests, not in the directory the variable was written for.
        return [Path(explicit).expanduser().absolute()]
    return [in_tree_sfpi_root(llk_home), SYSTEM_SFPI_ROOT]


def find_sfpi_root(llk_home: Path) -> Optional[Path]:
    """The first candidate root that holds the compiler, or None."""
    for root in candidate_sfpi_roots(llk_home):
        if (root / _COMPILER).is_file():
            return root
    return None


def session_sfpi_root(llk_home: Path) -> Path:
    """The root found, else the first place looked in: a named root that is missing is not replaced."""
    return find_sfpi_root(llk_home) or candidate_sfpi_roots(llk_home)[0]


def sfpi_compiler(root: Path) -> Path:
    """The C++ compiler of the toolchain at ``root``."""
    return Path(root) / _COMPILER


def missing_sfpi_message(llk_home: Path) -> str:
    tried = "\n".join(
        f"  {root / _COMPILER}" for root in candidate_sfpi_roots(llk_home)
    )
    return (
        f"No SFPI toolchain found. Looked for:\n{tried}\n"
        f"Install the build LLK_HOME pins (tests/sfpi-version) and set {SFPI_ROOT_ENV} to its root, "
        "the directory that holds compiler/ and include/."
    )


def parse_sfpi_banner(banner: str) -> SfpiVersion:
    """The build in the first line of ``riscv-tt-elf-g++ --version``."""
    _, mark, rest = banner.partition(_BANNER_MARK)
    text, closed, _ = rest.partition(")")
    if not (mark and closed and text):
        raise ValueError(f"not an SFPI compiler banner: {banner.splitlines()[:1]}")
    name = text.partition("[")[0]
    return SfpiVersion(text=text, name=name, release=_release_of(name))


@lru_cache(maxsize=None)
def installed_sfpi_version(root: Path) -> SfpiVersion:
    """The build of the toolchain at ``root``, asked of its compiler."""
    compiler = root / _COMPILER
    try:
        banner = subprocess.run(
            ["riscv-tt-elf-g++", "--version"],
            executable=compiler,
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        # A toolchain built for another machine lands here (an x86_64 SFPI on an aarch64 host, say).
        raise RuntimeError(
            f"Cannot run the SFPI compiler {compiler}: {error}"
        ) from error
    try:
        return parse_sfpi_banner(banner)
    except ValueError as error:
        raise RuntimeError(f"{compiler} is not an SFPI compiler: {error}") from error


def pinned_sfpi_build(llk_home: Path) -> Optional[SfpiPin]:
    """The build ``LLK_HOME``'s ``tests/sfpi-version`` pins, or None when the tree has no readable pin.

    A file of shell assignments: ``sfpi_version='8.7.0-commute'`` names the build to install,
    and ``sfpi_base='8.7.0'`` the release a trial was built from, empty for a release itself.
    This file is the one place that says both; a trial's compiler reports only its name.
    """
    pin = Path(llk_home) / "tests" / "sfpi-version"
    if not pin.is_file():
        return None
    assigned = {}
    for line in pin.read_text().splitlines():
        field, is_assignment, value = line.partition("=")
        if is_assignment:
            assigned[field.strip()] = value.strip().strip("'\"")
    name = assigned.get("sfpi_version")
    if not name:
        return None
    return SfpiPin(
        name=name,
        release=_release_of(name) or _release_of(assigned.get("sfpi_base", "")),
    )


def sfpi_strict() -> bool:
    return os.environ.get(SFPI_STRICT_ENV) == "1"


def report_sfpi_drift(message: str) -> None:
    """A toolchain that is not the expected one: a warning, or an error under ``LLK_SFPI_STRICT=1``."""
    if sfpi_strict():
        raise RuntimeError(f"{message} ({SFPI_STRICT_ENV}=1 makes this an error.)")
    logger.warning("{}", message)


def usable_sfpi_version(root: Path) -> SfpiVersion:
    """The release of the toolchain at ``root``; refused when it cannot be run or is older than the minimum."""
    version = installed_sfpi_version(root)
    if version.release is not None and version.release < MIN_SFPI_VERSION:
        minimum = ".".join(str(number) for number in MIN_SFPI_VERSION)
        raise RuntimeError(
            f"SFPI {version} at {root} is older than {minimum}, the oldest release this harness builds with. "
            f"Install a newer one, or point {SFPI_ROOT_ENV} at one."
        )
    return version


def report_unusable_sfpi(error: RuntimeError) -> None:
    """A toolchain the harness cannot build with, in a session that may never compile: a warning."""
    logger.warning("{} This session fails where it first compiles.", error)


def check_sfpi(root: Path, llk_home: Path) -> SfpiVersion:
    """The toolchain at ``root`` is new enough for the harness; say so when it is not the one ``llk_home`` pins.

    Builds are compared by name, which is what both the compiler and the pin give for a release
    and for a trial alike. Under ``LLK_SFPI_STRICT=1`` only the pinned build passes, and a tree
    with no pin to check against is an error as well.
    """
    version = usable_sfpi_version(root)
    pinned = pinned_sfpi_build(llk_home)
    if pinned is None:
        # Not drift, and nothing to say without strict: a tree need not pin a build.
        if sfpi_strict():
            raise RuntimeError(
                f"LLK_HOME has no readable pin (tests/sfpi-version) to check SFPI {version} at {root} "
                f"against, and {SFPI_STRICT_ENV}=1 requires the pinned build."
            )
    elif pinned.name != version.name:
        report_sfpi_drift(
            f"SFPI {version} at {root} is not the build LLK_HOME pins ({pinned.name}, tests/sfpi-version)."
        )
    return version
