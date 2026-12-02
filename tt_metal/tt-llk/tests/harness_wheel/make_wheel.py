#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Build the wheel of the tt-llk Python test harness.

    tests/harness_wheel/make_wheel.py [--out-dir DIR] [--release [--after VERSION]]

The wheel lets an out-of-tree suite install the harness it attaches to through
``tt_llk_test_harness`` instead of putting a tt-llk checkout on ``sys.path``
(docs/tests/getting_started.md, "Installing the harness as a wheel"). It holds
the Python (``PACKAGES``, ``MODULES``), the tt-llk files that Python needs
(``LLK_HOME_FILES``) and ``tests/requirements.txt``; no LLK, kernel, test driver
or toolchain.

``--release`` names the wheel by the harness's ``VERSION`` file alone, which is
what a release publishes. Any other build is ``X.Y.Z+<commit time>.g<commit>``.

The wheel is written directly (PEP 427: a zip archive with three metadata
files), uncompressed and from the files git tracks, so building it needs only
git and the standard library and the same commit always gives the same bytes.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import subprocess
import sys
import time
import zipfile
from email.message import Message
from email.policy import compat32
from pathlib import Path, PurePosixPath
from typing import NamedTuple

LLK_ROOT = Path(__file__).resolve().parents[2]

# The published name, and the project on the index the trusted publisher is configured in.
DISTRIBUTION_NAME = "tt-llk-test-harness"
# The same name as a wheel filename and a dist-info directory spell it.
DISTRIBUTION = DISTRIBUTION_NAME.replace("-", "_")

# Python packages: directory in tt-llk -> package in the wheel.
PACKAGES = {
    "tests/python_tests/helpers": PurePosixPath("helpers"),
    "tests/python_tests/tt_llk_test_harness": PurePosixPath("tt_llk_test_harness"),
}
# Top-level modules: file in tt-llk -> module in the wheel.
MODULES = {
    "tests/python_tests/ttsim_error.py": PurePosixPath("ttsim_error.py"),
}
# tt-llk files and directories the harness needs beside its Python, kept at these same paths under LLK_HOME_PREFIX.
LLK_HOME_FILES = (
    # the firmware sources, linker scripts and headers an installed harness builds every variant with
    "tests/helpers",
    "tools/include/perf_counters",
    "tests/perf_split_costs.json",
    "tests/perf_split_costs_sol.json",
    # not a top-level package of this wheel: the ttnn wheel installs one of that name
    "tools/python/tt_llk_perf",
)
LLK_HOME_PREFIX = PurePosixPath("tt_llk_test_harness/llk_home")
REQUIREMENTS = "tests/requirements.txt"
# The long description: the project page on the index.
DESCRIPTION_FILE = "tests/harness_wheel/README.md"
# MAJOR.MINOR.PATCH; a change of it on main publishes a release.
VERSION_FILE = "tests/python_tests/tt_llk_test_harness/VERSION"
REQUIREMENTS_IN_WHEEL = PurePosixPath("tt_llk_test_harness/requirements.txt")
# Distribution -> the top-level modules the harness imports from it; test_harness_wheel.py holds it to the code.
RUNTIME_REQUIREMENTS = {
    "filelock": ("filelock",),
    "loguru": ("loguru",),
    "ml_dtypes": ("ml_dtypes",),
    "mpmath": ("mpmath",),
    "numpy": ("numpy",),
    "pandas": ("pandas",),
    "pyarrow": ("pyarrow",),
    "pytest": ("pytest",),
    # the plugin's report fixtures take its ``worker_id`` fixture
    "pytest-xdist": (),
    "pyyaml": ("yaml",),
    "torch": ("torch",),
    "tt-exalens": ("ttexalens",),
    "tt-umd": ("tt_umd",),
    "typing-extensions": ("typing_extensions",),
}

# Zip's earliest timestamp: a fixed one keeps the archive a function of its contents.
_ZIP_TIMESTAMP = (1980, 1, 1, 0, 0, 0)


def _in(directory: Path) -> dict:
    """``subprocess.run`` options for a git command, each a literal argument list, run in ``directory``."""
    # Run from a git hook, these variables point at the hook's index and work tree.
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")
    }
    return dict(cwd=directory, check=True, stdout=subprocess.PIPE, text=True, env=env)


def _files_under(source: Path) -> list[Path]:
    """The files of a directory that git tracks, sorted, as paths relative to it."""
    # -z: one NUL-terminated name per file, exactly as stored, with no quoting to undo.
    listed = subprocess.run(["git", "ls-files", "-z"], **_in(source)).stdout
    return sorted(
        Path(name) for name in listed.split("\0") if (source / name).is_file()
    )


def wheel_contents(llk_root: Path = LLK_ROOT) -> dict[PurePosixPath, Path]:
    """Path in the wheel -> file in tt-llk, for everything but the metadata."""
    contents = {REQUIREMENTS_IN_WHEEL: llk_root / REQUIREMENTS}
    trees = dict(PACKAGES)
    for source in LLK_HOME_FILES:
        if (llk_root / source).is_dir():
            trees[source] = LLK_HOME_PREFIX / source
        else:
            contents[LLK_HOME_PREFIX / source] = llk_root / source
    for source, target in trees.items():
        for relative in _files_under(llk_root / source):
            contents[target / relative] = llk_root / source / relative
    for source, module in MODULES.items():
        contents[module] = llk_root / source
    return contents


def parse_version_number(text: str) -> tuple[int, int, int]:
    """``MAJOR.MINOR.PATCH`` as three integers; anything else is refused."""
    numbers = text.strip().split(".")
    # The round trip through int leaves plain numbers only: no sign, no leading zero.
    if len(numbers) != 3 or not all(
        number.isdecimal() and str(int(number)) == number for number in numbers
    ):
        raise ValueError(f"not MAJOR.MINOR.PATCH: {text.strip()!r}")
    major, minor, patch = (int(number) for number in numbers)
    return major, minor, patch


def harness_version_number(llk_root: Path = LLK_ROOT) -> tuple[int, int, int]:
    """The harness's version, from its ``VERSION`` file: importing the harness needs its requirements installed."""
    return parse_version_number((llk_root / VERSION_FILE).read_text())


class Version(NamedTuple):
    """The wheel's version: ``X.Y.Z`` for a release, ``X.Y.Z+<commit time>.g<commit>`` for any other build."""

    number: tuple[int, int, int]  # tt_llk_test_harness/VERSION
    committed: int  # commit time, seconds since the epoch
    commit: int  # the commit's SHA-1
    dirty: bool = False  # built with uncommitted changes to tracked tt-llk files
    release: bool = False  # built to be published: named by its number alone

    @property
    def public(self) -> str:
        return ".".join(str(part) for part in self.number)

    @property
    def local(self) -> str:
        # Commit time first, so builds of one number order by it; then the first 12 hex digits of the SHA-1.
        stamp = time.strftime("%Y%m%d%H%M", time.gmtime(self.committed))
        commit = self.commit >> 4 * (40 - 12)
        return f"{stamp}.g{commit:012x}{'.dirty' if self.dirty else ''}"

    def __str__(self) -> str:
        return self.public if self.release else f"{self.public}+{self.local}"


def default_version(llk_root: Path = LLK_ROOT, release: bool = False) -> Version:
    """The version of the commit ``llk_root`` is at; ``release`` for the wheel a release publishes."""
    here = _in(llk_root)
    committed = subprocess.run(["git", "log", "-1", "--format=%ct"], **here).stdout
    commit = subprocess.run(["git", "rev-parse", "HEAD"], **here).stdout
    # Changes to tracked files under llk_root; untracked files are not in the wheel.
    changes = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no", "."], **here
    ).stdout
    if release and changes:
        raise RuntimeError(
            "A release is built from a commit; this tree has uncommitted changes."
        )
    return Version(
        number=harness_version_number(llk_root),
        committed=int(committed),
        commit=int(commit, 16),
        dirty=bool(changes),
        release=release,
    )


def _headers(fields: list[tuple[str, str]]) -> bytes:
    """A ``Name: value`` metadata file (METADATA and WHEEL are both in the email header format)."""
    message = Message(policy=compat32.clone(max_line_length=0))
    for name, value in fields:
        message[name] = value
    return message.as_bytes()


def _metadata(version: Version, llk_root: Path = LLK_ROOT) -> bytes:
    # The long description is the body of METADATA, after the headers, and it is what the index shows as the
    # project page. Appended as bytes rather than set as the message payload: that keeps it out of reach of the
    # email package's charset handling, which a non-ASCII README would otherwise run into.
    description = (llk_root / DESCRIPTION_FILE).read_bytes()
    return (
        _headers(
            [
                ("Metadata-Version", "2.1"),
                ("Name", DISTRIBUTION_NAME),
                ("Version", str(version)),
                ("Summary", "tt-llk Python test harness"),
                ("Home-page", "https://github.com/tenstorrent/tt-metal"),
                ("License", "Apache-2.0"),
                ("Requires-Python", ">=3.10"),
                ("Description-Content-Type", "text/markdown"),
                *(("Requires-Dist", name) for name in RUNTIME_REQUIREMENTS),
            ]
        )
        + description
    )


_WHEEL = _headers(
    [
        ("Wheel-Version", "1.0"),
        ("Generator", "tt-llk tests/harness_wheel/make_wheel.py"),
        ("Root-Is-Purelib", "true"),
        ("Tag", "py3-none-any"),
    ]
)


def _record(entries: dict[PurePosixPath, bytes], record: PurePosixPath) -> bytes:
    """RECORD: a CSV row of path, hash and size per file, and one without hash and size for itself."""
    out = io.StringIO()
    rows = csv.writer(out, lineterminator="\n")
    for name, data in sorted(entries.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
        rows.writerow([name, f"sha256={digest.rstrip(b'=').decode()}", len(data)])
    rows.writerow([record, "", ""])
    return out.getvalue().encode()


def build_wheel(out_dir: Path, version: Version, llk_root: Path = LLK_ROOT) -> Path:
    """Write the wheel into ``out_dir`` and return its path."""

    entries = {
        name: path.read_bytes() for name, path in wheel_contents(llk_root).items()
    }
    dist_info = PurePosixPath(f"{DISTRIBUTION}-{version}.dist-info")
    entries[dist_info / "METADATA"] = _metadata(version, llk_root)
    entries[dist_info / "WHEEL"] = _WHEEL
    entries[dist_info / "licenses" / "LICENSE"] = (llk_root / "LICENSE").read_bytes()
    entries[dist_info / "RECORD"] = _record(entries, dist_info / "RECORD")

    out_dir.mkdir(parents=True, exist_ok=True)
    wheel = out_dir / f"{DISTRIBUTION}-{version}-py3-none-any.whl"
    # Stored, not deflated: the bytes then do not depend on the zlib that built them.
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in sorted(entries.items()):
            info = zipfile.ZipInfo(str(name), date_time=_ZIP_TIMESTAMP)
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return wheel


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build the wheel of the tt-llk Python test harness."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path.cwd() / "dist",
        help="directory the wheel is written to (default: ./dist)",
    )
    parser.add_argument(
        "--release",
        action="store_true",
        help="build the wheel a release publishes: named by the VERSION file alone, from a tree without changes",
    )
    parser.add_argument(
        "--after",
        metavar="VERSION",
        type=parse_version_number,
        help="with --release: refuse to build unless the VERSION file is greater than this, the release before it",
    )
    args = parser.parse_args()
    version = default_version(release=args.release)
    if args.after is not None and not version.number > args.after:
        parser.error(
            f"version {version.public} does not come after {'.'.join(map(str, args.after))}; "
            "a release is never replaced and never goes back"
        )
    wheel = build_wheel(args.out_dir, version)
    print(wheel)
    # In a GitHub Actions step, the step's outputs.
    if "GITHUB_OUTPUT" in os.environ:
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        with open(os.environ["GITHUB_OUTPUT"], "a") as outputs:
            print(
                f"version={version}",
                f"wheel={wheel.name}",
                f"sha256={digest}",
                sep="\n",
                file=outputs,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
