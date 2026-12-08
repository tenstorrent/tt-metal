# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Where the harness finds the tt-llk files its own Python reads.

In a checkout they sit at fixed places relative to this package. An installed
harness (the wheel of ``tests/harness_wheel/make_wheel.py``) has no tt-llk tree
around it and carries them, in tt-llk layout, under ``tt_llk_harness/llk_home``.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path

# A file every harness has; its presence is what tells a root apart from a directory that merely exists.
_MARKER = Path("tests") / "helpers" / "include" / "counters.h"

_PYTHON_ROOT = Path(__file__).resolve().parents[1]
# helpers -> python_tests -> tests -> <tt-llk root>
_CHECKOUT_ROOT = Path(__file__).resolve().parents[3]
# tt_llk_harness is installed beside helpers.
_INSTALLED_ROOT = _PYTHON_ROOT / "tt_llk_harness" / "llk_home"

# The include directories an installed harness compiles with from its own copy, first and last in the search order.
BUNDLED_HELPERS_INCLUDE = "tests/helpers/include"
BUNDLED_TOOLS_INCLUDE = "tools/include"


def harness_files_root() -> Path:
    """The tt-llk checkout the harness runs from, or the copy its wheel carries."""
    for root in (_CHECKOUT_ROOT, _INSTALLED_ROOT):
        if (root / _MARKER).is_file():
            return root
    raise RuntimeError(
        f"Cannot find the tt-llk files the harness reads ({_MARKER}): looked in "
        f"{_CHECKOUT_ROOT} (a tt-llk checkout) and {_INSTALLED_ROOT} (an installed "
        "harness). The installation is incomplete."
    )


def harness_is_installed() -> bool:
    """Whether the harness runs from its wheel, not from a tt-llk checkout."""
    return harness_files_root() == _INSTALLED_ROOT


def build_helpers_tree(llk_home: Path) -> Path:
    """The ``tests/helpers`` tree variants are built with: ``LLK_HOME``'s from a checkout (the SFPU report
    tool runs one harness on two trees), the wheel's own copy when installed."""
    root = harness_files_root() if harness_is_installed() else Path(llk_home)
    return root / "tests" / "helpers"


@functools.cache
def _tree_digest(directory: Path) -> str:
    """One digest over the names and bytes of the files under ``directory``."""
    digest = hashlib.sha256()
    for file in sorted(p for p in directory.rglob("*") if p.is_file()):
        data = file.read_bytes()
        digest.update(
            f"{file.relative_to(directory).as_posix()}\0{len(data)}\0".encode()
        )
        digest.update(data)
    return digest.hexdigest()


def helpers_tree_digest(helpers: Path) -> str:
    """What a producer records of the harness it built with: the firmware sources, linker scripts and
    headers of its ``build_helpers_tree``, most of which no variant id covers."""
    return _tree_digest(Path(helpers))


def bundled_include_ids() -> dict[str, str]:
    """For an installed harness, each ``-I`` flag of its own headers and what a variant id hashes in its place.

    The flag carries the path of the installation, which is not a compilation input; the
    id names the directory by its place in the wheel and by its contents, so a consumer
    in another environment finds a producer's ELFs when the headers are the same.
    """
    if not harness_is_installed():
        return {}
    root = harness_files_root()
    return {
        f"-I{root / relative}": f"-I<harness>/{relative}@{_tree_digest(root / relative)}"
        for relative in (BUNDLED_HELPERS_INCLUDE, BUNDLED_TOOLS_INCLUDE)
    }
