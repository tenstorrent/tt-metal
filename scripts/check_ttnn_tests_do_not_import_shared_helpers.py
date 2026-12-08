#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject shared-helper imports from models under tests/ttnn.

Import these from tt_py_test_utils_common. The models.common and models.perf paths are shims.
"""

import ast
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TTNN_TESTS = _REPO_ROOT / "tests" / "ttnn"
# models.perf is only re-export shims. The models.common names are the helpers that moved.
_FORBIDDEN_MODULES = (
    "models.common.utility_functions",
    "models.common.device_utils",
    "models.common.tensor_utils",
    "models.perf",
)
_COMMON_HELPERS = ("utility_functions", "device_utils", "tensor_utils")


def _is_forbidden(name):
    return any(name == root or name.startswith(root + ".") for root in _FORBIDDEN_MODULES)


def _forbidden_import(node):
    # level 0 only: a relative import names a sibling, not the top-level models package.
    if isinstance(node, ast.Import):
        for alias in node.names:
            if _is_forbidden(alias.name):
                return f"import {alias.name}"
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
        if _is_forbidden(node.module):
            return f"from {node.module} import ..."
        if node.module == "models.common":
            for alias in node.names:
                if alias.name in _COMMON_HELPERS:
                    return f"from {node.module} import {alias.name}"
    return None


def violations_in(path):
    path = path.resolve()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        return [f"{path.relative_to(_REPO_ROOT)}:{exc.lineno or 0}: failed to parse ({exc.msg})"]
    found = []
    for node in ast.walk(tree):
        statement = _forbidden_import(node)
        if statement:
            found.append(f"{path.relative_to(_REPO_ROOT)}:{node.lineno}: {statement}")
    return found


def paths_to_check(argv):
    if not argv:
        return sorted(_TTNN_TESTS.rglob("*.py"))
    selected = []
    for arg in argv:
        path = Path(arg)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        try:
            path.resolve().relative_to(_TTNN_TESTS.resolve())
        except ValueError:
            continue
        if path.is_file() and path.suffix == ".py":
            selected.append(path)
    return selected


def main(argv):
    violations = []
    for path in paths_to_check(argv):
        violations.extend(violations_in(path))
    if violations:
        print("tests/ttnn/ must not import shared helpers from models.common or models.perf:")
        for violation in violations:
            print(violation)
        return 1
    print("No shared-helper models imports found under tests/ttnn/.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
