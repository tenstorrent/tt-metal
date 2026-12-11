#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject models.demos and models.tt_transformers imports under tests/ttnn/unit_tests.

Integration tests may import those packages. A unit test that needs a model config inlines it.
"""

import ast
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_UNIT_TESTS = _REPO_ROOT / "tests" / "ttnn" / "unit_tests"
_FORBIDDEN = ("models.demos", "models.tt_transformers")


def _forbidden_import(node):
    # level 0 only: a relative import names a sibling, not the top-level models package.
    if isinstance(node, ast.Import):
        for alias in node.names:
            if _is_forbidden(alias.name):
                return f"import {alias.name}"
    elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module and _is_forbidden(node.module):
        return f"from {node.module} import ..."
    return None


def _is_forbidden(name):
    return any(name == root or name.startswith(root + ".") for root in _FORBIDDEN)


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
        return sorted(_UNIT_TESTS.rglob("*.py"))
    selected = []
    for arg in argv:
        path = Path(arg)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        try:
            path.resolve().relative_to(_UNIT_TESTS.resolve())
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
        print("tests/ttnn/unit_tests/ must not import models.demos or models.tt_transformers:")
        for violation in violations:
            print(violation)
        return 1
    print("No models.demos or models.tt_transformers imports found under tests/ttnn/unit_tests/.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
