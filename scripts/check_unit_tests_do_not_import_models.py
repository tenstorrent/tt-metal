#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject models.demos and models.tt_transformers imports under tests/ttnn/unit_tests.

Integration tests may import those packages. A unit test that needs a model config inlines it.

With filenames, only those files are checked.
With no filenames, or when this script, the shared loader, or scripts/check_ttnn_test_imports.py
is among them, every unit test is scanned.
"""

import sys
from pathlib import Path

from python_imports import SCRIPT as _SHARED_LOADER
from python_imports import iter_static_imports, parse_failure, parse_python, read_python_bytes

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = Path(__file__).resolve()
_RUNNER = (_REPO_ROOT / "scripts" / "check_ttnn_test_imports.py").resolve()
_UNIT_TESTS = _REPO_ROOT / "tests" / "ttnn" / "unit_tests"
_FORBIDDEN = ("models.demos", "models.tt_transformers")
HEADER = "tests/ttnn/unit_tests/ must not import models.demos or models.tt_transformers:"
CLEAN_GIVEN = "No models.demos or models.tt_transformers imports found in the given files."
CLEAN_TREE = "No models.demos or models.tt_transformers imports found under tests/ttnn/unit_tests/."


def _forbidden_import(imp):
    # level 0 only: a relative import names a sibling, not the top-level models package.
    if imp.level != 0:
        return None
    if imp.module is None:
        for alias in imp.names:
            if _is_forbidden(alias.name):
                return f"import {alias.name}"
        return None
    if imp.module and _is_forbidden(imp.module):
        return f"from {imp.module} import ..."
    return None


def _is_forbidden(name):
    return any(name == root or name.startswith(root + ".") for root in _FORBIDDEN)


def violations_in_tree(tree):
    found = []
    for imp in iter_static_imports(tree):
        statement = _forbidden_import(imp)
        if statement:
            found.append((imp.lineno, statement))
    return found


def violations_in(path):
    path = path.resolve()
    rel = path.relative_to(_REPO_ROOT)
    try:
        tree = parse_python(read_python_bytes(path), path)
    except SyntaxError as exc:
        return [parse_failure(rel, exc)]
    return [f"{rel}:{lineno}: {statement}" for lineno, statement in violations_in_tree(tree)]


def _repo_path(arg):
    path = Path(arg)
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path


def _requests_full_audit(argv):
    triggers = {_SCRIPT, _SHARED_LOADER, _RUNNER}
    for arg in argv:
        try:
            if _repo_path(arg).resolve() in triggers:
                return True
        except OSError:
            continue
    return False


def _scoped_argv(argv):
    # No paths, or a checker path, selects the whole tree.
    if not argv or _requests_full_audit(argv):
        return []
    return argv


def checks_whole_tree(argv):
    return not _scoped_argv(argv)


def paths_to_check(argv):
    argv = _scoped_argv(argv)
    if not argv:
        return sorted(_UNIT_TESTS.rglob("*.py"))
    selected = []
    for arg in argv:
        path = _repo_path(arg)
        try:
            path.resolve().relative_to(_UNIT_TESTS.resolve())
        except (ValueError, OSError):
            continue
        if path.is_file() and path.suffix == ".py":
            selected.append(path)
    return selected


def main(argv):
    violations = []
    for path in paths_to_check(argv):
        violations.extend(violations_in(path))
    if violations:
        print(HEADER)
        for violation in violations:
            print(violation)
        return 1
    print(CLEAN_TREE if checks_whole_tree(argv) else CLEAN_GIVEN)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
