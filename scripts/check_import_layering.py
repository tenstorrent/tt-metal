#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject reverse imports between ttnn, models, and tests.

ttnn must not import models or tests. models must not import tests.
Recorded files may keep the imports they already have. A higher count fails.
"""

import ast
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FORBIDDEN = {
    "ttnn": frozenset({"models", "tests"}),
    "models": frozenset({"tests"}),
}
# Allowance for imports already in the tree. Every other file has an allowance of zero.
PINS = {
    ("ttnn/ttnn/operations/pool.py", "tests"): 5,
    ("ttnn/tutorials/basic_python/ttnn_tracer_model.py", "models"): 2,
}
_HEADER = "ttnn/ must not import models or tests, and models/ must not import tests:"


def _package(module_name):
    if not module_name:
        return None
    return module_name.split(".", 1)[0]


def _import_statement(alias):
    statement = f"import {alias.name}"
    if alias.asname:
        statement += f" as {alias.asname}"
    return statement


def _from_statement(node):
    parts = []
    for alias in node.names:
        part = alias.name
        if alias.asname:
            part += f" as {alias.asname}"
        parts.append(part)
    return f"from {node.module} import {', '.join(parts)}"


def _literal_dynamic_target(node):
    func = node.func
    if isinstance(func, ast.Name) and func.id == "__import__":
        label = "__import__"
    elif (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and func.value.id == "importlib"
    ):
        label = "importlib.import_module"
    else:
        return None
    if not node.args:
        return None
    arg = node.args[0]
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return label, arg.value
    return None


def hits_in_tree(tree, forbidden):
    forbidden = frozenset(forbidden)
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                package = _package(alias.name)
                if package in forbidden:
                    found.append((node.lineno, package, _import_statement(alias)))
        # level 0 only: a relative import names a sibling, not the top-level package.
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            package = _package(node.module)
            if package in forbidden:
                found.append((node.lineno, package, _from_statement(node)))
        elif isinstance(node, ast.Call):
            dynamic = _literal_dynamic_target(node)
            if dynamic is None:
                continue
            label, target = dynamic
            package = _package(target)
            if package in forbidden:
                found.append((node.lineno, package, f"{label}({target!r})"))
    return found


def group_hits(rel, hits):
    grouped = defaultdict(list)
    for lineno, package, statement in hits:
        grouped[(rel, package)].append((lineno, statement))
    return grouped


def messages_over_pin(grouped, pins):
    messages = []
    for rel, package in sorted(grouped):
        hits = grouped[(rel, package)]
        allowance = pins.get((rel, package), 0)
        if len(hits) <= allowance:
            continue
        messages.append(f"{rel}: {len(hits)} imports of {package}, allowance {allowance}")
        for lineno, statement in sorted(hits):
            messages.append(f"{rel}:{lineno}: {statement}")
    return messages


def _tree_name(rel):
    return rel.split("/", 1)[0]


def _rel(path):
    # absolute() so a symlink stays under the ttnn/ or models/ directory that contains it.
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path.absolute().relative_to(_REPO_ROOT).as_posix()


def _iter_paths(argv):
    if not argv:
        paths = []
        for name in _FORBIDDEN:
            paths.extend((_REPO_ROOT / name).rglob("*.py"))
        return sorted(paths)
    selected = []
    for arg in argv:
        path = Path(arg)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file() or path.suffix != ".py":
            continue
        try:
            rel = _rel(path)
        except ValueError:
            continue
        if _tree_name(rel) not in _FORBIDDEN:
            continue
        selected.append(path)
    return selected


def scan(argv):
    grouped = defaultdict(list)
    errors = []
    for path in _iter_paths(argv):
        rel = _rel(path)
        forbidden = _FORBIDDEN[_tree_name(rel)]
        try:
            parsed = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno or 0}: failed to parse ({exc.msg})")
            continue
        for key, hits in group_hits(rel, hits_in_tree(parsed, forbidden)).items():
            grouped[key].extend(hits)
    return grouped, errors


def main(argv):
    grouped, errors = scan(argv)
    violations = errors + messages_over_pin(grouped, PINS)
    if violations:
        print(_HEADER)
        for violation in violations:
            print(violation)
        return 1
    print("No cross-layer imports above the recorded pins under ttnn/ or models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
