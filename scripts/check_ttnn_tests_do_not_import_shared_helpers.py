#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject shared-helper imports from models under tests/ttnn.

Import these from tt_py_test_utils_common. The models.common and models.perf paths are shims.
``from models import perf`` loads that same shim package.
A common alias counts only in scopes that do not bind that name.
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
        if node.module == "models":
            for alias in node.names:
                if alias.name == "perf":
                    return f"from {node.module} import {alias.name}"
        if node.module == "models.common":
            for alias in node.names:
                if alias.name in _COMMON_HELPERS:
                    return f"from {node.module} import {alias.name}"
    return None


class _Scope:
    def __init__(self, kind, parent):
        self.kind = kind
        self.parent = parent
        self.imports = set()
        self.locals = set()
        self.globals = set()
        self.nonlocals = set()


def _target_names(node):
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, (ast.Tuple, ast.List)):
        names = []
        for element in node.elts:
            names.extend(_target_names(element))
        return names
    if isinstance(node, ast.Starred):
        return _target_names(node.value)
    return []


def _attribute_name(node):
    parts = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None
    parts.reverse()
    return ".".join([current.id, *parts])


def _dotted_helper_use(node):
    if not isinstance(node, ast.Attribute):
        return None
    name = _attribute_name(node)
    if not name or not _is_forbidden(name):
        return None
    parent = _attribute_name(node.value)
    if parent and _is_forbidden(parent):
        return None
    return f"use of {name}"


def _resolves_to_common_import(scope, name):
    # A class body is not an enclosing scope for a function or comprehension.
    while scope is not None:
        if scope.kind != "module" and name in scope.globals:
            while scope.parent is not None:
                scope = scope.parent
            continue
        if name in scope.nonlocals:
            parent = scope.parent
            while parent is not None and parent.kind == "class":
                parent = parent.parent
            scope = parent
            continue
        if name in scope.imports:
            return True
        if name in scope.locals:
            return False
        parent = scope.parent
        if scope.kind in ("function", "comp"):
            while parent is not None and parent.kind == "class":
                parent = parent.parent
        scope = parent
    return False


class _ScopeCollector(ast.NodeVisitor):
    def __init__(self):
        self.scope = _Scope("module", None)
        self.attributes = []

    def _bind_local(self, name):
        if name:
            self.scope.locals.add(name)

    def _visit_arg_bits(self, node):
        args = node.args
        for default in [*args.defaults, *args.kw_defaults]:
            if default is not None:
                self.visit(default)
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None and arg.annotation is not None:
                self.visit(arg.annotation)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.returns is not None:
            self.visit(node.returns)

    def _push_function(self, node):
        self._push("function")
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                self._bind_local(arg.arg)
        for statement in node.body:
            self.visit(statement)
        self._pop()

    def _push(self, kind):
        self.scope = _Scope(kind, self.scope)

    def _pop(self):
        self.scope = self.scope.parent

    def visit_FunctionDef(self, node):
        self._bind_local(node.name)
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_arg_bits(node)
        self._push_function(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._visit_arg_bits(node)
        self._push("function")
        args = node.args
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                self._bind_local(arg.arg)
        self.visit(node.body)
        self._pop()

    def visit_ClassDef(self, node):
        self._bind_local(node.name)
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword)
        self._push("class")
        for statement in node.body:
            self.visit(statement)
        self._pop()

    def visit_Import(self, node):
        for alias in node.names:
            if alias.name == "models.common" and alias.asname:
                self.scope.imports.add(alias.asname)
            else:
                self._bind_local(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            if node.level == 0 and node.module == "models" and alias.name == "common":
                self.scope.imports.add(bound)
            else:
                self._bind_local(bound)

    def visit_Assign(self, node):
        for target in node.targets:
            for name in _target_names(target):
                self._bind_local(name)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        if isinstance(node.target, ast.Name) and (node.value is not None or self.scope.kind == "function"):
            self._bind_local(node.target.id)
        self.generic_visit(node)

    def visit_AugAssign(self, node):
        for name in _target_names(node.target):
            self._bind_local(name)
        self.generic_visit(node)

    def visit_For(self, node):
        for name in _target_names(node.target):
            self._bind_local(name)
        self.generic_visit(node)

    visit_AsyncFor = visit_For

    def visit_With(self, node):
        for item in node.items:
            if item.optional_vars is not None:
                for name in _target_names(item.optional_vars):
                    self._bind_local(name)
        self.generic_visit(node)

    visit_AsyncWith = visit_With

    def visit_ExceptHandler(self, node):
        self._bind_local(node.name)
        self.generic_visit(node)

    def visit_NamedExpr(self, node):
        scope = self.scope
        while scope.kind == "comp":
            scope = scope.parent
        for name in _target_names(node.target):
            scope.locals.add(name)
        self.generic_visit(node)

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    def _bind_pattern(self, pattern):
        if isinstance(pattern, ast.MatchAs):
            self._bind_local(pattern.name)
            if pattern.pattern is not None:
                self._bind_pattern(pattern.pattern)
        elif isinstance(pattern, ast.MatchStar):
            self._bind_local(pattern.name)
        elif isinstance(pattern, ast.MatchSequence):
            for part in pattern.patterns:
                self._bind_pattern(part)
        elif isinstance(pattern, ast.MatchOr):
            for part in pattern.patterns:
                self._bind_pattern(part)
        elif isinstance(pattern, ast.MatchClass):
            for part in [*pattern.patterns, *pattern.kwd_patterns]:
                self._bind_pattern(part)
        elif isinstance(pattern, ast.MatchMapping):
            for part in pattern.patterns:
                self._bind_pattern(part)
            self._bind_local(pattern.rest)

    def visit_Match(self, node):
        self.visit(node.subject)
        for case in node.cases:
            self._bind_pattern(case.pattern)
            if case.guard is not None:
                self.visit(case.guard)
            for statement in case.body:
                self.visit(statement)

    def _comprehension(self, node):
        if node.generators:
            self.visit(node.generators[0].iter)
        self._push("comp")
        for index, generator in enumerate(node.generators):
            for name in _target_names(generator.target):
                self._bind_local(name)
            if index:
                self.visit(generator.iter)
            for condition in generator.ifs:
                self.visit(condition)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self._pop()

    visit_ListComp = _comprehension
    visit_SetComp = _comprehension
    visit_DictComp = _comprehension
    visit_GeneratorExp = _comprehension

    def visit_Attribute(self, node):
        self.attributes.append((node, self.scope))
        self.generic_visit(node)


def _attribute_hits(tree):
    collector = _ScopeCollector()
    collector.visit(tree)
    found = []
    for node, scope in collector.attributes:
        statement = _dotted_helper_use(node)
        if (
            statement is None
            and isinstance(node.value, ast.Name)
            and node.attr in _COMMON_HELPERS
            and _resolves_to_common_import(scope, node.value.id)
        ):
            statement = f"use of {node.value.id}.{node.attr}"
        if statement:
            found.append((node.lineno, statement))
    return found


def violations_in_tree(tree):
    found = []
    for node in ast.walk(tree):
        statement = _forbidden_import(node)
        if statement:
            found.append((node.lineno, statement))
    found.extend(_attribute_hits(tree))
    return found


def violations_in(path):
    path = path.resolve()
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        return [f"{path.relative_to(_REPO_ROOT)}:{exc.lineno or 0}: failed to parse ({exc.msg})"]
    return [f"{path.relative_to(_REPO_ROOT)}:{lineno}: {statement}" for lineno, statement in violations_in_tree(tree)]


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
