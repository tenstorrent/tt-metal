#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject shared-helper imports from models under tests/ttnn.

Import these from tt_py_test_utils_common. The models.common and models.perf paths are shims.
``from models import perf`` loads that same shim package.
A dotted name counts only where its root is bound to the models package or one of these shims.

With filenames, only those files are checked.
With no filenames, or when this script, the shared loader, or scripts/check_ttnn_test_imports.py
is among them, every tests/ttnn file is scanned.
"""

import ast
import sys
from pathlib import Path

from python_imports import SCRIPT as _SHARED_LOADER
from python_imports import iter_static_imports, parse_failure, parse_python, read_python_bytes, static_import

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = Path(__file__).resolve()
_RUNNER = (_REPO_ROOT / "scripts" / "check_ttnn_test_imports.py").resolve()
_TTNN_TESTS = _REPO_ROOT / "tests" / "ttnn"
# models.perf is only re-export shims. The models.common names are the helpers that moved.
_FORBIDDEN_MODULES = (
    "models.common.utility_functions",
    "models.common.device_utils",
    "models.common.tensor_utils",
    "models.perf",
)
_COMMON_HELPERS = ("utility_functions", "device_utils", "tensor_utils")
HEADER = "tests/ttnn/ must not import shared helpers from models.common or models.perf:"
CLEAN_GIVEN = "No shared-helper models imports found in the given files."
CLEAN_TREE = "No shared-helper models imports found under tests/ttnn/."


def _is_forbidden(name):
    return any(name == root or name.startswith(root + ".") for root in _FORBIDDEN_MODULES)


def _forbidden_import(imp):
    # level 0 only: a relative import names a sibling, not the top-level models package.
    if imp.level != 0:
        return None
    if imp.module is None:
        for alias in imp.names:
            if _is_forbidden(alias.name):
                return f"import {alias.name}"
        return None
    if not imp.module:
        return None
    if _is_forbidden(imp.module):
        return f"from {imp.module} import ..."
    if imp.module == "models":
        for alias in imp.names:
            if alias.name == "perf":
                return f"from {imp.module} import {alias.name}"
    if imp.module == "models.common":
        for alias in imp.names:
            if alias.name in _COMMON_HELPERS:
                return f"from {imp.module} import {alias.name}"
    return None


class _Scope:
    def __init__(self, kind, parent):
        self.kind = kind
        self.parent = parent
        self.modules = {}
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


def _attribute_chain(node):
    attrs = []
    current = node
    while isinstance(current, ast.Attribute):
        attrs.append(current.attr)
        current = current.value
    if not isinstance(current, ast.Name):
        return None, ()
    attrs.reverse()
    return current.id, tuple(attrs)


def _is_tracked_module(module_path):
    return module_path == "models" or module_path == "models.common" or _is_forbidden(module_path)


def _from_import_module(module, name):
    if module == "models" and name in ("common", "perf"):
        return f"models.{name}"
    if module == "models.common" and name in _COMMON_HELPERS:
        return f"models.common.{name}"
    if module == "models.perf" or module.startswith("models.perf."):
        return f"{module}.{name}"
    return None


def _resolve_module(scope, name):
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
        if name in scope.modules:
            return scope.modules[name]
        if name in scope.locals:
            return None
        parent = scope.parent
        if scope.kind in ("function", "comp"):
            while parent is not None and parent.kind == "class":
                parent = parent.parent
        scope = parent
    return None


def _resolved_helper_use(node, scope):
    root, attrs = _attribute_chain(node)
    if root is None or not attrs:
        return None
    module = _resolve_module(scope, root)
    if module is None:
        return None
    full = ".".join((module, *attrs))
    if not _is_forbidden(full):
        return None
    if len(attrs) > 1 and _is_forbidden(".".join((module, *attrs[:-1]))):
        return None
    return "use of " + ".".join((root, *attrs))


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
        for alias in static_import(node).names:
            if alias.asname:
                bound = alias.asname
                module_path = alias.name
            else:
                bound = alias.name.split(".")[0]
                module_path = bound
            if _is_tracked_module(module_path):
                self.scope.modules[bound] = module_path
            else:
                self._bind_local(bound)

    def visit_ImportFrom(self, node):
        found = static_import(node)
        for alias in found.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            module_path = None
            if found.level == 0 and found.module:
                module_path = _from_import_module(found.module, alias.name)
            if module_path is not None:
                self.scope.modules[bound] = module_path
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
        statement = _resolved_helper_use(node, scope)
        if statement:
            found.append((node.lineno, statement))
    return found


def violations_in_tree(tree):
    found = []
    for imp in iter_static_imports(tree):
        statement = _forbidden_import(imp)
        if statement:
            found.append((imp.lineno, statement))
    found.extend(_attribute_hits(tree))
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
        return sorted(_TTNN_TESTS.rglob("*.py"))
    selected = []
    for arg in argv:
        path = _repo_path(arg)
        try:
            path.resolve().relative_to(_TTNN_TESTS.resolve())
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
