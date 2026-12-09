#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject reverse imports between ttnn, models, and tests.

ttnn must not import models or tests. models must not import tests.
Notebook code cells are checked with the Python modules.
"""

import ast
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_FORBIDDEN = {
    "ttnn": frozenset({"models", "tests"}),
    "models": frozenset({"tests"}),
}
_SCAN_SUFFIXES = (".py", ".ipynb")
# No recorded exceptions. Every file has an allowance of zero.
PINS = {}
_HEADER = "ttnn/ must not import models or tests, and models/ must not import tests:"
_MODULE = "module"
_LOADER = "loader"
_DUNDER = "dunder"
_PYTHON_CELL_MAGICS = frozenset({"%%capture", "%%prun", "%%time", "%%timeit"})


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


def _format_lineno(lineno):
    if isinstance(lineno, tuple):
        cell, line = lineno
        return f"cell {cell}:{line}"
    return str(lineno)


class _Scope:
    def __init__(self, kind, parent):
        self.kind = kind
        self.parent = parent
        self.kinds = {}
        self.globals = set()
        self.nonlocals = set()


def _lookup(scope, name):
    # A class body is not an enclosing scope for a function or comprehension.
    while scope is not None:
        if scope.parent is not None and name in scope.globals:
            while scope.parent is not None:
                scope = scope.parent
            continue
        if name in scope.nonlocals and scope.parent is not None:
            scope = scope.parent
            continue
        if name in scope.kinds:
            return scope.kinds[name] or None
        parent = scope.parent
        if scope.kind in ("function", "comp"):
            while parent is not None and parent.kind == "class":
                parent = parent.parent
        scope = parent
    # An unbound importlib name is the stdlib module, as in a qualified call with no import.
    if name == "__import__":
        return _DUNDER
    if name == "importlib":
        return _MODULE
    return None


def _expr_kind(scope, node):
    if isinstance(node, ast.Name):
        return _lookup(scope, node.id) or ""
    if (
        isinstance(node, ast.Attribute)
        and node.attr == "import_module"
        and isinstance(node.value, ast.Name)
        and _lookup(scope, node.value.id) == _MODULE
    ):
        return _LOADER
    return ""


def _literal_module_argument(node):
    # name= is the module when the positional argument is absent.
    if node.args:
        if isinstance(node.args[0], ast.Starred):
            return None
        argument = node.args[0]
    else:
        argument = None
        for keyword in node.keywords:
            if keyword.arg == "name":
                argument = keyword.value
                break
        if argument is None:
            return None
    if isinstance(argument, ast.Constant) and isinstance(argument.value, str):
        return argument.value
    return None


def _dynamic_label(scope, func):
    if isinstance(func, ast.Name):
        kind = _lookup(scope, func.id)
        if kind in (_LOADER, _DUNDER):
            return func.id
        return None
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "import_module"
        and isinstance(func.value, ast.Name)
        and _lookup(scope, func.value.id) == _MODULE
    ):
        return f"{func.value.id}.import_module"
    return None


class _ImportCollector(ast.NodeVisitor):
    def __init__(self, forbidden):
        self.forbidden = frozenset(forbidden)
        self.scope = _Scope("module", None)
        self.found = []
        self.cell = None

    def _add(self, lineno, package, statement):
        if self.cell is None:
            self.found.append((lineno, package, statement))
        else:
            self.found.append(((self.cell, lineno), package, statement))

    def _bind(self, name, kind):
        if not name:
            return
        scope = self.scope
        if name in scope.globals and scope.parent is not None:
            while scope.parent is not None:
                scope = scope.parent
        elif name in scope.nonlocals and scope.parent is not None:
            scope = scope.parent
        scope.kinds[name] = kind or ""

    def _push(self, kind):
        self.scope = _Scope(kind, self.scope)

    def _pop(self):
        self.scope = self.scope.parent

    def _visit_signature(self, node):
        args = node.args
        for default in [*args.defaults, *args.kw_defaults]:
            if default is not None:
                self.visit(default)
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None and arg.annotation is not None:
                self.visit(arg.annotation)
        returns = getattr(node, "returns", None)
        if returns is not None:
            self.visit(returns)

    def _bind_arguments(self, args):
        for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]:
            if arg is not None:
                self._bind(arg.arg, "")

    def visit_FunctionDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._visit_signature(node)
        self._bind(node.name, "")
        self._push("function")
        self._bind_arguments(node.args)
        for statement in node.body:
            self.visit(statement)
        self._pop()

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._visit_signature(node)
        self._push("function")
        self._bind_arguments(node.args)
        self.visit(node.body)
        self._pop()

    def visit_ClassDef(self, node):
        for decorator in node.decorator_list:
            self.visit(decorator)
        for base in node.bases:
            self.visit(base)
        for keyword in node.keywords:
            self.visit(keyword)
        self._bind(node.name, "")
        self._push("class")
        for statement in node.body:
            self.visit(statement)
        self._pop()

    def visit_Import(self, node):
        for alias in node.names:
            package = _package(alias.name)
            if package in self.forbidden:
                self._add(node.lineno, package, _import_statement(alias))
            if alias.asname:
                self._bind(alias.asname, _MODULE if alias.name == "importlib" else "")
            else:
                bound = alias.name.split(".", 1)[0]
                self._bind(bound, _MODULE if bound == "importlib" else "")

    def visit_ImportFrom(self, node):
        # level 0 only: a relative import names a sibling, not the top-level package.
        if node.level == 0 and node.module:
            package = _package(node.module)
            if package in self.forbidden:
                self._add(node.lineno, package, _from_statement(node))
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            kind = ""
            if node.level == 0 and node.module == "importlib" and alias.name == "import_module":
                kind = _LOADER
            self._bind(bound, kind)

    def visit_Assign(self, node):
        self.visit(node.value)
        kind = _expr_kind(self.scope, node.value)
        names = []
        simple = True
        for target in node.targets:
            target_names = _target_names(target)
            if not (isinstance(target, ast.Name) and len(target_names) == 1):
                simple = False
                self.visit(target)
            names.extend(target_names)
        for name in names:
            self._bind(name, kind if simple else "")

    def visit_AnnAssign(self, node):
        if node.annotation is not None:
            self.visit(node.annotation)
        kind = ""
        if node.value is not None:
            self.visit(node.value)
            kind = _expr_kind(self.scope, node.value)
        if isinstance(node.target, ast.Name):
            if node.value is not None or self.scope.kind == "function":
                self._bind(node.target.id, kind)
        else:
            self.visit(node.target)

    def visit_AugAssign(self, node):
        self.visit(node.value)
        self.visit(node.target)
        for name in _target_names(node.target):
            self._bind(name, "")

    def visit_For(self, node):
        self.visit(node.iter)
        for name in _target_names(node.target):
            self._bind(name, "")
        self.visit(node.target)
        for statement in [*node.body, *node.orelse]:
            self.visit(statement)

    visit_AsyncFor = visit_For

    def visit_With(self, node):
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                for name in _target_names(item.optional_vars):
                    self._bind(name, "")
                self.visit(item.optional_vars)
        for statement in node.body:
            self.visit(statement)

    visit_AsyncWith = visit_With

    def visit_ExceptHandler(self, node):
        if node.type is not None:
            self.visit(node.type)
        self._bind(node.name, "")
        for statement in node.body:
            self.visit(statement)

    def visit_NamedExpr(self, node):
        self.visit(node.value)
        kind = _expr_kind(self.scope, node.value)
        scope = self.scope
        while scope.kind == "comp" and scope.parent is not None:
            scope = scope.parent
        saved = self.scope
        self.scope = scope
        for name in _target_names(node.target):
            self._bind(name, kind)
        self.scope = saved

    def visit_Global(self, node):
        self.scope.globals.update(node.names)

    def visit_Nonlocal(self, node):
        self.scope.nonlocals.update(node.names)

    def _comprehension(self, node):
        if node.generators:
            self.visit(node.generators[0].iter)
        self._push("comp")
        for index, generator in enumerate(node.generators):
            for name in _target_names(generator.target):
                self._bind(name, "")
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

    def visit_Call(self, node):
        label = _dynamic_label(self.scope, node.func)
        module_name = _literal_module_argument(node) if label is not None else None
        if module_name is not None:
            package = _package(module_name)
            if package in self.forbidden:
                self._add(node.lineno, package, f"{label}({module_name!r})")
        self.generic_visit(node)


def hits_in_tree(tree, forbidden):
    collector = _ImportCollector(forbidden)
    collector.visit(tree)
    return collector.found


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
            messages.append(f"{rel}:{_format_lineno(lineno)}: {statement}")
    return messages


def _tree_name(rel):
    return rel.split("/", 1)[0]


def _rel(path):
    # absolute() so a symlink stays under the ttnn/ or models/ directory that contains it.
    if not path.is_absolute():
        path = _REPO_ROOT / path
    return path.absolute().relative_to(_REPO_ROOT).as_posix()


def _tracked_scan_paths():
    # The index includes newly staged files and omits ignored and untracked ones.
    try:
        output = subprocess.check_output(
            ["git", "ls-files", "-z", "--", *sorted(_FORBIDDEN)],
            cwd=_REPO_ROOT,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    paths = []
    for raw in output.split(b"\0"):
        if not raw or not raw.endswith(tuple(suffix.encode() for suffix in _SCAN_SUFFIXES)):
            continue
        rel = raw.decode("utf-8", "surrogateescape")
        if _tree_name(rel) not in _FORBIDDEN:
            continue
        paths.append(_REPO_ROOT / rel)
    paths.sort(key=_rel)
    return paths


def _selected_paths(argv):
    selected = []
    for arg in argv:
        path = Path(arg)
        if not path.is_absolute():
            path = _REPO_ROOT / path
        if not path.is_file() or path.suffix not in _SCAN_SUFFIXES:
            continue
        try:
            rel = _rel(path)
        except ValueError:
            continue
        if _tree_name(rel) not in _FORBIDDEN:
            continue
        selected.append(path)
    return selected


def _iter_paths(argv):
    if not argv:
        return _tracked_scan_paths()
    return _selected_paths(argv)


def _magic_token(line):
    stripped = line.lstrip()
    if not stripped:
        return ""
    return stripped.split(None, 1)[0]


def _normalize_cell(source):
    # A non-Python cell magic is not code. A line magic is blanked, except an import written after it.
    lines = source.splitlines(keepends=True)
    for index, line in enumerate(lines):
        token = _magic_token(line)
        if not token:
            continue
        if token.startswith("%%") and token not in _PYTHON_CELL_MAGICS:
            return ""
        if token in _PYTHON_CELL_MAGICS:
            newline = "\n" if line.endswith("\n") else ""
            lines[index] = newline
        break
    normalized = []
    for line in lines:
        stripped = line.lstrip()
        if stripped.startswith("%%"):
            normalized.append("\n" if line.endswith("\n") else "")
            continue
        if stripped.startswith("%") or stripped.startswith("!"):
            pieces = stripped.split(None, 1)
            rest = pieces[1] if len(pieces) > 1 else ""
            if rest.startswith("import ") or rest.startswith("from "):
                indent = line[: len(line) - len(stripped)]
                if line.endswith("\n") and not rest.endswith("\n"):
                    rest += "\n"
                normalized.append(indent + rest)
            else:
                normalized.append("\n" if line.endswith("\n") else "")
            continue
        normalized.append(line)
    return "".join(normalized)


def _cell_text(cell):
    source = cell.get("source", "")
    if isinstance(source, list):
        return "".join(part for part in source if isinstance(part, str))
    if isinstance(source, str):
        return source
    return ""


def _notebook_cells(text):
    try:
        notebook = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid notebook ({exc.msg})") from exc
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list):
        raise ValueError("invalid notebook (no cells)")
    parsed = []
    for index, cell in enumerate(cells, start=1):
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = _normalize_cell(_cell_text(cell))
        if not source.strip():
            continue
        parsed.append((index, source))
    return parsed


def _notebook_hits(rel, text, forbidden):
    # Cells share a kernel, so a binding in an earlier code cell is visible later.
    try:
        cells = _notebook_cells(text)
    except ValueError as exc:
        return [], [f"{rel}: {exc}"]
    collector = _ImportCollector(forbidden)
    errors = []
    for index, source in cells:
        try:
            tree = ast.parse(source, filename=f"{rel} cell {index}")
        except SyntaxError as exc:
            errors.append(f"{rel}:cell {index}:{exc.lineno or 0}: failed to parse ({exc.msg})")
            continue
        collector.cell = index
        collector.visit(tree)
    return collector.found, errors


def _hits_for_source(rel, suffix, text, forbidden):
    if suffix == ".ipynb":
        return _notebook_hits(rel, text, forbidden)
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        return [], [f"{rel}:{exc.lineno or 0}: failed to parse ({exc.msg})"]
    return hits_in_tree(tree, forbidden), []


def scan(argv):
    grouped = defaultdict(list)
    paths = _iter_paths(argv)
    if paths is None:
        return grouped, ["failed to list tracked files under ttnn/ and models/"]
    errors = []
    for path in paths:
        rel = _rel(path)
        forbidden = _FORBIDDEN[_tree_name(rel)]
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            continue
        except (OSError, UnicodeError) as exc:
            errors.append(f"{rel}: failed to read ({exc})")
            continue
        hits, parse_errors = _hits_for_source(rel, path.suffix, text, forbidden)
        errors.extend(parse_errors)
        for key, grouped_hits in group_hits(rel, hits).items():
            grouped[key].extend(grouped_hits)
    return grouped, errors


def main(argv):
    grouped, errors = scan(argv)
    violations = errors + messages_over_pin(grouped, PINS)
    if violations:
        print(_HEADER)
        for violation in violations:
            print(violation)
        return 1
    print("No cross-layer imports under ttnn/ or models/.")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
