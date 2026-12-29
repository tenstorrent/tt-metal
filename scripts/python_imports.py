#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Load Python source, list its static imports, and choose which files to scan.

File bytes go to ast.parse, so a coding cookie or a UTF-8 BOM is honored.
Each checker keeps its own rule. Notebook text stays with the caller.
"""

import ast
from collections import namedtuple
from pathlib import Path

SCRIPT = Path(__file__).resolve()

ImportAlias = namedtuple("ImportAlias", ("name", "asname"))
StaticImport = namedtuple("StaticImport", ("lineno", "level", "module", "names"))


def package_root(module_name):
    """First dotted segment of a module name, or None when it is empty."""
    if not module_name:
        return None
    return module_name.split(".", 1)[0]


def read_python_bytes(path):
    """Raw file bytes. ast.parse, not a UTF-8 decode, decides the encoding."""
    return Path(path).read_bytes()


def parse_python(source, filename="<unknown>"):
    """Parse Python source. Bytes keep a coding cookie and a UTF-8 BOM."""
    return ast.parse(source, filename=str(filename))


def parse_failure(path, exc):
    return f"{path}:{exc.lineno or 0}: failed to parse ({exc.msg})"


def _aliases(node):
    return tuple(ImportAlias(alias.name, alias.asname) for alias in node.names)


def static_import(node):
    """Line, level, module, and aliases for an import or from statement, or None."""
    if isinstance(node, ast.Import):
        return StaticImport(node.lineno, 0, None, _aliases(node))
    if isinstance(node, ast.ImportFrom):
        return StaticImport(node.lineno, node.level, node.module, _aliases(node))
    return None


def iter_static_imports(tree):
    """Every static import in the tree, in the same order as ast.walk."""
    for node in ast.walk(tree):
        found = static_import(node)
        if found is not None:
            yield found


def _repo_path(repo_root, arg):
    path = Path(arg)
    if not path.is_absolute():
        path = Path(repo_root) / path
    return path


def requests_full_audit(argv, repo_root, triggers):
    """True when an argument is one of ``triggers``."""
    wanted = set()
    for trigger in triggers:
        try:
            wanted.add(Path(trigger).resolve())
        except OSError:
            continue
    for arg in argv:
        try:
            if _repo_path(repo_root, arg).resolve() in wanted:
                return True
        except OSError:
            continue
    return False


def select_python_files(argv, repo_root, scan_root, triggers):
    """``.py`` files under ``scan_root``. A trigger path, or no arguments, selects the whole tree."""
    scan_root = Path(scan_root)
    if not argv or requests_full_audit(argv, repo_root, triggers):
        return sorted(scan_root.rglob("*.py"))
    selected = []
    scan_resolved = scan_root.resolve()
    for arg in argv:
        path = _repo_path(repo_root, arg)
        try:
            path.resolve().relative_to(scan_resolved)
        except (ValueError, OSError):
            continue
        if path.is_file() and path.suffix == ".py":
            selected.append(path)
    return selected
