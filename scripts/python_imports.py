#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Load Python source and list its static import statements.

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
