#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Reject a module-level torch import under ttnn/ttnn.

Function, class, and lambda bodies may import torch. examples/ and two files stay exempt.
With filenames, only those files are checked. This is what pre-commit passes.
With no filenames, or when this script or the shared loader is among them, the whole ttnn/ttnn tree is scanned.
"""

import ast
import sys
from pathlib import Path

from python_imports import SCRIPT as _SHARED_LOADER
from python_imports import parse_failure, parse_python, read_python_bytes, requests_full_audit, select_python_files

_SCRIPT = Path(__file__).resolve()
_REPO_ROOT = _SCRIPT.parents[1]
TTNN_DIR = _REPO_ROOT / "ttnn" / "ttnn"
# Allowed to import torch at module scope, relative to TTNN_DIR.
EXCEPTION_DIRS = ("examples",)
EXCEPTION_FILES = (
    "model_preprocessing.py",
    "torch_tracer.py",
)


class TorchImportVisitor(ast.NodeVisitor):
    def __init__(self):
        self.global_torch_imports = []
        self.scope_level = 0  # Track scope level: we care about imports in scope 0 (global)

    @staticmethod
    def _is_torch(module):
        # "torch" plus its submodules ("torch.nn", "torch.distributed", ...).
        # A bare prefix check would also match "torchvision", hence the dot.
        return module == "torch" or module.startswith("torch.")

    def visit_Import(self, node):
        if self.scope_level == 0:
            for alias in node.names:
                if self._is_torch(alias.name):
                    self.global_torch_imports.append((node.lineno, f"import {alias.name}"))
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if self.scope_level == 0 and node.module and self._is_torch(node.module):
            self.global_torch_imports.append((node.lineno, f"from {node.module} import ..."))
        self.generic_visit(node)

    # Track function/class/lambda definitions to update scope level

    def visit_FunctionDef(self, node):
        self.scope_level += 1
        self.generic_visit(node)
        self.scope_level -= 1

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        self.scope_level += 1
        self.generic_visit(node)
        self.scope_level -= 1

    def visit_Lambda(self, node):
        self.scope_level += 1
        self.generic_visit(node)
        self.scope_level -= 1


def ttnn_relative(path):
    """The path relative to TTNN_DIR, or None when it lies outside."""
    try:
        return path.resolve().relative_to(TTNN_DIR)
    except ValueError:
        return None


def is_exception(rel):
    if rel.parts and rel.parts[0] in EXCEPTION_DIRS:
        return True
    return rel.as_posix() in EXCEPTION_FILES


def violations_in_tree(tree):
    visitor = TorchImportVisitor()
    visitor.visit(tree)
    return visitor.global_torch_imports


def violations_in(path):
    path = path.resolve()
    rel = path.relative_to(_REPO_ROOT).as_posix()
    try:
        tree = parse_python(read_python_bytes(path), path)
    except SyntaxError as exc:
        return [parse_failure(rel, exc)]
    return [f"{rel}:{lineno}: {statement}" for lineno, statement in violations_in_tree(tree)]


def _audit_triggers():
    return (_SCRIPT, _SHARED_LOADER)


def _arguments_from_cwd(argv):
    # A relative CLI path is the caller's file, not a path from the repo root.
    converted = []
    for arg in argv:
        path = Path(arg)
        if not path.is_absolute():
            path = Path.cwd() / path
        converted.append(str(path))
    return converted


def checks_whole_tree(argv):
    # No paths, or this script or the shared loader, selects the whole tree.
    argv = _arguments_from_cwd(argv)
    return not argv or requests_full_audit(argv, _REPO_ROOT, _audit_triggers())


def paths_to_check(argv):
    selected = []
    argv = _arguments_from_cwd(argv)
    for path in select_python_files(argv, _REPO_ROOT, TTNN_DIR, _audit_triggers()):
        rel = ttnn_relative(path)
        if path.is_file() and rel is not None and not is_exception(rel):
            selected.append(path)
    return selected


def main(argv=None):
    if not TTNN_DIR.is_dir():
        print(f"Error: ttnn directory not found at {TTNN_DIR}")
        return 1

    argv = sys.argv[1:] if argv is None else argv
    violations = []
    for path in paths_to_check(argv):
        violations.extend(violations_in(path))

    if violations:
        print("Global torch imports found:")
        for violation in violations:
            print(violation)
        return 1

    if checks_whole_tree(argv):
        print("No global torch imports found in ttnn/ directory.")
    else:
        print("No global torch imports found in the given files.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
