#!/usr/bin/env python3
"""Counts total number of pytests including parametrize expansions.

The count follows pytest's collection rules instead of every `test_*` def in the
file: only test files are read (`test_*.py` and `*_test.py`, both pytest
defaults). The static estimate counts module-level functions and methods of
`Test*` and unittest test classes. Definitions under control flow are included
without executing their conditions. Nested function helpers are excluded.
"""

import ast
import sys
from pathlib import Path

TEST_FILE_PATTERNS = ("test_*.py", "*_test.py")


def _iter_test_files(directory):
    """Every file pytest treats as a test module, once, in a deterministic order."""
    root = Path(directory)
    seen = set()
    files = []
    for pattern in TEST_FILE_PATTERNS:
        for filepath in root.rglob(pattern):
            key = filepath.resolve()
            if key in seen:
                continue
            seen.add(key)
            files.append(filepath)
    return sorted(files)


def _scope_nodes(node):
    for child in ast.iter_child_nodes(node):
        yield child
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            yield from _scope_nodes(child)


def _test_functions(tree):
    nodes = list(_scope_nodes(tree))
    unittest_modules = set()
    testcase_names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            unittest_modules.update(alias.asname or alias.name for alias in node.names if alias.name == "unittest")
        elif isinstance(node, ast.ImportFrom) and node.module == "unittest" and node.level == 0:
            testcase_names.update(alias.asname or "TestCase" for alias in node.names if alias.name in {"TestCase", "*"})
        elif isinstance(node, ast.ClassDef):
            is_testcase = any(
                isinstance(base, ast.Name)
                and base.id in testcase_names
                or isinstance(base, ast.Attribute)
                and base.attr == "TestCase"
                and isinstance(base.value, ast.Name)
                and base.value.id in unittest_modules
                for base in node.bases
            )
            if is_testcase:
                testcase_names.add(node.name)
            if is_testcase or node.name.startswith("Test"):
                yield from (
                    item for item in _scope_nodes(node) if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node


def _parametrize_multiplier(node):
    mult = 1
    for dec in node.decorator_list:
        # @pytest.mark.parametrize(...) with an explicit list/tuple of values.
        if (
            isinstance(dec, ast.Call)
            and hasattr(dec.func, "attr")
            and dec.func.attr == "parametrize"
            and len(dec.args) >= 2
        ):
            val = dec.args[1]
            if isinstance(val, (ast.List, ast.Tuple)):
                mult *= len(val.elts)
    return mult


def count_tests_in_directory(directory):
    total = 0

    for filepath in _iter_test_files(directory):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                # Parse the Python file into an Abstract Syntax Tree (AST) which converts the code into a tree structure we can loop
                tree = ast.parse(f.read(), filename=str(filepath))

            for node in _test_functions(tree):
                if not node.name.startswith("test_"):
                    continue
                # Start with 1 test, then multiply by parameter counts
                total += _parametrize_multiplier(node)

        except Exception:
            # Skip files that can't be parsed
            pass

    return total


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: count_pytests.py <directory>")
        sys.exit(1)

    directory = sys.argv[1]
    count = count_tests_in_directory(directory)
    print(count)
