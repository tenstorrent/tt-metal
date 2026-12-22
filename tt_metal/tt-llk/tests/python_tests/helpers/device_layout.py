# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""Layout constants of the device-side perf.h and counters.h, evaluated from their text so the host cannot drift from them."""

import ast
import operator
import re
from functools import cache

from .harness_files import harness_files_root

# `#define NAME <expr>` and `constexpr <type> NAME = <expr>;`, with integer literals, names and + - * <<.
_DEFINE = re.compile(r"^[ \t]*#define[ \t]+(\w+)[ \t]+([^\n]*)", re.M)
_CONSTEXPR = re.compile(r"constexpr\s+[\w:]+\s+(\w+)\s*=\s*([^;]+);")
_SUFFIX = re.compile(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b")
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.LShift: operator.lshift,
}


def parse_constants(text: str) -> dict[str, str]:
    """{name: expression} of the defines and constexprs of one header text."""
    table: dict[str, str] = {}
    for name, expr in _DEFINE.findall(text) + _CONSTEXPR.findall(text):
        table.setdefault(name, _SUFFIX.sub(r"\1", expr.split("//")[0]).strip())
    return table


def evaluate(name: str, table: dict[str, str]) -> int:
    """The value of one constant of the table; the names it is built from are resolved the same way."""
    if name not in table:
        raise RuntimeError(f"{name} not found in the device headers")

    def value(node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return node.value
        if isinstance(node, ast.Name):
            return evaluate(node.id, table)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            return _OPERATORS[type(node.op)](value(node.left), value(node.right))
        raise RuntimeError(f"{name}: unsupported expression {table[name]!r}")

    return value(ast.parse(table[name], mode="eval").body)


@cache
def _device_table() -> dict[str, str]:
    # The harness's own headers, as counters.py reads them: an installed harness has no checkout around it.
    include_dir = harness_files_root() / "tests" / "helpers" / "include"
    table: dict[str, str] = {}
    for header in ("perf.h", "counters.h"):
        table |= parse_constants((include_dir / header).read_text())
    return table


def device_constant(name: str) -> int:
    """The value of one constant of perf.h or counters.h."""
    return evaluate(name, _device_table())


def device_constants(prefix: str) -> dict[str, int]:
    """{suffix: value} of every constant of perf.h or counters.h whose name starts with the prefix."""
    table = _device_table()
    return {
        name[len(prefix) :]: evaluate(name, table)
        for name in table
        if name.startswith(prefix)
    }
