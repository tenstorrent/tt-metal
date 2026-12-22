# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Check which unpack format writes the Quasar reduce perf harness times in INIT, without running it.

Production runs the swapped-operand reconfigs of Row SUM/AVG after hw startup and before reduce_init, so the harness
must time them in INIT: a write moved back into the HW_STARTUP zone would leave INIT undercounting the setup. The
check reads the write order from the kernel source, not a cycle count. It does not replace device timing.
"""

import ast
import re
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parents[2]
_KERNEL = _TESTS / "sources" / "quasar" / "reduce_quasar_test.cpp"
_DEFS = _TESTS.parent / "tt_llk_quasar" / "llk_lib" / "llk_defs.h"

_RECONFIG = r"_llk_unpack_reconfig_data_format_src_<p_unpacr::(UNP_[AB])\b"
_REDUCE_INIT = "_llk_unpack_reduce_init_<"


def _strip_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)


def _between(text, start, end):
    first = text.index(start)
    return text[first : text.index(end, first)]


def _unpack_kernel():
    text = _strip_comments(_KERNEL.read_text())
    return _between(text, "#ifdef LLK_TRISC_UNPACK", "#ifdef LLK_TRISC_MATH")


def _block_after(text, header):
    """The braced block that follows `header`."""
    assert (
        header in text
    ), f"INIT has no `{header}` block: the unpack format writes are not timed there"
    start = text.index("{", text.index(header))
    depth = 0
    for pos in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[pos], 0)
        if depth == 0:
            return text[start : pos + 1]
    raise AssertionError(f"unbalanced block after {header}")


def _eval_node(node, names):
    if isinstance(node, ast.BoolOp):
        results = (_eval_node(value, names) for value in node.values)
        return all(results) if isinstance(node.op, ast.And) else any(results)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _eval_node(node.operand, names)
    if isinstance(node, ast.Compare) and len(node.ops) == 1:
        left, right = _eval_node(node.left, names), _eval_node(
            node.comparators[0], names
        )
        if isinstance(node.ops[0], ast.Eq):
            return left == right
        if isinstance(node.ops[0], ast.NotEq):
            return left != right
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id in ("ReduceDim", "PoolType")
    ):
        return node.attr
    if isinstance(node, ast.Constant) and isinstance(node.value, bool):
        return node.value
    raise AssertionError(f"unsupported node in reduce_swaps_operands: {ast.dump(node)}")


def _swaps_operands(pool, dim):
    """reduce_swaps_operands<pool, dim>() evaluated from its return expression in llk_defs.h."""
    defs = _strip_comments(_DEFS.read_text())
    body = _between(defs, "constexpr bool reduce_swaps_operands()", "}")
    expr = re.search(r"return\s+([^;]+);", body).group(1)
    expr = expr.replace("::", ".").replace("&&", " and ").replace("||", " or ")
    expr = re.sub(r"!(?!=)", " not ", expr)
    tree = ast.parse(expr.strip(), mode="eval")
    return _eval_node(tree.body, {"REDUCE_DIMENSION": dim, "POOL_TYPE": pool})


def test_startup_zone_writes_no_unpack_format_reconfig():
    unpack = _unpack_kernel()
    startup = _between(
        unpack, 'ZONE_SCOPED("HW_STARTUP")', 'START_PERF_MEASURE("INIT")'
    )

    assert "_llk_unpack_configure_binary_<" in startup
    assert not re.findall(_RECONFIG, startup)


def test_init_swap_guard_is_reduce_swaps_operands():
    unpack = _unpack_kernel()

    assert re.search(
        r"constexpr bool data_in_srcb\s*=\s*reduce_swaps_operands<POOL_TYPE, REDUCE_DIM>\(\);",
        unpack,
    )
    init = _between(
        unpack, 'START_PERF_MEASURE("INIT")', 'START_PERF_MEASURE("TILE_LOOP")'
    )
    guarded = _block_after(init, "if constexpr (data_in_srcb)")
    assert re.findall(_RECONFIG, guarded) == ["UNP_A", "UNP_B"]
    assert guarded.index("UNP_A") < guarded.index("UNP_B")
    assert init.index(guarded) < init.index(_REDUCE_INIT)


@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL", "REDUCE_SCALAR"])
@pytest.mark.parametrize("pool", ["MAX", "SUM", "AVG"])
def test_init_times_both_swapped_reconfigs_only_for_row_sum_and_avg(pool, dim):
    unpack = _unpack_kernel()
    init = _between(
        unpack, 'START_PERF_MEASURE("INIT")', 'START_PERF_MEASURE("TILE_LOOP")'
    )
    guarded = _block_after(init, "if constexpr (data_in_srcb)")
    unguarded_before_reduce_init = init[: init.index(_REDUCE_INIT)].replace(guarded, "")

    assert not re.findall(_RECONFIG, unguarded_before_reduce_init)
    timed = re.findall(_RECONFIG, guarded) if _swaps_operands(pool, dim) else []
    assert timed == (
        ["UNP_A", "UNP_B"]
        if (pool, dim) in {("SUM", "REDUCE_ROW"), ("AVG", "REDUCE_ROW")}
        else []
    )
