# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Check which unpack format writes the Quasar reduce perf harness times in INIT, without running it.

Production runs the swapped-operand reconfigs of Row SUM/AVG after hw startup and before reduce_init, so the harness
must time them in INIT: a write moved back into the HW_STARTUP zone would leave INIT undercounting the setup. The
check reads the write order from the kernel source, not a cycle count. It does not replace device timing.
"""

import re
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parents[2]
_KERNEL = _TESTS / "sources" / "quasar" / "reduce_quasar_test.cpp"
_DEFS = _TESTS.parent / "tt_llk_quasar" / "llk_lib" / "llk_defs.h"

_RECONFIG = re.compile(r"_llk_unpack_reconfig_data_format_src_<p_unpacr::(UNP_[AB])\b")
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


def _swaps_operands(pool, dim):
    """reduce_swaps_operands<pool, dim>() evaluated from its return expression in llk_defs.h."""
    defs = _strip_comments(_DEFS.read_text())
    body = _between(defs, "constexpr bool reduce_swaps_operands()", "}")
    expr = re.search(r"return\s+([^;]+);", body).group(1)
    expr = re.sub(r"\b(ReduceDim|PoolType)::(\w+)", r"'\2'", expr)
    expr = expr.replace("REDUCE_DIMENSION", repr(dim)).replace("POOL_TYPE", repr(pool))
    expr = expr.replace("&&", " and ").replace("||", " or ")
    assert re.fullmatch(r"[\w' =!()andor]+", expr), expr
    return eval(expr, {"__builtins__": {}})  # nosec: charset checked above


def test_startup_zone_writes_no_unpack_format_reconfig():
    unpack = _unpack_kernel()
    startup = _between(
        unpack, 'ZONE_SCOPED("HW_STARTUP")', 'START_PERF_MEASURE("INIT")'
    )

    assert "_llk_unpack_configure_binary_<" in startup
    assert not _RECONFIG.findall(startup)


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
    assert _RECONFIG.findall(guarded) == ["UNP_A", "UNP_B"]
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

    assert not _RECONFIG.findall(unguarded_before_reduce_init)
    timed = _RECONFIG.findall(guarded) if _swaps_operands(pool, dim) else []
    assert timed == (
        ["UNP_A", "UNP_B"]
        if (pool, dim) in {("SUM", "REDUCE_ROW"), ("AVG", "REDUCE_ROW")}
        else []
    )
