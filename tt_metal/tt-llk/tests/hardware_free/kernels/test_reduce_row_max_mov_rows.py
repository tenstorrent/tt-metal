# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar Row Max copies the transposed rows back with MOVB2D at the FPU row width.

The copy-back steps SrcB and Dest by ``ELTWISE_MATH_ROWS`` (ADDR_MOD_4/5), 8 rows on Quasar and 4 on the
4-row variant. A MOVB2D with a fixed 8-row transfer size on the 4-row FPU steps 4 rows at a time, so its
addresses are not aligned to the transfer size and it writes rows the next step overwrites. The transfer
size has to be ``FPU_MOV_ROWS``, which follows ``ELTWISE_MATH_ROWS``.

No hardware needed: the test reads llk_math_reduce.h. It is a source guard; the compiled 4-row
and 8-row ELFs are checked by the Quasar compile jobs.
"""

import re
from pathlib import Path

_HEADER = (
    Path(__file__).resolve().parents[3]
    / "tt_llk_quasar"
    / "llk_lib"
    / "llk_math_reduce.h"
)


def _row_max_mop_config() -> str:
    text = _HEADER.read_text()
    start = text.index("inline void _llk_math_reduce_row_max_mop_config_(")
    end = text.index("\n}\n", start)
    return text[start:end]


def test_row_max_movb2d_uses_fpu_mov_rows():
    movb2d = re.findall(r"TTI_MOVB2D\(([^;]*)\);", _row_max_mop_config())
    assert (
        len(movb2d) == 2
    ), "the Row Max MOP copies back with two MOVB2D (loop body and last row group)"
    for args in movb2d:
        fields = [f.strip() for f in args.split(",")]
        assert (
            fields[3] == "FPU_MOV_ROWS"
        ), f"MOVB2D transfer size must be FPU_MOV_ROWS, got {fields[3]}"


def test_row_max_mop_has_no_fixed_mov_width():
    body = _row_max_mop_config()
    assert "MOV_8_ROWS" not in body
    assert "MOV_4_ROWS" not in body


def test_row_max_end_op_only_for_32bit_dest():
    # _llk_math_reduce_ issues SETRWC SET_ABD_F right after the MOP, so a 16-bit end op that only resets counters is redundant.
    body = _row_max_mop_config()
    assert body.count("set_end_op(") == 1
    guarded = re.search(
        r"if constexpr \(EN_32BIT_DEST\)\s*\{\s*temp\.set_end_op\(TT_OP_SETRWC\(p_setrwc::CLR_A,",
        body,
    )
    assert guarded, "the only end op is the 32-bit Dest SETRWC with CLR_A"
