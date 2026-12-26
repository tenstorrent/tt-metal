# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar Row Max copies transposed rows back at the FPU row width (ELTWISE_MATH_ROWS).

Both full-tile and partial-tile Row Max paths use MOVD2B(MOV_1_ROW) to transpose the single
max row into SrcB and ELWADDDI stepped by ELTWISE_MATH_ROWS (REDUCE_ROW_GROUPS) to copy it back,
so neither path hardcodes fixed 4-row or 8-row MOVB2D transfer widths.
"""

import re
from pathlib import Path

_HEADER = (
    Path(__file__).resolve().parents[3]
    / "tt_llk_quasar"
    / "llk_lib"
    / "llk_math_reduce.h"
)


def _row_max_section() -> str:
    text = _HEADER.read_text()
    start = text.index("inline void _llk_math_reduce_row_max_full_tile_")
    end = text.index("inline void _llk_math_reduce_col_", start)
    return text[start:end]


def _row_max_section_for(name: str) -> str:
    text = _HEADER.read_text()
    start = text.index(f"inline void {name}")
    end = text.index("\ntemplate", start)
    return text[start:end]


def test_row_max_copy_back_uses_fpu_mov_rows():
    for name in (
        "_llk_math_reduce_row_max_full_tile_",
        "_llk_math_reduce_row_max_partial_",
    ):
        body = _row_max_section_for(name)
        # ADDR_MOD_4 steps SrcB and Dest by the FPU row width, not a literal 4 or 8.
        assert re.search(
            r"addr_mod_t\s*\{\s*\.srcb\s*=\s*\{\.incr\s*=\s*ELTWISE_MATH_ROWS\},\s*"
            r"\.dest\s*=\s*\{\.incr\s*=\s*ELTWISE_MATH_ROWS\}\s*\}\s*\.set\(ADDR_MOD_4\)",
            body,
        ), name
        # The copy-back loop is bounded by REDUCE_ROW_GROUPS (FACE_R_DIM / ELTWISE_MATH_ROWS).
        assert re.search(r"r\s*<\s*REDUCE_ROW_GROUPS", body) or re.search(
            r"r\s*<\s*row_groups", body
        ), name
        assert "TT_ELWADDDI(" in body, name
        assert "TT_MOVD2B(" in body or "TTI_MOVD2B(" in body, name


def test_row_max_mop_has_no_fixed_mov_width():
    body = _row_max_section()
    assert "MOV_8_ROWS" not in body
    assert "MOV_4_ROWS" not in body
