# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar Row Max copies transposed rows back at the FPU row width (ELTWISE_MATH_ROWS).

Both full-tile and partial-tile Row Max paths use MOVD2B(MOV_1_ROW) to transpose the single
max row into SrcB and ELWADDDI stepped by ELTWISE_MATH_ROWS (REDUCE_ROW_GROUPS) to copy it back,
so neither path hardcodes fixed 4-row or 8-row MOVB2D transfer widths.
"""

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


def test_row_max_movb2d_uses_fpu_mov_rows():
    body = _row_max_section()
    assert "TTI_MOVD2B(" in body and "TT_MOVD2B(" in body
    assert "TT_ELWADDDI(" in body
    assert "ELTWISE_MATH_ROWS" in body


def test_row_max_mop_has_no_fixed_mov_width():
    body = _row_max_section()
    assert "MOV_8_ROWS" not in body
    assert "MOV_4_ROWS" not in body
