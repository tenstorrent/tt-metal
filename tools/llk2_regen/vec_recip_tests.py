#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_recip on the vec driver: the 2.0 kernel (compare/kernels/compute/vec_op_llk2.cpp with
VEC_RECIP: copy, vec_recip, pack) against its 1.0 twin (vec_op.cpp: copy_tile, recip_tile / SDPA's first-column
reciprocal, pack_tile) on the same inputs, through compare.py op. Same harness, judge and negative-control rule as
vec_op_tests.py (bit-exact; the run's sfpu class bound reported per case). Formats and modes are the traced ones
(evidence/op:llk2::vec_recip/apis_rows.json): ring SDPA / SDPA normalize_row_streaming (bf16, 16-bit Dest, Exact,
VectorMode::C), the text-encoder softmax (Float32 CBs, fp32 Dest, UnpackToDestFp32, Exact, RC), the VAE SDPA's
recip_block_inplace (Float32 CBs, fp32 Dest, Default unpack, first column); plus the matrix around them.

Usage: vec_recip_tests.py specs                    # (re)write compare/specs/vec_recip/*.json
       vec_recip_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt
       vec_recip_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]   # side A of A_DIR against side B of B_DIR
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...: DISABLE_SFPLOADMACRO, the plain sequences) or on the board
(bin/regen board run ...: the SFPLOADMACRO schedules).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vec_op_tests as V  # noqa: E402

V.SPECS = HERE / "compare" / "specs" / "vec_recip"
V.FN["recip"] = ({"VEC_RECIP": "1"}, lambda s0, s1: "1.0 / x0")
V.FN["recip_first_column"] = ({"VEC_RECIP_FIRST_COLUMN": "1"}, lambda s0, s1: "1.0 / x0")

FAST = {"VEC_RECIP_FAST": "1"}
EVEN = {"VEC_EVEN_COLUMNS": "1"}
LEFT, PACK, SRCA, UTD = V.LEFT, V.PACK, V.SRCA, V.UTD
APPROX = {"math_approx_mode": True}
EVEN_GOLDEN = (
    "torch.where(((torch.arange(256) % 32 < 16) & (torch.arange(256) % 2 == 0)).reshape(1, 1, 1, 256), 1.0 / x0, x0)"
)


def first_column(name, dtype, fp32_dest, a=None, b_defines=None, golden=EVEN_GOLDEN):
    """SDPA's recip_tile_first_column (1.0) against vec_recip<{.region = LeftFacesEvenColumns}> (2.0)."""
    n, spec = V.case(
        name, "recip_first_column", dtype, fp32_dest, a=a, b_fn="recip", b_defines={**EVEN, **(b_defines or {})}
    )
    spec["golden"] = golden
    return n, spec


CASES = dict(
    [
        # Traced: ring SDPA and SDPA normalize_row_streaming (recip_tile(0, VectorMode::C), bf16, 16-bit Dest).
        V.case("recip_bf16_d16_left_faces", "recip", "bfloat16", False, a_defines=LEFT),
        # Traced: the text-encoder softmax (recip_tile<FP32, Precise>, Float32 CBs, UnpackToDestFp32: copy .straight).
        V.case("recip_fp32_d32", "recip", "float32", True, a=UTD),
        # Traced: the VAE SDPA's recip_block_inplace (first column, Float32 CBs, fp32 Dest, Default unpack via SrcA).
        first_column("recip_fp32_d32_even_columns", "float32", True, b_defines=SRCA),
        # The matrix: every Exact algorithm in both Dest modes and regions, Fast, the pack thread, per-tile calls.
        V.case("recip_bf16_d16", "recip", "bfloat16", False),
        V.case("recip_bf16_d32", "recip", "bfloat16", True),
        V.case("recip_fp32_d32_left_faces", "recip", "float32", True, a=UTD, a_defines=LEFT),
        first_column("recip_bf16_d16_even_columns", "bfloat16", False),
        first_column("recip_bf16_d32_even_columns", "bfloat16", True),
        V.case("recip_fast_bf16_d16", "recip", "bfloat16", False, a_defines=FAST),
        V.case("recip_fast_fp32_d32_left_faces", "recip", "float32", True, a=UTD, a_defines={**FAST, **LEFT}),
        first_column("recip_fast_fp32_d32_even_columns", "float32", True, a=APPROX, b_defines={**SRCA, **FAST}),
        V.case("recip_bf16_d16_left_faces_pack", "recip", "bfloat16", False, a_defines=LEFT, b_defines=PACK),
        V.case("recip_fp32_d32_pack", "recip", "float32", True, a=UTD, b_defines=PACK),
        V.case(
            "recip_bf16_d16_left_faces_per_tile",
            "recip",
            "bfloat16",
            False,
            a_defines=LEFT,
            b_defines={"VEC_PER_TILE": "1"},
        ),
        # Negative controls: each must fail (bit-exact and the sfpu bound).
        V.case(
            "neg_recip_left_faces_missing",
            "recip",
            "bfloat16",
            False,
            a_defines=LEFT,
            b_defines={"VEC_LEFT_FACES": None},
        ),
        V.case("neg_recip_fast_vs_exact", "recip", "float32", True, a=UTD, b_defines=FAST),
        first_column(
            "neg_recip_even_vs_left_faces", "float32", True, b_defines={**SRCA, "VEC_EVEN_COLUMNS": None, **LEFT}
        ),
    ]
)


if __name__ == "__main__":
    V.CASES = CASES
    if len(sys.argv) >= 2 and sys.argv[1] == "specs":
        V.write_specs()
    elif len(sys.argv) >= 5 and sys.argv[1] == "cross":
        sys.exit(V.cross(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5:]))
    elif len(sys.argv) >= 3 and sys.argv[1] == "run":
        sys.exit(V.run(Path(sys.argv[2]), sys.argv[3:]))
    else:
        print(__doc__)
        sys.exit(2)
