#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests of llk2::vec_silu on the vec driver: the 2.0 kernel (compare/kernels/compute/vec_op_llk2.cpp with
VEC_SILU: copy, vec_silu, pack) against its 1.0 twin (vec_op.cpp: copy_tile, silu_tile after silu_tile_init, pack_tile)
on the same inputs, through compare.py op. Same harness, judge and negative-control rule as vec_op_tests.py
(bit-exact; the run's sfpu class bound reported per case). Formats and modes are the traced ones
(evidence/op:llk2::vec_silu/apis_rows.json): the unary kernel (Float32 CBs, fp32 Dest, UnpackToDestFp32), the VAE
layernorms (fp32 Dest, Default unpack: bf16 input and Float32 intermediates through SrcA), layer_norm f576afb0 (bf16,
16-bit Dest, math_approx_mode); plus the matrix around them (wide inputs for exp's overflow and underflow lanes,
LeftFaces, the pack thread, per-tile calls).

Usage: vec_silu_tests.py specs                    # (re)write compare/specs/vec_silu/*.json
       vec_silu_tests.py run OUT_DIR [CASE ...]   # run every case (or the named ones); summary in OUT_DIR/summary.txt
       vec_silu_tests.py cross OUT_DIR A_DIR B_DIR [CASE ...]   # side A of A_DIR against side B of B_DIR
Run under ttsim (tools/llk2_regen/ttsim_env.sh bh -- ...) or on the board (bin/regen board run ...).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import vec_op_tests as V  # noqa: E402

V.SPECS = HERE / "compare" / "specs" / "vec_silu"
V.FN["silu"] = ({"VEC_SILU": "1"}, lambda s0, s1: "torch.nn.functional.silu(x0)")
V.FN["recip"] = ({"VEC_RECIP": "1"}, lambda s0, s1: "1.0 / x0")

LEFT, PACK, SRCA, UTD = V.LEFT, V.PACK, V.SRCA, V.UTD
APPROX = {"math_approx_mode": True}


def wide(name, *args, **kw):
    """A case on uniform(-100, 100) inputs: e^-x overflows (x < -88.7) and underflows (x > 87.3) in some lanes."""
    n, spec = V.case(name, *args, **kw)
    spec["inputs"][0] = {**spec["inputs"][0], "dist": "uniform", "params": {"lo": -100.0, "hi": 100.0}}
    return n, spec


CASES = dict(
    [
        # Traced: unary_eltwise_sfpu (Float32 CBs, fp32 Dest, UnpackToDestFp32: copy .straight).
        V.case("silu_fp32_d32", "silu", "float32", True, a=UTD),
        # Traced: the VAE layernorms (fp32 Dest, Default unpack): Float32 intermediates through SrcA, and bf16.
        V.case("silu_fp32_d32_srca", "silu", "float32", True, b_defines=SRCA),
        V.case("silu_bf16_d32", "silu", "bfloat16", True),
        # Traced: layer_norm f576afb0 (bf16, 16-bit Dest, math_approx_mode = true: 1.0 runs the same exact silu).
        V.case("silu_bf16_d16_approx", "silu", "bfloat16", False, a=APPROX),
        # The matrix: 16-bit Dest without APPROX, wide inputs in both Dest modes, LeftFaces, pack thread, per tile.
        V.case("silu_bf16_d16", "silu", "bfloat16", False),
        wide("silu_fp32_d32_wide", "silu", "float32", True, a=UTD),
        wide("silu_bf16_d16_wide", "silu", "bfloat16", False),
        V.case("silu_fp32_d32_left_faces", "silu", "float32", True, a=UTD, a_defines=LEFT),
        V.case("silu_bf16_d16_left_faces", "silu", "bfloat16", False, a_defines=LEFT),
        V.case("silu_fp32_d32_pack", "silu", "float32", True, a=UTD, b_defines=PACK),
        V.case("silu_bf16_d16_pack", "silu", "bfloat16", False, b_defines=PACK),
        V.case("silu_bf16_d16_per_tile", "silu", "bfloat16", False, b_defines={"VEC_PER_TILE": "1"}),
        # Negative controls: each must fail (bit-exact and the sfpu bound).
        V.case(
            "neg_silu_left_faces_missing",
            "silu",
            "bfloat16",
            False,
            a_defines=LEFT,
            b_defines={"VEC_LEFT_FACES": None},
        ),
        V.case("neg_silu_vs_recip", "silu", "float32", True, a=UTD, b_fn="recip"),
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
