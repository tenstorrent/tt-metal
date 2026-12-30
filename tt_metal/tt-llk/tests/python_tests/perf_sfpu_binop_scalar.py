# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""
MATH_ISOLATE (and full run-type) perf for the unary-with-scalar binops of
llk::sfpu::BinopScalar:

  add  -> out = x + s
  sub  -> out = x - s
  mul  -> out = x * s
  div  -> out = x * (1/d), floating point only
  rsub -> out = s - x

They are unary-with-scalar (one Dest tile + a 32-bit scalar), so they run through
a dedicated shared functional/perf source that calls BinopScalar directly. The
cycles/tile number lands in the TILE_LOOP row of the .post.csv as
mean(MATH_ISOLATE), and the math ELF size is TEXT_SIZE(MATH_ISOLATE).
"""

import pytest
from helpers.format_config import DataFormat
from helpers.llk_params import MathOperation
from helpers.param_config import input_output_formats, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_sfpu_binop_scalar import (
    SFPU_BINOP_SCALAR_INT_SWEEP,
    SFPU_BINOP_SCALAR_SWEEP,
    _run_sfpu_binop_scalar,
)

_PERF_AXES = dict(
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[16],
    # Retained as a schema-v3 catalog column; the kernel uses 8 iterations per face.
    iterations=[32],
    input_dimensions=[[128, 64]],  # tile_cnt: 8
    is_perf=[True],
)


@pytest.mark.perf
@parametrize(**SFPU_BINOP_SCALAR_SWEEP, **_PERF_AXES)
def test_perf_sfpu_binop_scalar(
    perf_report,
    formats,
    dest_acc,
    mathop,
    vector_mode,
    loop_factor,
    iterations,
    input_dimensions,
    run_types,
    is_perf,
):
    # ScalarDiv encodes the host reciprocal. A divisor of 0.5 preserves the old
    # perf catalog's 2.0f value_bits key and therefore its regression baseline.
    scalar = 0.5 if mathop == MathOperation.ScalarDiv else 2.0
    _run_sfpu_binop_scalar(
        formats,
        dest_acc,
        mathop,
        scalar=scalar,
        vector_mode=vector_mode,
        input_dimensions=input_dimensions,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        iterations=iterations,
    )


# UInt32 runs the same instructions as Int32, and only the wide scalar needs every constant Mul loads.
_INT_PERF_SWEEP = {
    **SFPU_BINOP_SCALAR_INT_SWEEP,
    "formats": input_output_formats([DataFormat.Int32]),
    "scalar": SFPU_BINOP_SCALAR_INT_SWEEP["scalar"][-1:],
}


@pytest.mark.perf
@parametrize(**_INT_PERF_SWEEP, **_PERF_AXES)
def test_perf_sfpu_binop_scalar_int(
    perf_report,
    formats,
    dest_acc,
    mathop,
    scalar,
    loop_factor,
    iterations,
    input_dimensions,
    run_types,
    is_perf,
):
    _run_sfpu_binop_scalar(
        formats,
        dest_acc,
        mathop,
        scalar=scalar,
        input_dimensions=input_dimensions,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
        iterations=iterations,
    )
