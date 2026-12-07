# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
)
from helpers.param_config import parametrize
from quasar.test_sfpu_binop_scalar_quasar import (
    _FLOAT_OPS,
    _FLOAT_ROUTES,
    _INT32_OPS,
    _INT32_SCALARS,
    _INT32_VARIANTS,
    _SCALAR,
    _run_sfpu_binop_scalar_quasar,
)

# Four tiles: both Dest widths hold them in one section, so the loop times the scalar binop
# rather than a Dest bank change.
PERF_INPUT_DIMENSIONS = (64, 64)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    format_variant=_FLOAT_ROUTES,
    mathop=_FLOAT_OPS,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_binop_scalar_quasar(
    perf_report,
    format_variant,
    mathop,
    run_types,
    loop_factor,
    is_perf,
):
    """add/sub/mul/div/rsub_unary_tile on every producer route the functional sweep runs."""
    _run_sfpu_binop_scalar_quasar(
        format_variant,
        mathop,
        _SCALAR,
        input_dimensions=PERF_INPUT_DIMENSIONS,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    format_variant=_INT32_VARIANTS,
    mathop=_INT32_OPS,
    scalar=_INT32_SCALARS[:1],
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_binop_scalar_int32_quasar(
    perf_report,
    format_variant,
    mathop,
    scalar,
    run_types,
    loop_factor,
    is_perf,
):
    """add/sub_unary_tile_int32. The scalar does not change the instruction stream."""
    _run_sfpu_binop_scalar_quasar(
        format_variant,
        mathop,
        scalar,
        input_dimensions=PERF_INPUT_DIMENSIONS,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
