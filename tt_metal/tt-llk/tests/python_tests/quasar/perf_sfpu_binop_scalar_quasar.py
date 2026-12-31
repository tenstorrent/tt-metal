# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR_4_TRISC,
)
from helpers.param_config import (
    parametrize,
    quasar_sfpu_variant_axes,
    select_quasar_sfpu_variant,
)
from quasar.test_sfpu_binop_scalar_quasar import (
    _FLOAT_OPS,
    _FLOAT_ROUTES,
    _INPUT_DIMENSIONS,
    _INT32_OPS,
    _INT32_SCALARS,
    _INT32_VARIANTS,
    _SCALAR,
    _run_sfpu_binop_scalar_quasar,
)

# The four-tile block of the functional sweep: what Half sync holds with a 32-bit Dest, and half a
# section with a 16-bit Dest. Every pass still ends with a Dest-bank handoff, as in the Quasar
# unary SFPU perf.
PERF_INPUT_DIMENSIONS = _INPUT_DIMENSIONS[-1]


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **quasar_sfpu_variant_axes(_FLOAT_ROUTES),
    mathop=_FLOAT_OPS,
    input_dimensions=[PERF_INPUT_DIMENSIONS],
    run_types=PERF_RUN_TYPES_QUASAR_4_TRISC,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_binop_scalar_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    mathop,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    """add/sub/mul/div/rsub_unary_tile on every producer route the functional sweep runs."""
    _run_sfpu_binop_scalar_quasar(
        select_quasar_sfpu_variant(_FLOAT_ROUTES, formats, dest_acc, unpack_to_dest),
        mathop,
        _SCALAR,
        input_dimensions=input_dimensions,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **quasar_sfpu_variant_axes(_INT32_VARIANTS),
    mathop=_INT32_OPS,
    scalar=_INT32_SCALARS[:1],
    input_dimensions=[PERF_INPUT_DIMENSIONS],
    run_types=PERF_RUN_TYPES_QUASAR_4_TRISC,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_binop_scalar_int32_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    mathop,
    scalar,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    """add/sub_unary_tile_int32. The scalar does not change the instruction stream."""
    _run_sfpu_binop_scalar_quasar(
        select_quasar_sfpu_variant(_INT32_VARIANTS, formats, dest_acc, unpack_to_dest),
        mathop,
        scalar,
        input_dimensions=input_dimensions,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
