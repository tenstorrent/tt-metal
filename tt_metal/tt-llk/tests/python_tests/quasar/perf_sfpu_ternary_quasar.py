# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
)
from helpers.param_config import parametrize, quasar_sfpu_variant_axes, runtime
from quasar.test_sfpu_lerp_mac_quasar import (
    SFPU_LERP_MAC_MATHOPS,
)
from quasar.test_sfpu_lerp_mac_quasar import (
    get_valid_formats_dest_acc as get_valid_lerp_mac_formats_dest_acc,
)
from quasar.test_sfpu_lerp_mac_quasar import (
    test_sfpu_lerp_mac_quasar as run_sfpu_lerp_mac_quasar,
)
from quasar.test_sfpu_ternary_quasar import (
    PERF_SFPU_WHERE_TEST_CASES,
    PERF_SFPU_WHERE_VECTOR_MODES,
    SFPU_WHERE_INPUT_DIMENSIONS,
    SFPU_WHERE_SEPARATE_OUT_TILE,
    get_valid_formats_dest_acc,
    get_valid_int32_formats,
)
from quasar.test_sfpu_ternary_quasar import (
    test_sfpu_ternary_int32_quasar as run_sfpu_where_int32_quasar,
)
from quasar.test_sfpu_ternary_quasar import (
    test_sfpu_ternary_quasar as run_sfpu_where_quasar,
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **quasar_sfpu_variant_axes(get_valid_formats_dest_acc()),
    test_case=PERF_SFPU_WHERE_TEST_CASES,
    vector_mode=PERF_SFPU_WHERE_VECTOR_MODES,
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_ternary_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    test_case,
    vector_mode,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_sfpu_where_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        test_case,
        vector_mode,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **quasar_sfpu_variant_axes(get_valid_formats_dest_acc()),
    test_case=PERF_SFPU_WHERE_TEST_CASES,
    vector_mode=PERF_SFPU_WHERE_VECTOR_MODES,
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_ternary_out_tile_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    test_case,
    vector_mode,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_sfpu_where_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        test_case,
        vector_mode,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        out_tile=SFPU_WHERE_SEPARATE_OUT_TILE,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **quasar_sfpu_variant_axes(get_valid_int32_formats()),
    test_case=PERF_SFPU_WHERE_TEST_CASES,
    vector_mode=PERF_SFPU_WHERE_VECTOR_MODES,
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_ternary_int32_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    test_case,
    vector_mode,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_sfpu_where_int32_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        test_case,
        vector_mode,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **quasar_sfpu_variant_axes(get_valid_int32_formats()),
    test_case=PERF_SFPU_WHERE_TEST_CASES,
    vector_mode=PERF_SFPU_WHERE_VECTOR_MODES,
    input_dimensions=runtime(SFPU_WHERE_INPUT_DIMENSIONS),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_ternary_int32_out_tile_quasar(
    perf_report,
    formats,
    dest_acc,
    unpack_to_dest,
    test_case,
    vector_mode,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_sfpu_where_int32_quasar(
        formats,
        dest_acc,
        unpack_to_dest,
        test_case,
        vector_mode,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        out_tile=SFPU_WHERE_SEPARATE_OUT_TILE,
    )


# The float ternary ops (addcmul, addcdiv, lerp, mac, snake_beta) that Wormhole/Blackhole time in
# test_perf_sfpu_ternary, over the functional sweep of test_sfpu_lerp_mac_quasar.
@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    mathop=SFPU_LERP_MAC_MATHOPS,
    **quasar_sfpu_variant_axes(get_valid_lerp_mac_formats_dest_acc()),
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_sfpu_lerp_mac_quasar(
    perf_report,
    mathop,
    formats,
    dest_acc,
    unpack_to_dest,
    run_types,
    loop_factor,
    is_perf,
):
    run_sfpu_lerp_mac_quasar(
        mathop,
        formats,
        dest_acc,
        unpack_to_dest,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
