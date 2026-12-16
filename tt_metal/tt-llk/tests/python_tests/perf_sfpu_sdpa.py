# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.param_config import parametrize
from helpers.perf.blaze import PERF_MEASUREMENT_AXES
from test_sfpu_sdpa import (
    CORRECTION_DEST_SYNCS,
    CORRECTION_SCALE_BF16_VALUES,
    Precision,
    _run_sfpu_sdpa,
    _run_sfpu_sdpa_correction,
    _variants,
)


@pytest.mark.perf
@parametrize(
    variant=_variants(),
    precision=list(Precision),
    **PERF_MEASUREMENT_AXES,
)
def test_perf_sfpu_sdpa(
    perf_report, variant, precision, run_types, loop_factor, is_perf
):
    _run_sfpu_sdpa(
        variant,
        precision,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.perf
@parametrize(
    precision=list(Precision),
    dest_sync=list(CORRECTION_DEST_SYNCS),
    scale_bf16=list(CORRECTION_SCALE_BF16_VALUES),
    **PERF_MEASUREMENT_AXES,
)
def test_perf_sfpu_sdpa_correction(
    perf_report, precision, dest_sync, scale_bf16, run_types, loop_factor, is_perf
):
    _run_sfpu_sdpa_correction(
        precision,
        dest_sync,
        scale_bf16,
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )
