# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""
Full pipeline performance test for BH fast-tilize (unpack + math + pack).

Formats, dest_acc and ct_dim come from test_fast_tilize_full.py, so every
perf point is also checked against a golden there. Only the dest_acc=No,
ct 2..8 rows overlap perf_unpack_tilize.py, which sweeps neither dest_acc nor
the wider rows.
"""

import pytest
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CONFIGURE_REMAP,
    LOOP_FACTOR,
    NUM_FACES,
    NUM_GUARD_TILES,
    REINIT_PER_ROW,
    TILE_COUNT,
    generate_input_dim,
)
from test_fast_tilize_full import (
    FAST_TILIZE_CT_DIMS,
    FAST_TILIZE_DEST_ACC,
    FAST_TILIZE_FORMATS,
    FAST_TILIZE_REINIT_PER_ROW_SWEEP,
)

SAME_FORMATS = [f for f in FAST_TILIZE_FORMATS if f.input_format == f.output_format]
CROSS_FORMATS = [f for f in FAST_TILIZE_FORMATS if f not in SAME_FORMATS]


# ---------------------------------------------------------------------------
# Same-format: every functional ct_dim (1x1 … 1x64), both dest_acc modes
# ---------------------------------------------------------------------------
@pytest.mark.perf
@skip_for_wormhole
@skip_for_quasar
@parametrize(
    formats=SAME_FORMATS,
    dest_acc=FAST_TILIZE_DEST_ACC,
    rt_dim=[1],
    ct_dim=FAST_TILIZE_CT_DIMS,
    loop_factor=[32],
)
def test_perf_fast_tilize(perf_report, formats, dest_acc, rt_dim, ct_dim, loop_factor):
    # Width 1 uses standard tilize fallback — not representative of fast path
    if ct_dim < 2:
        pytest.skip("ct_dim < 2 uses standard tilize fallback")

    _run_fast_tilize_perf(perf_report, formats, dest_acc, rt_dim, ct_dim, loop_factor)


# ---------------------------------------------------------------------------
# Cross-format output: the rest of the functional format list
# ---------------------------------------------------------------------------
@pytest.mark.perf
@skip_for_wormhole
@skip_for_quasar
@parametrize(
    formats=CROSS_FORMATS,
    dest_acc=FAST_TILIZE_DEST_ACC,
    rt_dim=[1],
    ct_dim=[2, 4, 8],
    loop_factor=[32],
)
def test_perf_fast_tilize_bfp(
    perf_report, formats, dest_acc, rt_dim, ct_dim, loop_factor
):
    _run_fast_tilize_perf(perf_report, formats, dest_acc, rt_dim, ct_dim, loop_factor)


# ---------------------------------------------------------------------------
# Per-row init -> row -> uninit cycle (pool2d), default and skip-remap init
# ---------------------------------------------------------------------------
@pytest.mark.perf
@skip_for_wormhole
@skip_for_quasar
@parametrize(**FAST_TILIZE_REINIT_PER_ROW_SWEEP, loop_factor=[32])
def test_perf_fast_tilize_reinit_per_row(
    perf_report, formats, dest_acc, ct_dim, configure_remap, loop_factor
):
    _run_fast_tilize_perf(
        perf_report,
        formats,
        dest_acc,
        1,
        ct_dim,
        loop_factor,
        reinit_per_row=True,
        configure_remap=configure_remap,
    )


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------
def _run_fast_tilize_perf(
    perf_report,
    formats,
    dest_acc,
    rt_dim,
    ct_dim,
    loop_factor,
    reinit_per_row=False,
    configure_remap=True,
):
    tile_count = rt_dim * ct_dim
    dimensions = (rt_dim * 32, ct_dim * 32)

    configuration = PerfConfig(
        "sources/fast_tilize_bh_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            REINIT_PER_ROW(reinit_per_row),
            CONFIGURE_REMAP(configure_remap),
        ],
        runtimes=[
            generate_input_dim(dimensions, dimensions),
            TILE_COUNT(tile_count),
            LOOP_FACTOR(loop_factor),
            NUM_FACES(4),
            NUM_GUARD_TILES(0),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count,
            tile_count_res=tile_count,
        ),
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    configuration.run(perf_report)
