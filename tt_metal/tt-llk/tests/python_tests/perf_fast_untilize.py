# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_quasar, skip_for_wormhole
from fast_untilize_common import (
    FAST_UNTILIZE_CT_DIMS,
    FAST_UNTILIZE_PERF_DEST_SYNC_MODES,
    FAST_UNTILIZE_RT_DIMS,
    FAST_UNTILIZE_SKIP_REMAP_CT_DIMS,
    FAST_UNTILIZE_SKIP_REMAP_FORMATS,
    FAST_UNTILIZE_TILE_C,
    FAST_UNTILIZE_TILE_R,
    FAST_UNTILIZE_WIDE_CT_DIMS,
    fast_untilize_dest_acc_modes,
    fast_untilize_formats,
    fast_untilize_wide_formats,
)
from helpers.llk_params import DestAccumulation
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CONFIGURE_REMAP,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_GUARD_TILES,
    TILE_COUNT,
    generate_input_dim,
)


def _run_perf_fast_untilize(
    perf_report,
    formats,
    dest_acc,
    rt_dim,
    ct_dim,
    dest_sync,
    loop_factor,
    configure_remap=True,
    allocate_src_b=True,
):
    tile_count = rt_dim * ct_dim
    dimensions = (rt_dim * FAST_UNTILIZE_TILE_R, ct_dim * FAST_UNTILIZE_TILE_C)

    configuration = PerfConfig(
        "sources/fast_untilize_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            generate_input_dim(dimensions, dimensions),
            DEST_SYNC(dest_sync),
            CONFIGURE_REMAP(configure_remap),
        ],
        runtimes=[
            TILE_COUNT(tile_count),
            LOOP_FACTOR(loop_factor),
            NUM_GUARD_TILES(0),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count if allocate_src_b else 0,
            tile_count_res=tile_count,
        ),
        compile_time_formats=True,
        dest_acc=dest_acc,
    )

    configuration.run(perf_report)


# Perf uses FAST_UNTILIZE_PERF_DEST_SYNC_MODES (Half only) instead of the
# functional Half and Full: the kernel runs its private fast region in half-sync
# mode for both, so Full would only repeat the Half measurement.
@pytest.mark.perf
@skip_for_wormhole
@skip_for_quasar
@parametrize(
    formats=fast_untilize_formats(),
    dest_acc=fast_untilize_dest_acc_modes,
    rt_dim=FAST_UNTILIZE_RT_DIMS,
    ct_dim=FAST_UNTILIZE_CT_DIMS,
    dest_sync=FAST_UNTILIZE_PERF_DEST_SYNC_MODES,
    loop_factor=[8, 32, 128],
)
def test_perf_fast_untilize(
    perf_report, formats, dest_acc, rt_dim, ct_dim, dest_sync, loop_factor
):
    _run_perf_fast_untilize(
        perf_report, formats, dest_acc, rt_dim, ct_dim, dest_sync, loop_factor
    )


# Shared sweep with test_fast_untilize_wide, minus Full dest_sync (see above).
@pytest.mark.perf
@skip_for_wormhole
@skip_for_quasar
@parametrize(
    formats=fast_untilize_wide_formats(),
    dest_acc=fast_untilize_dest_acc_modes,
    rt_dim=[1],
    ct_dim=FAST_UNTILIZE_WIDE_CT_DIMS,
    dest_sync=FAST_UNTILIZE_PERF_DEST_SYNC_MODES,
    loop_factor=[32],
)
def test_perf_fast_untilize_wide(
    perf_report, formats, dest_acc, rt_dim, ct_dim, dest_sync, loop_factor
):
    _run_perf_fast_untilize(
        perf_report,
        formats,
        dest_acc,
        rt_dim,
        ct_dim,
        dest_sync,
        loop_factor,
        allocate_src_b=False,
    )


# Shared sweep with test_fast_untilize_skip_remap, minus Full dest_sync (see
# above). Only the math INIT zone differs from test_perf_fast_untilize.
@pytest.mark.perf
@skip_for_wormhole
@skip_for_quasar
@parametrize(
    formats=FAST_UNTILIZE_SKIP_REMAP_FORMATS,
    dest_acc=[DestAccumulation.No],
    rt_dim=[1],
    ct_dim=FAST_UNTILIZE_SKIP_REMAP_CT_DIMS,
    dest_sync=FAST_UNTILIZE_PERF_DEST_SYNC_MODES,
    configure_remap=[False],
    loop_factor=[32],
)
def test_perf_fast_untilize_skip_remap(
    perf_report,
    formats,
    dest_acc,
    rt_dim,
    ct_dim,
    dest_sync,
    configure_remap,
    loop_factor,
):
    _run_perf_fast_untilize(
        perf_report,
        formats,
        dest_acc,
        rt_dim,
        ct_dim,
        dest_sync,
        loop_factor,
        configure_remap=configure_remap,
    )
