# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_quasar, skip_for_wormhole
from helpers.param_config import parametrize
from helpers.perf.blaze import PERF_MEASUREMENT_AXES
from test_topk_xl_halves import _run

pytestmark = [skip_for_wormhole, skip_for_quasar]


def _perf_kwargs(perf_report, run_types, loop_factor, is_perf):
    return dict(
        is_perf=is_perf,
        perf_report=perf_report,
        run_types=run_types,
        loop_factor=loop_factor,
    )


# Copy, stamp and _topk_xl_local_sort_ool_<K> of two chunks.
@pytest.mark.perf
@parametrize(K=[512, 1024], **PERF_MEASUREMENT_AXES)
def test_perf_topk_xl_halves_local_sort(
    perf_report, K, run_types, loop_factor, is_perf
):
    _run(
        "local_sort",
        k=K,
        num_chunks=2,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )


# The whole 2048 build on one core: halves (two 1024 sorts, two half_preps, combine_halves) or
# quarters (four 512 sorts, two combine_quarters, combine_halves).
@pytest.mark.perf
@parametrize(
    mode=["halves", "quarters"],
    ascending=[True, False],
    **PERF_MEASUREMENT_AXES,
)
def test_perf_topk_xl_halves_combine(
    perf_report, mode, ascending, run_types, loop_factor, is_perf
):
    _run(
        mode,
        ascending=ascending,
        **_perf_kwargs(perf_report, run_types, loop_factor, is_perf),
    )
