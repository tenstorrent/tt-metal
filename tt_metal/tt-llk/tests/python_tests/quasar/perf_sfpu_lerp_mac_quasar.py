# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import PERF_LOOP_FACTOR_QUASAR, PERF_RUN_TYPES_QUASAR
from helpers.param_config import parametrize
from quasar.test_sfpu_lerp_mac_quasar import (
    SFPU_LERP_MAC_MATHOPS,
    get_valid_formats_dest_acc,
)
from quasar.test_sfpu_lerp_mac_quasar import (
    test_sfpu_lerp_mac_quasar as run_sfpu_lerp_mac_quasar,
)

_PERF_AXES = dict(
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    mathop=SFPU_LERP_MAC_MATHOPS,
    formats_dest_acc=get_valid_formats_dest_acc(),
    **_PERF_AXES,
)
def test_perf_sfpu_lerp_mac_quasar(
    perf_report, mathop, formats_dest_acc, run_types, loop_factor, is_perf
):
    run_sfpu_lerp_mac_quasar(
        mathop,
        formats_dest_acc,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
