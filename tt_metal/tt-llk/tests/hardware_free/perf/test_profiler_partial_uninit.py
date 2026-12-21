# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Hardware-free check of the L1_TO_L1 stats on a frame built with the profiler
loader's schema, where the thread column is categorical."""

import pandas as pd
import pytest
from helpers.llk_params import PerfRunType
from helpers.perf.schema import MARKER, MEAN, stat_column
from helpers.profiler import Profiler, ProfilerData, _stats_l1_to_l1


def _zone(thread, marker, marker_id, start, end):
    return [
        {
            "run_index": 0,
            "thread": thread,
            "type": event_type,
            MARKER: marker,
            "timestamp": timestamp,
            "data": 0,
            "marker_id": marker_id,
            "file": "perf.cpp",
            "line": 1,
        }
        for event_type, timestamp in (("ZONE_START", start), ("ZONE_END", end))
    ]


@pytest.mark.parametrize("uninit_thread", ["unpack", "pack"])
@pytest.mark.parametrize("sfpu", [False, True], ids=["three_trisc", "four_trisc"])
def test_l1_to_l1_uninit_on_one_thread_with_loader_schema(
    uninit_thread, sfpu, monkeypatch
):
    # The threads with no UNINIT zone are empty categories, not threads with zero zones.
    rows = (
        _zone("unpack", "TILE_LOOP", 1, 100, 105)
        + _zone("pack", "TILE_LOOP", 1, 155, 160)
        + _zone(uninit_thread, "UNINIT", 2, 170, 200)
    )
    if sfpu:
        monkeypatch.setattr(
            "helpers.profiler.TestConfig.KERNEL_COMPONENTS",
            ["unpack", "math", "pack", "sfpu"],
        )
        rows += _zone("sfpu", "TILE_LOOP", 1, 110, 150)
    frame = Profiler._dataframe(rows)
    assert isinstance(frame["thread"].dtype, pd.CategoricalDtype)

    result = _stats_l1_to_l1(ProfilerData(frame))
    prefix = PerfRunType.L1_TO_L1.name
    assert result[result[MARKER] == "UNINIT"].iloc[0][stat_column(prefix, MEAN)] == 30
    assert (
        result[result[MARKER] == "TILE_LOOP"].iloc[0][stat_column(prefix, MEAN)] == 60
    )
