# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the profiler's 16-bit marker id collision rule (helpers/profiler.py).

Run: pytest test_profiler_marker_collision.py
"""

import pytest
from helpers.profiler import Profiler, ProfilerFullMarker

_FILE = "tests/sources/fused_tests/conv_two_stage_PACK_ISOLATE.cpp"


def _marker(name, line, file=_FILE, id=40559):
    return ProfilerFullMarker(marker=name, file=file, line=line, id=id)


def test_same_zone_name_in_one_file_may_share_an_id():
    # The fused pipeline emits one TILE_LOOP per stage; the report groups them by name.
    seen = {40559: _marker("TILE_LOOP", 69)}

    Profiler._assert_no_collision(seen, _marker("TILE_LOOP", 114))


def test_different_zone_names_sharing_an_id_fail():
    seen = {40559: _marker("TILE_LOOP", 69)}

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError, match="Hash collision"
    ):
        Profiler._assert_no_collision(seen, _marker("INIT", 40))


def test_same_name_in_different_files_fails():
    seen = {40559: _marker("TILE_LOOP", 69)}

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        AssertionError, match="Hash collision"
    ):
        Profiler._assert_no_collision(seen, _marker("TILE_LOOP", 69, file="other.cpp"))
