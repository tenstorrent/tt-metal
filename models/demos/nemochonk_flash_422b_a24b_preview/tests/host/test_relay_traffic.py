# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Count FP32 state on four SP lines, including the three-hop last→first handoff."""

import math

import numpy as np
import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.mesh_traffic import relay_traffic


@pytest.mark.parametrize("start", [0, 32, 640, 1312, 1920, 2560, 5120, 1048544])
def test_relay_owner_scatter_and_gather(start):
    first = start % 2560 // 640
    distance = [6, 4, 4, 6][first]
    expected = 4 * (48 + 9 + (9 if start else 0))
    # Twelve states complete a six-edge path on each line. Three heads
    # return to each owner. On a continuation they make the reverse trip too.
    hops = 4 * (12 * 6 + 3 * distance * (2 if start else 1))
    for width in (128, 64):
        row = relay_traffic(start, width)
        size = 128 * width * 4
        assert row["first_rank"] == first
        assert row["column_packets"] == [7232, 7232, 1920]
        assert row["packets_per_head"] == 3 * width // 32
        assert row["heads_per_line"] == {"entry": 9 if start else 0, "hop": 48, "final": 9}
        assert row["payload_bytes"] == expected * size
        assert row["packets"] == expected * 3 * width // 32
        assert row["hop_bytes"] == hops * size
        assert row["packet_hops"] == hops * 3 * width // 32
        peak = 11 if first in (0, 3) else 9
        assert row["peak_link_bytes"] == peak * size
        assert row["link_us"] == pytest.approx(peak * size / 25000)
        assert relay_traffic(start, width, link_gbs=12.5)["link_us"] == 2 * row["link_us"]


def test_relay_link_load_for_every_first_rank_and_offset():
    for start in range(0, 2560, 32):
        first = start // 640
        counts = np.array(relay_traffic(2560 + start, 64)["heads_per_link"])
        # Every rank advances six heads per lane. Each cut carries
        # the owner's return and the incoming state in opposite directions.
        assert counts.shape == (3, 2, 2)
        for cut in range(3):
            remote = 3 - cut if first <= cut else cut + 1
            assert counts[cut, 0].sum() == 12 + 3 * remote
            assert abs(int(counts[cut, 0, 0] - counts[cut, 0, 1])) <= 1
            assert np.array_equal(counts[cut, 0], counts[cut, 1])
    new = np.array(relay_traffic(0, 64)["heads_per_link"])
    assert new[:, 0].tolist() == [[10, 11], [9, 9], [7, 8]]
    assert (new[:, 1] == 6).all()


def test_relay_rejects_bad_geometry(expect_error):
    for start in (-32, 1, 32.0, True, 1 << 20):
        with expect_error(ValueError, "start"):
            relay_traffic(start, 64)
    for width in (True, 64.0, 32, 192):
        with expect_error(ValueError, "width"):
            relay_traffic(0, width)
    for rate in (0, -1, math.nan, math.inf):
        with expect_error(ValueError, "GB/s"):
            relay_traffic(0, 64, link_gbs=rate)
