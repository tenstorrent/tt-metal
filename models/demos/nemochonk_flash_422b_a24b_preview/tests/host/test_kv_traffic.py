# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Directed KV dispatch costs for B1, X ring, Y line and two links."""

import numpy as np
import pytest

from models.demos.nemochonk_flash_422b_a24b_preview.scripts.kv_traffic import dispatch_cost
from models.demos.nemochonk_flash_422b_a24b_preview.scripts.operation_cost import dsa_row_counts


@pytest.mark.parametrize(
    "destinations,path",
    [
        ([0], []),
        ([3], [(0, 1)]),
        ([12], [(0, 2), (4, 2), (8, 2)]),
        # One westbound copy, then the shorter vertical branch.
        ([0, 3, 7, 11, 15], [(0, 1), (3, 2), (7, 2), (11, 2)]),
        # Starting with Y saves the repeated vertical branches.
        ([12, 13, 15], [(0, 2), (4, 2), (8, 2), (12, 0), (12, 1)]),
    ],
)
def test_multicast_once_per_edge(destinations, path):
    # Global row zero is owned by chip 0 and hashes to lane 0.
    work = dispatch_cost(np.array([sum(1 << chip for chip in destinations)], dtype=np.uint16))
    links = np.zeros((16, 4, 2), dtype=int)
    for source, direction in path:
        links[source, direction, 0] = 1
    assert work["rows_by_link"] == links.tolist()
    assert work["hops"] == len(path)
    assert work["rows_per_packet"] == 10
    assert work["peak_link_bytes"] == (128 + 704 if path else 0)
    assert work["peak_dram_bytes"] == (1408 if 0 in destinations else 704)


@pytest.mark.parametrize("vk_only,width,capacity", [(False, 704, 10), (True, 576, 12)])
def test_packet_capacity_and_partial_slots(vk_only, width, capacity):
    # Pick rows owned by chip 0 on a single lane to exercise the partial
    # packet. Every row goes to chips 1 and 2 and follows the same links.
    keys = [i for i in range(160) if (i * 2654435761 >> 21) & 1]
    for count in (1, capacity - 1, capacity, capacity + 1, 2 * capacity, 2 * capacity + 1):
        masks = np.zeros(160, dtype=np.uint16)
        masks[keys[:count]] = (1 << 1) | (1 << 2)
        result = dispatch_cost(masks, scaled_fp8_vk=vk_only)
        assert result["row_bytes"] == width and result["page_stride"] == 704
        assert result["rows_per_packet"] == capacity
        assert result["peak_rows"] == count and result["lane"] == 1
        assert result["hops"] == 2 * count
        assert result["min_packets"] == (count + capacity - 1) // capacity
        assert result["peak_link_bytes"] == width * count + 128 * result["min_packets"]
        assert result["link_us"] == pytest.approx(result["peak_link_bytes"] / 25000)
        assert result["dram_us"] == pytest.approx(count * width / 512000)


@pytest.mark.parametrize("size,capacity", [(3104, 4), (6208, 8), (7232, 10), (16384, 12)])
def test_dispatch_uses_the_mesh_payload(size, capacity):
    result = dispatch_cost(np.full(160, 2, dtype=np.uint16), payload_bytes=size)
    assert result["rows_per_packet"] == capacity


def test_each_owner_and_both_lanes_across_processing_windows():
    # Every owner sends to its immediate east neighbor in the ring.
    keys = np.arange(2560 * 32)
    owner = keys // 160 % 16
    target = owner // 4 * 4 + (owner + 1) % 4
    lane = (keys * 2654435761 >> 21) & 1
    work = dispatch_cost((1 << target).astype(np.uint16))
    links = np.array(work["rows_by_link"])
    assert work["hops"] == len(keys) and not links[:, 1:, :].any()
    for chip in range(16):
        assert np.array_equal(links[chip, 0], np.bincount(lane[owner == chip], minlength=2))


def test_profile_counts_compact_rows_before_renumbering():
    ids = np.broadcast_to(np.arange(2048, dtype=np.int32), (16, 160, 2048))
    assert "dispatch" not in dsa_row_counts(ids, 2560)
    source = dsa_row_counts(ids, 512000, dispatch_payload=7232, scaled_fp8_vk=True)
    assert source["dispatch"]["rows_per_packet"] == 12
    assert source["global_distinct"] == 2048
    # 16 destinations for each distinct row, 15 remote tree edges.
    assert source["dispatch"]["hops"] == 2048 * 15


def test_dispatch_rejects_invalid_requests(expect_error):
    for requests in (np.zeros(8, dtype=np.uint16), np.ones((1, 1), dtype=np.uint16), np.ones(1, dtype=np.int16)):
        with expect_error(ValueError, "destination masks"):
            dispatch_cost(requests)
    with expect_error(ValueError, "fabric payload"):
        dispatch_cost(np.ones(1, dtype=np.uint16), payload_bytes=767)
    for kw in (dict(dram_gbs=0), dict(link_gbs=-1), dict(dram_gbs=np.nan), dict(link_gbs=np.inf)):
        with expect_error(ValueError, "positive bandwidths"):
            dispatch_cost(np.ones(1, dtype=np.uint16), **kw)


def test_dsa_representatives_require_the_full_stage_pair(expect_error):
    from models.demos.nemochonk_flash_422b_a24b_preview.tests.perf.dsa_data import representatives
    from models.demos.nemochonk_flash_422b_a24b_preview.tt.model_config import FlashConfig

    # A single hot chip need not make the whole layer the most expensive.
    # Ties split by layer, regardless of the order the ranks finish.
    counts = {i: [100] * 16 for i in reversed(FlashConfig.DSA_LAYERS)}
    counts[48][0] = 500
    counts[32] = [150] * 16
    assert representatives(counts) == {"median": 27, "max": 32}
    counts[3].pop()
    with expect_error(ValueError, "16 chip counts"):
        representatives(counts)
    del counts[3]
    with expect_error(ValueError, "12 DSA layers"):
        representatives(counts)
