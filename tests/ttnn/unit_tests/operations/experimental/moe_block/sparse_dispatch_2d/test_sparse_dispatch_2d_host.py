# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""sparse_dispatch_2d host math, no device: each port's input rings and output streams (C++ `wiring`) and the
group / pack defaults.

    pytest tests/ttnn/unit_tests/operations/experimental/moe_block/sparse_dispatch_2d/test_sparse_dispatch_2d_host.py
"""

import itertools

import pytest

import ttnn

moe_block_utils = ttnn._ttnn.operations.experimental.moe_block

MESHES = [(1, 2), (1, 4), (2, 2), (2, 4), (4, 2), (3, 5), (4, 4), (8, 4), (4, 8), (8, 1)]
WRAPS = list(itertools.product((False, True), repeat=2))
OPP = {"X+": "X-", "X-": "X+", "Y+": "Y-", "Y-": "Y+"}


def _cases():
    for (R, C), (tx, ty), L in itertools.product(MESHES, WRAPS, (1, 2)):
        yield R, C, tx, ty, L
    # Long lines stress the straight stream. A 16-chip ring table would exceed device local memory.
    for links in (1, 2):
        yield 2, 16, False, False, links
        yield 16, 2, False, False, links


def test_streams_land_in_inputs():
    """Every stream a port sends ends in an input ring of the port it names at the neighbour, and every input ring is
    fed by exactly one stream: the END protocol needs each ring's sender to exist and be unique."""
    for R, C, tx, ty, L in _cases():
        plan = moe_block_utils.mesh_plan_uniform(R, C, tx, ty, L)
        w = moe_block_utils.sparse_dispatch_2d_wiring(R, C, tx, ty, L)
        fed = {}
        for chip, ports in w.items():
            assert set(ports) == set(plan[chip]), (R, C, chip)
            for d, (ring_mask, streams) in ports.items():
                assert len(streams) == 3
                # A terminal link has a delivery fence but no synthetic END stream.
                assert ring_mask & ~7 == 0
                peer = tuple(plan[chip][d]["peer"])
                # Each outgoing link must have a matching incoming delivery fence.
                reverse = plan[peer][OPP[d]]
                assert tuple(reverse["peer"]) == chip and len(reverse["links"]) == len(plan[chip][d]["links"]) == L
                other = "Y" if d[0] == "X" else "X"
                turn_ring = 1 if d[1] == "+" else 2
                expected = [(d, 0), (other + "+", turn_ring), (other + "-", turn_ring)]
                for s, (on, target, ring) in enumerate(streams):
                    assert (target, ring) == expected[s]
                    assert on == int(target in plan[peer])
                    if not on:
                        continue
                    key = (peer, target, ring)
                    assert key not in fed, (R, C, key)
                    fed[key] = (chip, d)
        for chip, ports in w.items():
            for d, (ring_mask, _) in ports.items():
                for k in range(3):
                    assert bool((ring_mask >> k) & 1) == ((chip, d, k) in fed), (R, C, tx, ty, chip, d, k)


def test_ring_table_limit():
    # A line uses no table. The same 12-chip axis as a ring would need 8 KiB.
    for rows, cols in ((2, 12), (12, 2)):
        with pytest.raises(RuntimeError, match="chips per ring"):
            moe_block_utils.sparse_dispatch_2d_wiring(rows, cols, True, True, 1)


def test_defaults():
    # (on its own: 8 rows a group - in the MoE block its L1 plan picks the group; pack 2 when two rows fit a packet)
    assert moe_block_utils.sparse_dispatch_2d_defaults(7168, 7232) == (8, 1)
    assert moe_block_utils.sparse_dispatch_2d_defaults(12288, 12352) == (8, 1)
    assert moe_block_utils.sparse_dispatch_2d_defaults(4096, 8192) == (8, 2)
