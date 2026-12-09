# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the S1 table contract (IDX S1 audit A-2): S1 reads ``table[row0 + lane]`` (the iqr tile row), so the host stages the lane rows by GLOBAL lane row.
A pair-local table (lane ``b`` at row ``b``) with ``row0 > 0`` reads scratch pages without any error: the scores of the lane are the scratch page's, not its keys'.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_idx_s1_table_contract.py
"""

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn import idx_pool as ip
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import BLOCKS, SCRATCH

N = 16  # table row width (pages per lane)


def lanes_pages(lanes, seed=0):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(np.arange(1, 1 + lanes * 6))
    return [perm[b * 6 : (b + 1) * 6].tolist() for b in range(lanes)]


def violation(fn, *a, **k):
    with pytest.raises(ValueError) as e:  # allow-pytest.raises: no repo-level fixture under --confcutdir
        fn(*a, **k)
    return str(e.value)


@pytest.mark.parametrize("row0,lanes", [(0, 1), (0, 8), (8, 4), (16, 16), (24, 8), (31, 1)])
def test_global_row_table_passes_the_contract(row0, lanes):
    lp = lanes_pages(lanes)
    t = ip.stage_table(lp, row0=row0, n=N)
    ip.check_table_rows(t, lp, row0=row0)
    assert (t[:row0] == SCRATCH).all() and (t[row0 + lanes :] == SCRATCH).all(), "rows outside the launch are scratch"


@pytest.mark.parametrize("row0", [1, 8, 16, 24])
def test_pair_local_table_is_refused_with_row0(row0):
    lp = lanes_pages(4)
    local = ip.stage_table(lp, row0=0, n=N)  # the lane rows of a pair-local table
    msg = violation(ip.check_table_rows, local, lp, row0=row0)
    assert "pair-local" in msg and f"row {row0}" in msg
    ip.check_table_rows(local, lp, row0=0)  # row0 == 0: the two conventions agree


def test_pair_local_table_reads_scratch_silently_without_the_check():
    """The failure the assert exists for: the reference scorer through ``table[row0 + lane]`` of a pair-local table is the scratch page's scores."""
    rng = np.random.default_rng(1)
    pool = ip.IdxPool(1 + 4 * 6)
    pool.k[1:] = ip.bf16(rng.standard_normal(pool.k[1:].shape))
    pool.k[SCRATCH] = ip.bf16(rng.standard_normal(pool.k[SCRATCH].shape))
    lp = lanes_pages(4, seed=3)
    q, gate, row0 = rng.standard_normal((4, 128)), np.full(4, 128**-0.5), 8
    width = 6 * BLOCKS
    good = ip.stage_table(lp, row0=row0, n=N)
    local = ip.stage_table(lp, row0=0, n=N)
    for lane in range(4):
        right = ip.score_paged(pool, good[row0 + lane], q, gate, live=width, width=width)
        wrong = ip.score_paged(pool, local[row0 + lane], q, gate, live=width, width=width)
        assert not np.array_equal(right, wrong), "pair-local staging must change the scores (else the test is vacuous)"
        scratch_only = ip.score_paged(pool, np.full(N, SCRATCH), q, gate, live=width, width=width)
        assert np.array_equal(wrong, scratch_only), "a pair-local table at row0 > 0 reads the scratch page only"


def test_stage_table_bounds():
    assert "exceed" in violation(ip.stage_table, lanes_pages(4), row0=30, n=N)
    assert "pages" in violation(ip.stage_table, [list(range(1, 20))], row0=0, n=N)
