# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only: chunk boundaries, prefix buckets and the 12-rank pipeline split. No device.

  * prefix_slabs / prefix_buckets: the compiled shapes (pow2 buckets; PERF_GAPS P12), the 32-slab cap at
    163840 / 5120 (every chunk starting at >= 81920 reads the full 32-slab prefix, reports/07 section 7);
  * activation_planes: the D2D payload at a pipeline boundary carries the hidden + the pre-FFN of up to `lookahead`
    previous layers (the next rank's index queries read layer l-2's pre-FFN);
  * the production layer split (12 ranks, Quad2: c02u08 L0-19, c03u08 L20-43, c03u02 L44-67) and the 4-rank
    single-galaxy CI split (L0-19), through the common runner's compute_layer_split.
"""

from __future__ import annotations

import pytest

from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.minimax_m4.reference import golden
from models.demos.minimax_m4.tt.chunked import prefix_buckets, prefix_slabs
from models.demos.minimax_m4.tt.runtime import activation_planes

PROD_COUNTS = "5,5,5,5,6,6,6,6,6,6,6,6"  # jobs/m4_pd_full_prefill_quad2_stream.sh COUNTS


def test_prefix_buckets_serving_shape():
    total = 163840 // 5120
    assert total == 32
    assert prefix_buckets(total) == [1, 2, 4, 8, 16, 32]
    for start in range(0, 163840, 5120):
        nslab = start // 5120 + 1
        s = prefix_slabs(nslab, total)
        assert s >= nslab and s in prefix_buckets(total)
        if start >= 81920:
            assert s == 32, f"chunk at {start} should read the full 32-slab prefix"


@pytest.mark.parametrize("mode", ["pow2", "exact", "full"])
def test_prefix_slabs_cover_prefix(mode):
    for total in (1, 3, 8, 12, 32):
        for n in range(1, total + 1):
            s = prefix_slabs(n, total, mode)
            assert n <= s <= total


def test_prefix_slabs_rejects_bad_input(expect_error):
    with expect_error(AssertionError, ""):
        prefix_slabs(0, 8)
    with expect_error(AssertionError, ""):
        prefix_slabs(1, 8, "bogus")


def test_activation_planes():
    assert [activation_planes(b) for b in (0, 1, 2, 3, 20, 44)] == [1, 2, 3, 3, 3, 3]
    assert activation_planes(5, lookahead=golden.load_config().lookahead) == 3


def test_production_split(monkeypatch):
    cfg = golden.load_config()
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", PROD_COUNTS)
    ranges = compute_layer_split(cfg.n_layers, 12)
    firsts = [a for a, _ in ranges]
    assert sum(n for _, n in ranges) == 68 and len(ranges) == 12
    hosts = [(ranges[4 * h][0], ranges[4 * h + 3][0] + ranges[4 * h + 3][1] - 1) for h in range(3)]
    assert hosts == [(0, 19), (20, 43), (44, 67)]
    assert firsts[1:] and all(activation_planes(b, cfg.lookahead) == 3 for b in firsts[1:])
    # the dense layers L0-3 all sit on rank 0 (one 5-layer stage: L0-3 dense + L4 MoE)
    assert ranges[0] == (0, 5) and not any(cfg.is_moe(l) for l in range(4)) and cfg.is_moe(4)


def test_single_galaxy_split(monkeypatch):
    monkeypatch.setenv("PREFILL_PP_LAYER_COUNTS", "5,5,5,5")
    assert compute_layer_split(20, 4) == [(0, 5), (5, 5), (10, 5), (15, 5)]


def test_chunk_alignment_contract():
    """Chunk 5120 over SP8: 640 rows per chip, a multiple of the 16-token latent table entry and of the 4-token pool,
    and the slot length a multiple of the 128-token index_k entry (kv_chunk_table / kv_validation)."""
    cfg = golden.load_config()
    chunk, sp = 5120, 8
    cl = chunk // sp
    assert cl % 16 == 0 and cl % cfg.pool_ratio == 0 and chunk % cfg.block == 0
    assert 163840 % 128 == 0 and (163840 // cfg.pool_ratio) % 2048 == 0
