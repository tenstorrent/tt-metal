# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from models.demos.deepseek_v3_d_p.analysis.dsv41.ops import (
    Bounds,
    Work,
    cache,
    dense,
    history,
    mhc,
    moe,
    sdpa,
    selection,
    unpack_keys,
)


def test_units_and_gaps():
    # Two HiFi2 passes on a 1 GHz core, two directed 25 GB/s links.
    work = Work(4096, 512, 1024, 200, fidelity=2, missing=("setup",))
    bounds = work.bounds(cores=1, ghz=1)
    assert bounds == Bounds(2, 3, 4)
    assert bounds.ideal_ns == 4
    assert Work(missing=("host lookup",)).bounds() is None
    assert Work().bounds().ideal_ns == 0


def test_grouped_projection():
    # Two groups, each reads two BFP8 tiles and one BFP4 tile.
    assert dense(33, 1, 1, groups=2, weight="bfp4") == Work(132, 5504, 8192, fidelity=2)


def test_fused_residual():
    before = mhc(32)
    after = mhc(32, residual=True)
    assert after.flops == before.flops == 31457280
    # 640 BF16 stream tiles, 640 FP32 weight tiles, 160 FP32 scale tiles,
    # one FP32 mix tile. The residual reads 160 more BF16 branch tiles.
    assert (before.read_bytes, before.write_bytes) == (4591616, 331776)
    assert (after.read_bytes, after.write_bytes) == (4919296, 1642496)


def test_served_and_working_formats():
    assert cache(80, 320).write_bytes == 143360
    assert cache(0, 0) == history(0, 32) == Work()
    keys = unpack_keys(32)
    assert (keys.read_bytes, keys.write_bytes) == (6144, 4352)
    gathered = history(2, 4)
    assert (gathered.read_bytes, gathered.write_bytes, gathered.fabric_bytes) == (2048, 2560, 1920)


def test_visible_pairs():
    # 1+2+3+4 window, 0+1+1+2 selected pairs. No second causal halving.
    assert sdpa(4, 0, sparse=False, heads=1).flops == 20480
    assert sdpa(4, 0, sparse=True, heads=1).flops == 28672
    fresh = sdpa(2, 1024, sparse=True, heads=1)
    assert fresh.flops == 2621440
    assert sdpa(2, 1024, sparse=True, heads=1, unique_rows=513).read_bytes - fresh.read_bytes == 320


def test_search():
    plain = selection(4, 0, ring=2, keys=64)
    score = plain["ring_indexer_score"]
    assert (score.flops, score.fabric_bytes, score.write_bytes) == (32768, 4352, 4096)
    assert plain["topk_large_indices"].read_bytes == 4096
    long = selection(32, 524256)
    # 8,192 BF16 block maxima and 16,384 candidate scores per row.
    assert long["topk_large_indices"].read_bytes == 1572864
    assert long["topk_large_indices"].write_bytes == 65536


def test_fused_moe():
    # One home token routes two hits locally. One incoming token also hits both.
    costs = moe(1, [2, 2, 0], remote_out=4, remote_in=2, dispatch_in=1, tp=1)
    assert costs["moe_head"].flops == 74711040
    assert costs["moe_head"].fabric_bytes == 0
    assert costs["sparse_dispatch_2d"].fabric_bytes == 10240
    expert = costs["routed_experts_combine"]
    # Two active sets of 3 BFP4 matrices (19,906,560 B each), two input rows.
    assert (expert.flops, expert.read_bytes, expert.write_bytes) == (283115520, 39833600, 10240)
    assert expert.fabric_bytes == 41088
    assert costs["moe_tail"].fabric_bytes == 0
    balanced = moe(160, [80] * 12, remote_out=930, remote_in=930)
    assert balanced["moe_head"].fabric_bytes == 9830400
    assert balanced["moe_tail"].fabric_bytes == 1228800


@pytest.mark.parametrize(
    "invalid",
    [
        lambda: dense(0, 2, 3),
        lambda: dense(2, 2, 3, x="fp8"),
        lambda: dense(2, 2, 3, fidelity=5),
        lambda: Work(read_bytes=-1),
        lambda: Work().bounds(ghz=float("nan")),
        lambda: Work().bounds(links=0),
        lambda: sdpa(1, 0, sparse=True, unique_rows=1),
        lambda: selection(32, 128, keys=64),
        lambda: moe(1, [1], remote_out=6, remote_in=0),
        lambda: moe(1, [2], remote_out=4, remote_in=0),
        lambda: history(True, 1),
    ],
    ids=[
        "empty",
        "format",
        "fidelity",
        "negative",
        "clock",
        "links",
        "union",
        "truncated",
        "imbalance",
        "duplicate",
        "bool",
    ],
)
def test_rejection(invalid):
    with pytest.raises(ValueError):
        invalid()
