# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU, no device (D-796, K-E at 64 rows): the host models of the multi-tile drafter ops (``draft_walk`` 64-word output, ``draft_ring`` 64 rows, ``head_shuffle`` / ``dyn_conv`` 2 tile rows) at B = 8 x R = 8, and the
flag-off identity (32-row geometries keep their 32-word walk row). The kernels against these models: ``tests/{draft_walk,draft_ring,head_shuffle,draft_conv}_sim.py`` (ttsim)."""

import os
from pathlib import Path

os.environ.pop("TT_VISIBLE_DEVICES", None)
os.environ.setdefault(
    "TT_METAL_MOCK_CLUSTER_DESC_PATH",
    str(
        Path(os.environ.get("TT_METAL_HOME", "/home/ttuser/ssinghal/main/tt-metal"))
        / "tt_metal/third_party/umd/descriptors/cluster_descriptor_examples/blackhole_P150.yaml"
    ),
)

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_ring import reference_ring_write
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.draft_walk import OUT_WORDS, out_words, reference_walk
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused.head_shuffle import reference_merge, reference_split


def test_walk_words_32_unchanged_64_above():
    assert [out_words(B, K) for B, K in ((4, 7), (8, 3), (16, 1), (1, 7), (4, 8))] == [32] * 5
    assert [out_words(B, K) for B, K in ((8, 7), (8, 5), (6, 7), (16, 4))] == [64] * 4 and OUT_WORDS == 32


def test_reference_walk_64_matches_per_lane_walk():
    """B = 8 K = 7 (56 words): word l * B + u, and equal to the 4-lane walk run on each half of the lanes (lanes are independent)."""
    rng = np.random.default_rng(0)
    B, K = 8, 7
    e = rng.choice(np.array([-1.5, 0.0, 2.25, 3.0], dtype=np.float32), size=(B * K, 16, 16))
    cand = rng.integers(0, 248320, size=(B * K, 16))
    full = reference_walk(e, cand, B, K)
    assert full.shape == (64,) and not full[B * K :].any()
    for u in range(B):
        one = reference_walk(e[u * K : (u + 1) * K], cand[u * K : (u + 1) * K], 1, K)
        assert (full[np.arange(K) * B + u] == one[:K]).all()


def test_ring_reference_64_rows_is_per_lane():
    """Layout 1 (verify layout j * B + u) at B = 8 R = 8: lane u gets rows j * 8 + u at slots (p_u + j) % RS, untouched slots kept."""
    B, R_, RS, hd = 8, 8, 160, 4
    rng = np.random.default_rng(1)
    ring = rng.standard_normal((B, RS, hd)).astype(np.float32)
    rows = rng.standard_normal((B * R_, hd)).astype(np.float32)
    p = [3, 30, 155, 1_000_003, 31, 159, 0, 77]
    out = reference_ring_write(ring, rows, p, 1, R_)
    want = ring.copy()
    for u in range(B):
        for j in range(R_):
            want[u, (p[u] + j) % RS] = rows[j * B + u]
    assert np.array_equal(out, want)


def test_shuffle_reference_64_rows_roundtrip():
    B, R_, nh, hd = 8, 8, 4, 32
    x = np.random.default_rng(2).standard_normal((64, nh * hd)).astype(np.float32)
    s = reference_split(x, B, nh, hd, 0, rows=R_)
    assert s.shape == (B, nh * R_, hd)
    assert np.array_equal(reference_merge(s, B, nh, hd, rows=R_), x)
