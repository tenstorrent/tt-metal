# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the full-vocab sampling rules (models/common/sampling/full_vocab.py): which rows and batches
the exact Gumbel path takes, the noise seeds, and which device and core reads which vocabulary ids.
No device, no torch: the device behaviour is tested in models/common/tests/test_tt_sampling_full_vocab.py."""

import math

import pytest

from models.common.sampling.full_vocab import (
    FULL_VOCAB,
    GREEDY,
    NO_TOP_K,
    OTHER,
    TILE,
    _mix32,
    batch_route,
    classify_row,
    classify_rows,
    core_base_seeds,
    core_work,
    has_request_seed,
    launch_seed,
    mesh_coords,
    noise_weights,
    split_tiles,
    unsupported_mesh_reason,
    vocab_shard_and_group,
)

VOCAB = 201088


@pytest.mark.parametrize(
    "k, p, temp, expected",
    [
        # format_sampling_params turns temperature 0 into (k=1, p=0, temp=1)
        (1, 0.0, 1.0, GREEDY),
        (1, 1.0, 1.0, GREEDY),
        (50, 0.0, 1.0, GREEDY),
        # OpenAI defaults: no top-k (0 after clamp_top_k=False, -1 or vocab-sized from other callers), top_p 1
        (NO_TOP_K, 1.0, 1.0, FULL_VOCAB),
        (-1, 1.0, 1.0, FULL_VOCAB),
        (VOCAB, 1.0, 1.0, FULL_VOCAB),
        (VOCAB + 5, 1.0, 1.0, FULL_VOCAB),
        (NO_TOP_K, 1.0, 1 / 0.7, FULL_VOCAB),
        # anything with a real top-k or top-p filter stays on the top-k path
        (32, 1.0, 1.0, OTHER),
        (50, 1.0, 1.0, OTHER),
        (VOCAB - 1, 1.0, 1.0, OTHER),
        (NO_TOP_K, 0.95, 1.0, OTHER),
        # temp is the formatted inverse temperature; it must be positive and finite
        (NO_TOP_K, 1.0, 0.0, OTHER),
        (NO_TOP_K, 1.0, math.inf, OTHER),
        (NO_TOP_K, 1.0, math.nan, OTHER),
        (NO_TOP_K, 1.0, -1.0, OTHER),
        (None, 1.0, 1.0, OTHER),
        # temperature T = 1 / temp must lie in [2^-64, 2^64] (MIN_TEMPERATURE, MAX_TEMPERATURE)
        (NO_TOP_K, 1.0, 2.0**-64, FULL_VOCAB),
        (NO_TOP_K, 1.0, 2.0**64, FULL_VOCAB),
        (NO_TOP_K, 1.0, 2.0**-65, OTHER),
        (NO_TOP_K, 1.0, 2.0**-125, OTHER),  # T = 2^125: logit - M could overflow before the noise is weighed
        (NO_TOP_K, 1.0, 2.0**65, OTHER),
        (1, 0.0, 2.0**-125, GREEDY),  # greedy rows do not use T
    ],
)
def test_classify_row(k, p, temp, expected):
    assert classify_row(k, p, temp, VOCAB) == expected


def test_classify_rows_broadcasts_and_checks_lengths(expect_error):
    assert classify_rows(NO_TOP_K, 1.0, [1.0, 2.0, 0.5], VOCAB) == [FULL_VOCAB] * 3
    assert classify_rows([1, NO_TOP_K, 32], [0.0, 1.0, 1.0], 1.0, VOCAB) == [GREEDY, FULL_VOCAB, OTHER]
    with expect_error(ValueError, "different row counts"):
        classify_rows([1, 2], [1.0, 1.0, 1.0], 1.0, VOCAB)


@pytest.mark.parametrize(
    "kinds, seeded, log_probs, expected",
    [
        ([FULL_VOCAB] * 32, False, False, True),
        ([FULL_VOCAB] + [GREEDY] * 31, False, False, True),
        ([GREEDY] * 32, False, False, False),  # all greedy: force-argmax / top-k path
        ([FULL_VOCAB] * 31 + [OTHER], False, False, False),  # one top-k row keeps the batch on the top-k path
        ([FULL_VOCAB] * 32, True, False, False),  # request seeds are not followed by the device noise
        ([FULL_VOCAB] * 32, False, True, False),  # no log-probs on the full-vocab path
    ],
)
def test_batch_route(kinds, seeded, log_probs, expected):
    assert batch_route(kinds, request_seeded=seeded, log_probs=log_probs) is expected


def test_noise_weights_are_temperatures_and_zero_for_greedy():
    kinds = [FULL_VOCAB, GREEDY, FULL_VOCAB]
    assert noise_weights(kinds, [1.0, 1.0, 1 / 0.5]) == [1.0, 0.0, 0.5]
    assert noise_weights(kinds, 2.0) == [0.5, 0.0, 0.5]


def test_has_request_seed():
    assert not has_request_seed(None)
    assert not has_request_seed([None] * 32)
    assert has_request_seed([None, 0] + [None] * 30)
    assert has_request_seed(7)


def test_mix32_matches_the_kernel():
    # values of kernels/gumbel_compute.cpp::mix32, from the same C++ code compiled on the host
    assert [_mix32(x) for x in (0, 1, 2, 0xDEADBEEF, 0xFFFFFFFF, 12345)] == [
        0,
        1753845952,
        3507691905,
        3861431939,
        1734902346,
        2435775735,
    ]
    assert [launch_seed(0x12345678, c) for c in range(3)] == [4125564054, 1252676309, 100925725]


def test_core_seeds_shared_by_replicas_distinct_otherwise():
    base = 0xC0FFEE
    a = core_base_seeds(base, vocab_shard=1, dp_group=0, num_cores=64)
    assert a == core_base_seeds(base, 1, 0, 64)  # replicas of a shard draw the same noise
    assert len(set(a)) == 64
    seen = set(a)
    for shard, group in [(0, 0), (2, 0), (1, 1), (0, 3)]:
        other = core_base_seeds(base, shard, group, 64)
        assert not seen & set(other)
        seen |= set(other)
    assert not seen & set(core_base_seeds(base + 1, 1, 0, 64))
    seeds = {launch_seed(a[0], counter) for counter in range(10000)}
    assert len(seeds) == 10000
    assert all(0 <= s <= 0xFFFFFFFF for s in seeds)


@pytest.mark.parametrize(
    "shape, axis, dp, expected",
    [
        ((1, 1), 0, 1, {(0, 0): (0, 0)}),
        ((1, 4), 0, 1, {(0, c): (c, 0) for c in range(4)}),
        ((8, 1), 0, 1, {(r, 0): (r, 0) for r in range(8)}),
        # 2-D, vocab over the columns (axis 1): rows are replicas, or user groups with dp > 1
        ((4, 8), 1, 1, {(r, c): (c, 0) for r in range(4) for c in range(8)}),
        ((4, 8), 1, 4, {(r, c): (c, r) for r in range(4) for c in range(8)}),
        ((4, 8), 0, 1, {(r, c): (r, 0) for r in range(4) for c in range(8)}),
        ((4, 8), 0, 8, {(r, c): (r, c) for r in range(4) for c in range(8)}),
    ],
)
def test_vocab_shard_and_group(shape, axis, dp, expected):
    assert {coord: vocab_shard_and_group(coord, shape, axis, dp) for coord in mesh_coords(shape)} == expected


@pytest.mark.parametrize("n_tiles, n_cores", [(0, 32), (5, 32), (32, 32), (1571, 32), (6284, 32), (6284, 7)])
def test_split_tiles(n_tiles, n_cores):
    ranges = split_tiles(n_tiles, n_cores)
    assert len(ranges) == n_cores
    assert sum(n for _, n in ranges) == n_tiles
    t = 0
    for t0, n in ranges:
        assert t0 == t
        t += n
    assert max(n for _, n in ranges) - min(n for _, n in ranges) <= 1


@pytest.mark.parametrize(
    "vocab, padded, shards, cores",
    [
        (32000, 32000, 1, 32),
        (128256, 128256, 8, 32),
        (151936, 151936, 4, 32),
        (151936, 155648, 8, 32),  # padded vocab: the last shard is partly padding
        (201088, 201728, 4, 32),
        (201088, 201728, 32, 32),
        (262144, 262144, 2, 13),
        (100, 4096, 4, 32),  # shards 1..3 hold padding only; the last real tile is cut at id 100
        (1000, 1024, 1, 3),
    ],
)
def test_core_work_covers_real_ids_once(vocab, padded, shards, cores):
    """Every real id is read by exactly one core of exactly one shard, no padded id by any; tiles stay in the
    device's shard and the read ranges match the global ids the writer reports."""
    width = padded // shards
    covered = []
    for shard in range(shards):
        work = core_work(vocab, width, shard, cores)
        assert len(work) == cores
        for t0, n, id_base, cols in work:
            assert id_base == shard * width + t0 * TILE
            assert 0 < cols <= TILE
            if n == 0:
                continue
            assert (t0 + n) * TILE <= width
            first = id_base
            last = id_base + (n - 1) * TILE + cols  # exclusive
            covered.append((first, last))
    covered.sort()
    assert covered[0][0] == 0
    assert covered[-1][1] == vocab
    for (_, end), (start, _) in zip(covered, covered[1:]):
        assert end == start


@pytest.mark.parametrize(
    "arch, shape, supported",
    [
        ("blackhole", (1, 1), True),
        ("blackhole", (1, 2), True),
        ("blackhole", (1, 3), False),
        ("Blackhole", [1, 4], True),
        ("blackhole", (1, 8), False),
        ("blackhole", (2, 2), False),
        ("blackhole", (4, 1), False),
        ("blackhole", (4, 8), False),
        ("wormhole_b0", (1, 1), False),
        ("wormhole_b0", (1, 8), False),
    ],
)
def test_unsupported_mesh_reason(arch, shape, supported):
    """TTSampling builds the path only on the meshes it is validated on; the reason names the device or mesh."""
    reason = unsupported_mesh_reason(arch, shape)
    assert (reason is None) == supported
    if not supported:
        assert arch in reason or f"{shape[0]}x{shape[1]}" in reason
