# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from ttml.distributed.pipeline import StagePartition, split_layer_ranges


class TestSplitLayerRanges:
    def test_even_split_plain_1f1b(self):
        assert split_layer_ranges(num_hidden_layers=8, num_stages=4, num_chunks=1) == [
            [(0, 2)],
            [(2, 4)],
            [(4, 6)],
            [(6, 8)],
        ]

    def test_even_split_interleaved(self):
        assert split_layer_ranges(num_hidden_layers=8, num_stages=2, num_chunks=2) == [
            [(0, 2), (4, 6)],
            [(2, 4), (6, 8)],
        ]

    def test_uneven_remainder_split(self):
        assert split_layer_ranges(num_hidden_layers=10, num_stages=4, num_chunks=1) == [
            [(0, 3)],
            [(3, 6)],
            [(6, 8)],
            [(8, 10)],
        ]

    def test_custom_blocks_per_chunk_for_stage_balancing(self):
        assert split_layer_ranges(
            num_hidden_layers=10,
            num_stages=4,
            num_chunks=1,
            blocks_per_chunk=[2, 3, 3, 2],
        ) == [[(0, 2)], [(2, 5)], [(5, 8)], [(8, 10)]]

    def test_custom_blocks_per_chunk_interleaved(self):
        assert split_layer_ranges(
            num_hidden_layers=10,
            num_stages=2,
            num_chunks=2,
            blocks_per_chunk=[2, 3, 3, 2],
        ) == [[(0, 2), (5, 8)], [(2, 5), (8, 10)]]

    def test_blockless_endpoints(self):
        assert split_layer_ranges(4, 2, 2, [0, 2, 2, 0]) == [[(0, 0), (2, 4)], [(0, 2), (4, 4)]]

    @pytest.mark.parametrize(
        "kwargs,match",
        [
            (dict(num_hidden_layers=-1, num_stages=2), "num_hidden_layers"),
            (dict(num_hidden_layers=4, num_stages=0), "num_stages"),
            (dict(num_hidden_layers=4, num_stages=2, num_chunks=0), "num_chunks"),
            (dict(num_hidden_layers=2, num_stages=2, num_chunks=2), "smaller than"),
            (dict(num_hidden_layers=4, num_stages=2, blocks_per_chunk=[2]), "expected 2"),
            (dict(num_hidden_layers=4, num_stages=2, blocks_per_chunk=[2, 3]), "sum to 4"),
            (dict(num_hidden_layers=4, num_stages=2, blocks_per_chunk=[-1, 5]), "non-negative"),
            (dict(num_hidden_layers=4, num_stages=3, blocks_per_chunk=[1, 0, 3]), "zero blocks"),
            (dict(num_hidden_layers=4, num_stages=2, num_chunks=2, blocks_per_chunk=[1, 0, 1, 2]), "zero blocks"),
        ],
    )
    def test_rejects_invalid_arguments(self, kwargs, match, expect_error):
        with expect_error(ValueError, match):
            split_layer_ranges(**kwargs)


class TestStagePartition:
    @pytest.mark.parametrize(
        "ranges,match",
        [
            ([], "non-empty"),
            ([(-1, 2)], "out of bounds"),
            ([(2, 5)], "out of bounds"),
            ([(3, 2)], "out of bounds"),
            ([(0, 2), (1, 3)], "disjoint"),
            ([(2, 4), (0, 2)], "disjoint"),
            ([(0, 0)], "empty chunk"),
            ([(1, 1), (2, 4)], "empty chunk"),
        ],
    )
    def test_rejects_invalid_ranges(self, ranges, match, expect_error):
        with expect_error(ValueError, match):
            StagePartition.resolve(4, ranges)

    @pytest.mark.parametrize("stage_idx", [-1, 2])
    def test_rejects_invalid_rank(self, stage_idx, expect_error):
        with expect_error(IndexError, "stage_idx"):
            StagePartition.for_rank(4, stage_idx=stage_idx, num_stages=2)

    def test_infers_endpoints_for_explicit_ranges(self):
        first = StagePartition.resolve(8, [(0, 2), (4, 6)])
        last = StagePartition.resolve(8, [(2, 4), (6, 8)])
        assert first == StagePartition.for_rank(8, stage_idx=0, num_stages=2, num_chunks=2)
        assert last == StagePartition.for_rank(8, stage_idx=1, num_stages=2, num_chunks=2)

    def test_interleaved_blockless_endpoints(self):
        first, last = [
            StagePartition.for_rank(4, stage_idx=i, num_stages=2, num_chunks=2, blocks_per_chunk=[0, 2, 2, 0])
            for i in range(2)
        ]
        assert first.layer_ranges == ((0, 0), (2, 4))
        assert last.layer_ranges == ((0, 2), (4, 4))
        assert first.is_first_chunk(0) and not first.is_last_chunk(1)
        assert last.is_last_chunk(1) and not last.is_first_chunk(0)
