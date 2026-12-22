# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of the Wan pipeline's check of unconfigured sizes and frame counts."""

import pytest

from models.tt_dit.pipelines.wan.pipeline_wan import WanPipeline


def _pipeline(max_tokens: int | None) -> WanPipeline:
    # The check reads only these attributes, so the pipeline does not need to be built.
    pipe = object.__new__(WanPipeline)
    pipe._max_tokens = max_tokens
    pipe._resolutions = [(832, 480)]
    pipe._num_frames = 81
    pipe._patch_size = (1, 2, 2)
    return pipe


def test_new_size_up_to_max_tokens_is_taken():
    # 960x544 at 81 frames is 21 latent frames of 34x60 patches, 42840 tokens.
    _pipeline(42840)._check_new_size(960, 544, 81, traced=False)


@pytest.mark.parametrize(
    "width, height, num_frames, traced, match",
    [
        (976, 544, 81, False, "43554 tokens, more than the pipeline's 42840"),
        (960, 544, 85, False, "44880 tokens"),
        (960, 544, 81, True, "traced calls take only"),
        (968, 544, 81, False, "multiples of 16"),
    ],
    ids=["one_column_more", "one_frame_more", "traced", "side_not_16"],
)
def test_new_size_is_refused(width, height, num_frames, traced, match):
    with pytest.raises(ValueError, match=match):
        _pipeline(42840)._check_new_size(width, height, num_frames, traced=traced)


def test_without_max_tokens_new_sizes_are_refused():
    with pytest.raises(ValueError, match="the pipeline takes"):
        _pipeline(None)._check_new_size(960, 544, 81, traced=False)
