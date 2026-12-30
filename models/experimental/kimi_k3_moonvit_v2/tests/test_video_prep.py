# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: `tt.video_prep` (a video's plan -> its segments, and a segment's decoded frames -> its resized grid) against
the plan SGLang checks against Moonshot's hosted K3 estimator, and its frame resize against `image_prep`'s."""

from __future__ import annotations

import math

import numpy as np
import pytest

from models.experimental.kimi_k3_moonvit_v2.tt import host_fill, image_prep, video_prep


# Clips whose token counts Moonshot's hosted K3 estimator gave (SGLang's test_kimi_k3_video_plan_matches_hosted_api):
# (width, height, source frames, fps) -> (frames sampled, tokens per chunk).
HOSTED = {
    (448, 448, 120, 30.0): (32, 256),  # 8 frames a second, not the source's 30
    (1920, 1088, 1800, 30.0): (60, 2691),  # over in_patch_limit_video: full-size frames, fewer of them
}


@pytest.mark.parametrize("clip", HOSTED, ids=[f"{w}x{h}_{n}f_{fps:g}fps" for w, h, n, fps in HOSTED])
def test_plan_matches_hosted_api(config, clip):
    width, height, num_frames, fps = clip
    frames, chunk_tokens = HOSTED[clip]
    plan = video_prep.plan_video(num_frames, fps, width, height, config)
    assert len(plan.indices) == frames
    assert (plan.indices[0], plan.indices[-1]) == (0, num_frames - 1)
    assert plan.chunk_tokens == chunk_tokens
    assert [len(c) for c in plan.chunks] == [4] * (frames // 4) + ([frames % 4] if frames % 4 else [])


def test_plan_samples_every_frame_under_the_sample_rate(config):
    """A source slower than 8 fps keeps every frame."""
    plan = video_prep.plan_video(10, 4.0, 168, 224, config)
    assert plan.indices == tuple(range(10))
    assert [len(c) for c in plan.chunks] == [4, 4, 2]


def test_plan_caps_the_frames_of_a_video_of_small_frames(config):
    """The patch budget would give a 10-minute 224x224 video 2,560 frames; the frame cap gives it 640, evenly spaced."""
    plan = video_prep.plan_video(18000, 30.0, 224, 224, config)
    assert 655360 // (16 * 16) == 2560
    assert len(plan.indices) == video_prep.MAX_FRAMES_PER_VIDEO == 640
    assert (plan.indices[0], plan.indices[-1]) == (0, 17999)
    assert len(plan.chunks) == 160


@pytest.mark.parametrize("size,tokens", [((176, 144), 42), ((224, 168), 48), ((1920, 1080), 2691)])
def test_plan_takes_frames_at_or_over_the_minimum(config, size, tokens):
    assert video_prep.plan_video(8, 8.0, *size, config).chunk_tokens == tokens >= video_prep.MIN_CHUNK_TOKENS


@pytest.mark.parametrize("size,tokens", [((168, 168), 36), ((160, 120), 30), ((64, 64), 9)])
def test_plan_rejects_frames_under_the_minimum(config, expect_error, size, tokens):
    with expect_error(ValueError, f"make {tokens} tokens a chunk, under the minimum of 39"):
        video_prep.plan_video(8, 8.0, *size, config)


def chunks_in_a_window(pads: int, timestamp: int = 7, window: int = 2560, chunks: int = 160) -> int:
    """The most chunks one window of prompt tokens overlaps, each chunk `timestamp` text tokens then `pads` pads."""
    spans, position = [], 0
    for _ in range(chunks):
        position += timestamp
        spans.append((position, position + pads))
        position += pads
    starts = {max(0, end - window) for _, end in spans} | {end - 1 for _, end in spans}
    return max(sum(first < start + window and end > start for first, end in spans) for start in starts)


def test_minimum_keeps_a_prefill_chunk_within_its_refs(config):
    """Kimi's prefill: 160 refs a forward of four 2,560-token chunks. A chunk of the smallest segments overlaps 57,
    so it is never refused; the smallest video the encoder service takes, 200 px on its shorter edge, makes 64
    tokens a segment, under 40 a chunk, so four of its chunks fit a forward."""
    assert chunks_in_a_window(video_prep.MIN_CHUNK_TOKENS) == 57 <= 160
    assert video_prep.plan_video(8, 8.0, 200, 200, config).chunk_tokens == 64
    assert chunks_in_a_window(64) == 37 <= 160 // 4


def test_plan_budget_keeps_the_frame_size(config):
    """Over in_patch_limit_video, the frames keep their size and fewer are sampled, within the budget."""
    plan = video_prep.plan_video(3000, 30.0, 3840, 2160, config)
    p = config.patch_size
    frame_patches = math.ceil(plan.frame.new_w / p) * math.ceil(plan.frame.new_h / p)
    assert plan.frame == image_prep.resize_plan(3840, 2160, video_prep.frame_config(config))
    assert len(plan.indices) == 655360 // frame_patches
    assert len(plan.indices) * frame_patches <= 655360


@pytest.mark.parametrize(
    "frame,fps,expected",
    [
        (0, 30.0, "00:00:00.000"),
        (4, 8.0, "00:00:00.500"),
        (1, 30.0, "00:00:00.033"),  # 33,333 us, rounded down to the ms
        (2, 3.0, "00:00:00.666"),
        (3600 * 30 + 15, 30.0, "01:00:00.500"),
        (61 * 25, 25.0, "00:01:01.000"),
    ],
)
def test_format_timestamp(frame, fps, expected):
    assert video_prep.format_timestamp(frame, fps) == expected


def _grids(frames: np.ndarray, fps: float, config):
    """A video's segments and each segment's grid, from all of its decoded frames."""
    segments = video_prep.plan_segments(len(frames), fps, frames.shape[2], frames.shape[1], config)
    return segments, [video_prep.segment_frames([frames[i] for i in s.frame_indices], s, config) for s in segments]


def test_segments_resize_each_frame_as_an_image_at_the_frame_limit(config):
    """The segments are the plan's sampled frames in fours. Each segment's grid is its frames, each resized and padded
    as image_prep resizes an image at the per-frame limit, bit for bit; its start time is its first frame's, and only
    the first and last segments open and close the video."""
    frames = np.random.default_rng(0).integers(0, 256, (10, 200, 300, 3), dtype=np.uint8)
    segments, grids = _grids(frames, 10.0, config)
    plan = video_prep.plan_video(10, 10.0, 300, 200, config)
    assert plan.indices == (0, 1, 3, 4, 5, 6, 8, 9)  # 8 of 10 frames at 8 fps
    assert [s.frame_indices for s in segments] == plan.chunks == [(0, 1, 3, 4), (5, 6, 8, 9)]
    assert [s.timestamp for s in segments] == ["00:00:00.000", "00:00:00.500"]
    assert [(s.first, s.last) for s in segments] == [(True, False), (False, True)]
    p = config.patch_size
    size = (plan.frame.grid_w * p, plan.frame.grid_h * p)
    for segment, grid in zip(segments, grids):
        assert (segment.size, segment.source_size, segment.n_tokens) == (size, (300, 200), plan.chunk_tokens)
        assert grid.shape == (4, size[1], size[0], 3)
        for frame, i in zip(grid, segment.frame_indices):
            assert np.array_equal(frame, image_prep.resize_array(frames[i], video_prep.frame_config(config)))


def test_segment_frames_on_the_pool_match_each_frame_resized_alone(config):
    """A segment large enough that its frames are resized on several pool threads, each into the grid's array, gives
    the grid that resizing every frame alone gives, bit for bit, the shorter last segment included."""
    frames = np.random.default_rng(1).integers(0, 256, (11, 720, 1280, 3), dtype=np.uint8)
    segments, grids = _grids(frames, 8.0, config)
    assert [g.shape[0] for g in grids] == [4, 4, 3]
    for segment, grid in zip(segments, grids):
        assert grid.size >= 2 * host_fill.MIN_TASK_ELEMENTS
        assert grid.flags.c_contiguous and grid.flags.owndata
        for frame, i in zip(grid, segment.frame_indices):
            assert np.array_equal(frame, image_prep.resize_array(frames[i], video_prep.frame_config(config)))


def test_resize_array_into_out(config, expect_error):
    """`out` receives the padded result and is returned; an array of another shape or type is refused."""
    image = np.random.default_rng(2).integers(0, 256, (200, 300, 3), dtype=np.uint8)
    expected = image_prep.resize_array(image, config)
    out = np.full(expected.shape, 9, np.uint8)
    assert image_prep.resize_array(image, config, out=out) is out
    assert np.array_equal(out, expected)
    with expect_error(ValueError, "out must be uint8"):
        image_prep.resize_array(image, config, out=np.empty((1, *expected.shape[1:]), np.uint8))
    with expect_error(ValueError, "out must be uint8"):
        image_prep.resize_array(image, config, out=np.empty(expected.shape, np.float32))


def test_one_segment_opens_and_closes_its_video(config):
    (segment,) = video_prep.plan_segments(3, 8.0, 224, 168, config)
    assert (segment.frame_indices, segment.first, segment.last) == ((0, 1, 2), True, True)


def test_a_long_videos_segments_come_from_its_sampled_frames(config):
    """A 10 s 640x360 clip at 30 fps: 80 of its 300 frames are sampled, into 20 segments whose start times come from
    the source frame indices."""
    segments = video_prep.plan_segments(300, 30.0, 640, 360, config)
    plan = video_prep.plan_video(300, 30.0, 640, 360, config)
    assert len(plan.indices) == 80 and len(segments) == 20
    assert tuple(i for s in segments for i in s.frame_indices) == plan.indices
    assert [s.timestamp for s in segments[:3]] == ["00:00:00.000", "00:00:00.500", "00:00:01.000"]
    assert [s.first for s in segments] == [True] + [False] * 19 and [s.last for s in segments] == [False] * 19 + [True]


def test_segment_frames_refuses_frames_that_are_not_the_segments(config, expect_error):
    first, last = video_prep.plan_segments(7, 7.0, 224, 168, config)
    frame = np.zeros((168, 224, 3), np.uint8)
    assert video_prep.segment_frames([frame] * 3, last, config).shape[0] == 3
    with expect_error(ValueError, "the segment has 4 frames, got 3"):
        video_prep.segment_frames([frame] * 3, first, config)
    with expect_error(ValueError, r"expected uint8 RGB frames \[168, 224, 3\]"):
        video_prep.segment_frames([frame] * 3 + [frame[::2, ::2]], first, config)
    with expect_error(ValueError, "float32"):
        video_prep.segment_frames([frame.astype(np.float32)] * 4, first, config)
    with expect_error(ValueError, r"\(168, 224, 4\)"):
        video_prep.segment_frames([np.zeros((168, 224, 4), np.uint8)] * 4, first, config)


def test_frames_resize_to_a_quarter_of_an_image(config):
    """The same 4K picture: as an image it keeps 156x276 patches, as a video frame it shrinks to 98x172."""
    picture = np.zeros((2160, 3840, 3), np.uint8)
    (segment,), (grid,) = _grids(picture[None], 30.0, config)
    p = config.patch_size
    assert segment.size == (172 * p, 98 * p) and segment.n_tokens == 49 * 86
    assert grid.shape == (1, 98 * p, 172 * p, 3)
    image = image_prep.resize_plan(3840, 2160, config)
    assert (image.grid_h, image.grid_w) == (156, 276)


@pytest.mark.parametrize(
    "num_frames,fps,message",
    [
        (0, 8.0, "needs frames and a positive frame rate"),
        (2, 0.0, "positive frame rate"),
        (2, float("nan"), "positive frame rate"),
    ],
)
def test_plan_segments_rejects(config, expect_error, num_frames, fps, message):
    with expect_error(ValueError, message):
        video_prep.plan_segments(num_frames, fps, 224, 168, config)
