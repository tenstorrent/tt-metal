# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""CPU: `tt.video_prep` (a video's decoded frames -> sampled, resized chunks and their start times) against the plan
SGLang checks against Moonshot's hosted K3 estimator, and its frame resize against `image_prep`'s."""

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


def test_minimum_keeps_a_prefill_chunk_within_its_refs():
    """Kimi's prefill: 231 refs a page over four 2,560-token chunks, 57 a chunk. The minimum is the smallest chunk
    that fits."""
    assert 231 // 4 == 57
    assert chunks_in_a_window(video_prep.MIN_CHUNK_TOKENS) == 57
    assert chunks_in_a_window(video_prep.MIN_CHUNK_TOKENS - 1) == 58
    assert video_prep.MAX_FRAMES_PER_VIDEO // 4 == 160 <= 231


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


def test_video_chunks_resize_each_frame_as_an_image_at_the_frame_limit(config):
    """Each chunk is its frames, each resized and padded as image_prep resizes an image at the per-frame limit, bit for
    bit; each chunk's start time is its first frame's."""
    frames = np.random.default_rng(0).integers(0, 256, (10, 200, 300, 3), dtype=np.uint8)
    chunks, timestamps, plan = video_prep.video_chunks(frames, 10.0, config)
    assert plan.indices == (0, 1, 3, 4, 5, 6, 8, 9)  # 8 of 10 frames at 8 fps
    assert [c.shape[0] for c in chunks] == [4, 4]
    assert timestamps == ["00:00:00.000", "00:00:00.500"]
    resize = video_prep.frame_config(config)
    for chunk, indices in zip(chunks, plan.chunks):
        for frame, i in zip(chunk, indices):
            assert np.array_equal(frame, image_prep.resize_array(frames[i], resize))
    assert chunks[0].shape[1:] == (plan.frame.grid_h * 14, plan.frame.grid_w * 14, 3)


def test_video_chunks_on_the_pool_match_each_frame_resized_alone(config):
    """A video large enough that its frames are resized on several pool threads, each into its chunk's array, gives
    the chunks that resizing every frame alone gives, bit for bit, the shorter last chunk included."""
    frames = np.random.default_rng(1).integers(0, 256, (11, 720, 1280, 3), dtype=np.uint8)
    chunks, _, plan = video_prep.video_chunks(frames, 8.0, config)
    assert [c.shape[0] for c in chunks] == [4, 4, 3]
    assert len(plan.indices) * chunks[0][0].size >= 2 * host_fill.MIN_TASK_ELEMENTS
    resize = video_prep.frame_config(config)
    for chunk, indices in zip(chunks, plan.chunks):
        assert chunk.flags.c_contiguous and chunk.flags.owndata
        for frame, i in zip(chunk, indices):
            assert np.array_equal(frame, image_prep.resize_array(frames[i], resize))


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


def test_video_chunks_last_chunk_is_shorter(config):
    frames = np.zeros((7, 168, 224, 3), np.uint8)
    chunks, timestamps, _ = video_prep.video_chunks(frames, 8.0, config)
    assert [c.shape[0] for c in chunks] == [4, 3]
    assert timestamps == ["00:00:00.000", "00:00:00.500"]


def _numbered_frames(count: int, height: int, width: int) -> np.ndarray:
    """Frames that differ: frame i is filled with i (mod 251) and carries i in its first two pixels."""
    frames = np.empty((count, height, width, 3), np.uint8)
    for i in range(count):
        frames[i] = i % 251
        frames[i, 0, 0] = (i >> 8, i & 255, 7)
    return frames


def test_video_chunks_of_the_sampled_frames_and_their_plan_match_every_frame(config):
    """A 10 s 640x360 clip at 30 fps: 80 of its 300 frames are sampled. The 80 frames with the clip's plan give the
    chunks, timestamps and plan of all 300. Without the plan the 80 frames are a clip of their own: it is planned
    again, to 21 frames with other timestamps."""
    frames = _numbered_frames(300, 360, 640)
    plan = video_prep.plan_video(300, 30.0, 640, 360, config)
    assert len(plan.indices) == 80
    chunks, timestamps, same_plan = video_prep.video_chunks(frames, 30.0, config)
    assert same_plan == plan
    kept = frames[list(plan.indices)]
    got_chunks, got_timestamps, got_plan = video_prep.video_chunks(kept, 30.0, config, plan=plan)
    assert got_plan == plan and got_timestamps == timestamps
    assert timestamps[:3] == ["00:00:00.000", "00:00:00.500", "00:00:01.000"]
    assert len(got_chunks) == len(chunks) == 20
    assert all(np.array_equal(a, b) for a, b in zip(got_chunks, chunks))

    _, replanned_timestamps, replanned = video_prep.video_chunks(kept, 30.0, config)
    assert len(replanned.indices) == 21 and replanned_timestamps[1] == "00:00:00.533"


def test_video_chunks_of_a_plan_keep_the_shorter_last_chunk(config):
    frames = _numbered_frames(7, 168, 224)
    plan = video_prep.plan_video(7, 7.0, 224, 168, config)
    chunks, timestamps, _ = video_prep.video_chunks(frames, 7.0, config)
    got, got_timestamps, _ = video_prep.video_chunks(frames[list(plan.indices)], 7.0, config, plan=plan)
    assert [c.shape[0] for c in got] == [4, 3] and got_timestamps == timestamps
    assert all(np.array_equal(a, b) for a, b in zip(got, chunks))


def test_video_chunks_refuses_frames_that_are_not_the_plans(config, expect_error):
    frames = _numbered_frames(300, 360, 640)
    plan = video_prep.plan_video(300, 30.0, 640, 360, config)
    kept = frames[list(plan.indices)]
    with expect_error(ValueError, "the plan samples 80 frames, got 300"):
        video_prep.video_chunks(frames, 30.0, config, plan=plan)
    with expect_error(ValueError, "the plan samples 80 frames, got 79"):
        video_prep.video_chunks(kept[:79], 30.0, config, plan=plan)
    with expect_error(ValueError, "320x180 frames are not the size the plan was made for"):
        video_prep.video_chunks(kept[:, ::2, ::2], 30.0, config, plan=plan)
    with expect_error(ValueError, "positive frame rate"):
        video_prep.video_chunks(kept, 0.0, config, plan=plan)


def test_frames_resize_to_a_quarter_of_an_image(config):
    """The same 4K picture: as an image it keeps 156x276 patches, as a video frame it shrinks to 98x172."""
    picture = np.zeros((2160, 3840, 3), np.uint8)
    chunks, _, plan = video_prep.video_chunks(picture[None], 30.0, config)
    assert (plan.frame.grid_h, plan.frame.grid_w) == (98, 172)
    assert chunks[0].shape == (1, 98 * 14, 172 * 14, 3)
    image = image_prep.resize_plan(3840, 2160, config)
    assert (image.grid_h, image.grid_w) == (156, 276)


@pytest.mark.parametrize(
    "frames,fps,message",
    [
        (np.zeros((0, 28, 28, 3), np.uint8), 8.0, "non-empty"),
        (np.zeros((28, 28, 3), np.uint8), 8.0, r"\[N, height, width, 3\]"),
        (np.zeros((2, 28, 28, 3), np.float32), 8.0, "uint8"),
        (np.zeros((2, 28, 28, 4), np.uint8), 8.0, "RGB"),
        (np.zeros((2, 28, 28, 3), np.uint8), 0.0, "positive frame rate"),
        (np.zeros((2, 28, 28, 3), np.uint8), float("nan"), "positive frame rate"),
    ],
)
def test_video_chunks_rejects(config, expect_error, frames, fps, message):
    with expect_error(ValueError, message):
        video_prep.video_chunks(frames, fps, config)
