# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Host-only gate for the streamed temporal assembly: the frames handed out clip by clip, joined,
are exactly the batch assembly's trimmed video, and the returned buffer is the batch result."""

import threading

import numpy as np
import pytest

from ....models.vae.minimax_h3.temporal_minimax_h3 import (
    StreamingClipAssembly,
    assemble_clip_parts,
    blend_clip_frames,
    split_clip,
)

# The served config: 5-token chunks, 4x temporal, 3 tokens dropped, 3 pre-padding frames, 5-frame cross-fade.
CHUNK_FRAMES = 20
PRE_PADDING = 3
OVERLAP = 5


def _clips(num_clips: int, token_drop: int, seed: int = 0) -> list[np.ndarray]:
    frames = CHUNK_FRAMES * (2 if token_drop else 1)
    rng = np.random.default_rng(seed)
    return [rng.integers(0, 256, size=(frames, 12, 8), dtype=np.uint8) for _ in range(num_clips)]


def _batch(clips: list[np.ndarray], token_drop: int, trim: int) -> np.ndarray:
    parts, overlap = [], None
    for clip in clips:
        part, tail = split_clip(clip, CHUNK_FRAMES, PRE_PADDING, token_drop)
        parts.append((part, overlap))
        overlap = tail
    if overlap is not None:
        parts.append((overlap, None))
    result = assemble_clip_parts(parts, OVERLAP)
    return result[: result.shape[0] - trim]


def _stream(clips, token_drop, trim, on_frames):
    stream = StreamingClipAssembly(
        len(clips),
        chunk_num_frames=CHUNK_FRAMES,
        frame_pre_padding=PRE_PADDING,
        token_drop=token_drop,
        frame_overlap=OVERLAP,
        trim=trim,
        on_frames=on_frames,
    )
    try:
        for clip in clips:
            stream.add(clip)
        return stream.result()
    finally:
        stream.close()


@pytest.mark.parametrize("dtype", [np.uint8, np.int16])
@pytest.mark.parametrize("num_clips", [6, 9, 14])
def test_assembled_frames_are_the_whole_seam_blend(num_clips, dtype):
    # uint8 seams go frame by frame through scratch frames; `blend_clip_frames` on the whole seam is the reference.
    rng = np.random.default_rng(num_clips)
    parts, overlap = [], None
    for _ in range(num_clips):  # a served clip: 28 frames, a 17-frame part and a 5-frame tail
        clip = rng.integers(0, 256, size=(28, 6, 4)).astype(dtype)
        part, tail = split_clip(clip, CHUNK_FRAMES, PRE_PADDING, 3)
        parts.append((part, overlap))
        overlap = tail
    parts[-1] = (parts[-1][0][:3], parts[-1][1])  # a last chunk shorter than the cross-fade
    parts.append((overlap, None))
    expected = np.concatenate(
        [segment if previous is None else blend_clip_frames(previous, segment, OVERLAP) for segment, previous in parts]
    )
    result = assemble_clip_parts(parts, OVERLAP)
    assert result.dtype == expected.dtype and np.array_equal(result, expected)


FADE_SHAPE = (OVERLAP, 192, 256)


def _fade(tail: np.ndarray, head: np.ndarray) -> np.ndarray:
    """``head``'s frames after the batch assembly cross-faded ``tail`` into them."""
    return assemble_clip_parts([(tail, None), (head, tail)], OVERLAP)[len(tail) :]


def test_one_level_apart_a_fifth_of_the_pixels_moves_at_each_fade_frame():
    head = np.random.default_rng(0).integers(0, 255, size=FADE_SHAPE, dtype=np.uint8)
    tail = head + 1
    faded = _fade(tail, head)
    assert np.isin(faded - head, (0, 1)).all()
    assert np.abs((faded == tail).mean(axis=(1, 2)) - [1.0, 0.8, 0.6, 0.4, 0.2]).max() < 0.02


def test_equal_clips_fade_to_themselves():
    clip = np.random.default_rng(1).integers(0, 256, size=FADE_SHAPE, dtype=np.uint8)
    assert np.array_equal(_fade(clip, clip.copy()), clip)


def test_the_fade_is_the_float_blend_within_a_level_and_without_a_bias():
    rng = np.random.default_rng(2)
    tail, head = (rng.integers(0, 256, size=FADE_SHAPE, dtype=np.uint8) for _ in range(2))
    weights = (np.arange(OVERLAP) / OVERLAP).reshape(-1, 1, 1)
    error = _fade(tail, head) - (tail * (1 - weights) + head * weights)
    assert np.abs(error).max() < 1
    assert np.abs(error.mean(axis=(1, 2))).max() < 0.01


def test_temporal_crossfade_survives_the_yuv_conversion():
    """The chunk cross-fade runs on planar uint8, after the colour conversion, not before it.

    BT.601 is affine and 4:2:0 decimation is linear, so a convex blend commutes with both and only
    the re-rounding costs anything. This pins that cost at 1 LSB; more would mean the reordering is
    unsound and the blend has to move back in front of the conversion.
    """
    frames, height, width, extent = 8, 32, 48, 5

    def to_yuv420(rgb):
        r01 = (rgb + 1.0) * 0.5
        r, g, b = r01[:, 0], r01[:, 1], r01[:, 2]
        y = 16.0 + 219.0 * (0.299 * r + 0.587 * g + 0.114 * b)
        cb = 128.0 + 224.0 * (-0.168736 * r - 0.331264 * g + 0.5 * b)
        cr = 128.0 + 224.0 * (0.5 * r - 0.418688 * g - 0.081312 * b)
        sub = lambda p: p.reshape(p.shape[0], p.shape[1] // 2, 2, p.shape[2] // 2, 2).mean(axis=(2, 4))
        q = lambda p: np.clip(np.rint(p), 0, 255).astype(np.uint8)
        planes = [q(y).reshape(frames, -1), q(sub(cb)).reshape(frames, -1), q(sub(cr)).reshape(frames, -1)]
        return np.concatenate(planes, axis=1).reshape(frames, height * 3 // 2, width)

    rng = np.random.default_rng(0)
    a = rng.uniform(-1, 1, size=(frames, 3, height, width))
    b = rng.uniform(-1, 1, size=(frames, 3, height, width))

    pos = np.arange(extent, dtype=np.float64).reshape(-1, 1, 1, 1)
    rgb_blended = np.concatenate([a[-extent:] * (1 - pos / extent) + b[:extent] * (pos / extent), b[extent:]], axis=0)

    convert_last = to_yuv420(rgb_blended)
    blend_last = blend_clip_frames(to_yuv420(a), to_yuv420(b), extent)

    assert convert_last.shape == blend_last.shape, f"{convert_last.shape} != {blend_last.shape}"
    worst = np.abs(convert_last.astype(int) - blend_last.astype(int)).max()
    assert worst <= 1, f"reordering the cross-fade past the YUV conversion costs {worst} LSB, not <=1"


@pytest.mark.parametrize("num_clips", [1, 2, 15])
@pytest.mark.parametrize("token_drop", [0, 3])
@pytest.mark.parametrize("trim", [0, 3, 7])
def test_streamed_frames_are_the_batch_assembly(num_clips, token_drop, trim):
    clips = _clips(num_clips, token_drop)
    expected = _batch(clips, token_drop, trim)
    runs = []
    full = _stream(clips, token_drop, trim, lambda frames: runs.append(frames.copy()))

    assert np.array_equal(np.concatenate(runs), expected)
    assert np.array_equal(full[: full.shape[0] - trim], expected)
    # A run goes out per clip (the last clip's run carries the tail); none is empty.
    assert len(runs) == num_clips and all(len(run) for run in runs)


def test_each_run_goes_out_when_its_clip_lands():
    clips = _clips(4, 3)
    handed = []
    seen = threading.Event()

    def on_frames(frames):
        assert not frames.flags.writeable
        handed.append(len(frames))
        seen.set()

    stream = StreamingClipAssembly(
        len(clips),
        chunk_num_frames=CHUNK_FRAMES,
        frame_pre_padding=PRE_PADDING,
        token_drop=3,
        frame_overlap=OVERLAP,
        trim=0,
        on_frames=on_frames,
    )
    try:
        stream.add(clips[0])
        # The first clip's frames are final before any later clip exists.
        assert seen.wait(5)
        assert handed == [CHUNK_FRAMES - PRE_PADDING]
        for clip in clips[1:]:
            stream.add(clip)
        stream.result()
    finally:
        stream.close()
    assert handed == [17, 17, 17, 34]


def test_a_failing_consumer_fails_the_decode_and_stops_writing():
    calls = []

    def on_frames(frames):
        calls.append(len(frames))
        raise RuntimeError("encoder gone")

    with pytest.raises(RuntimeError, match="encoder gone"):
        _stream(_clips(3, 3), 3, 0, on_frames)
    assert calls == [17]


def test_a_missing_clip_fails_the_result():
    stream = StreamingClipAssembly(
        3,
        chunk_num_frames=CHUNK_FRAMES,
        frame_pre_padding=PRE_PADDING,
        token_drop=3,
        frame_overlap=OVERLAP,
        trim=0,
        on_frames=lambda frames: None,
    )
    try:
        for clip in _clips(2, 3):
            stream.add(clip)
        with pytest.raises(ValueError, match="2 clips for a 3-clip decode"):
            stream.result()
    finally:
        stream.close()


def test_a_clip_after_a_consumer_error_raises_it():
    failed = threading.Event()

    def on_frames(frames):
        failed.set()
        raise RuntimeError("encoder gone")

    stream = StreamingClipAssembly(
        3,
        chunk_num_frames=CHUNK_FRAMES,
        frame_pre_padding=PRE_PADDING,
        token_drop=3,
        frame_overlap=OVERLAP,
        trim=0,
        on_frames=on_frames,
    )
    clips = _clips(3, 3)
    try:
        stream.add(clips[0])
        assert failed.wait(5)
        stream._futures[0].exception(timeout=5)
        with pytest.raises(RuntimeError, match="encoder gone"):
            stream.add(clips[1])
        assert len(stream._futures) == 1
    finally:
        stream.close()
