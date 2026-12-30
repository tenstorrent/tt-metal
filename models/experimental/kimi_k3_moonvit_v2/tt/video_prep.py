# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""A video's plan -> its segments (`KimiK3VideoSegment`), chunks of up to `TEMPORAL_MERGE_KERNEL_SIZE` sampled
frames, each one grid for the model with its start time for the prompt; and a segment's decoded frames -> its
resized, padded grid (`segment_frames`).

Moonshot has released no K3 video processor: its `preprocessor_config.json` has the video keys, and its processor
code handles images only. This follows SGLang's Kimi-K3 video path (`_plan_k3_video`, `_preprocess_k3_video`), whose
token counts its tests check against Moonshot's hosted K3 estimator:

  * Sample `min(SAMPLE_FPS, fps)` frames a second, evenly spaced over the whole video (first and last frame
    included).
  * Resize every frame as an image (`image_prep.resize_plan`), but to `in_patch_limit_each_frame` (16,384) patches,
    a quarter of an image's, so a 4-frame chunk is no longer a sequence than the largest image.
  * If the sampled frames would exceed `IN_PATCH_LIMIT_VIDEO` patches, keep the frame size and sample fewer frames.
  * Group the sampled frames in fours; the last chunk may be shorter.

Two limits are ours, not the processor's. They bound what one video costs the encoder and the prefill that reads
its chunks, each chunk being one run of the encoder and one stored value with its own media ref:

  * At most `MAX_FRAMES_PER_VIDEO` (640) sampled frames, 160 chunks. 640 is what the patch budget gives a 448x448
    video, so only videos of smaller frames get fewer tokens than SGLang's plan gives them.
  * At least `MIN_CHUNK_TOKENS` (39) tokens a chunk; a video of smaller frames is rejected. Kimi's prefill takes
    160 refs a forward of four 2,560-token chunks. A chunk's 7 timestamp tokens and 39 pads are 46 tokens, so no
    2,560-token window overlaps more than 57 chunks and a single prefill chunk is never over its refs. The encoder
    service's own floor is higher, 200 px on the shorter edge (64 tokens, under 40 chunks a window), so four
    chunks of any video it takes fit a forward. 176x144 frames (42 tokens) pass here, 168x168 (36) and 160x120 (30)
    do not.

Each chunk becomes `grid_h * grid_w` tokens (the 2x2 merge, the frames averaged); its start time is its first
frame's, from the source frame rate (`format_timestamp`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple, Sequence

import numpy as np

from .bucket_config import TEMPORAL_MERGE_KERNEL_SIZE
from .host_fill import run_split
from .image_prep import ResizePlan, resize_array, resize_plan
from .model_config import MoonViTConfig

# The processor's video keys (`preprocessor_config.json`), with `bucket_config.TEMPORAL_MERGE_KERNEL_SIZE`: the patch
# limit of a frame, a video's patch budget, the rate frames are sampled at, the frame cap (none) and how each chunk's
# start time is written.
IN_PATCH_LIMIT_EACH_FRAME = 16384
IN_PATCH_LIMIT_VIDEO = 655360
SAMPLE_FPS = 8.0
MAX_NUM_FRAMES_EACH_VIDEO = None
TIMESTAMP_MODE = "hh:mm:ss.fff"
# Our own limits (above).
MAX_FRAMES_PER_VIDEO = 640
MIN_CHUNK_TOKENS = 39


def frame_config(config: MoonViTConfig) -> MoonViTConfig:
    """`config` with the per-frame patch limit in place of the image limit, so `image_prep`'s resize resizes a
    frame."""
    return dataclasses.replace(config, in_patch_limit=IN_PATCH_LIMIT_EACH_FRAME)


class VideoPlan(NamedTuple):
    indices: tuple[int, ...]
    """The source frames sampled, in order."""
    frame: ResizePlan
    """Every sampled frame's resize and pad (`image_prep.resize_plan` at the per-frame limit)."""

    @property
    def chunks(self) -> list[tuple[int, ...]]:
        """The sampled frames in chunks of `TEMPORAL_MERGE_KERNEL_SIZE`; the last may be shorter."""
        k = TEMPORAL_MERGE_KERNEL_SIZE
        return [self.indices[i : i + k] for i in range(0, len(self.indices), k)]

    @property
    def chunk_tokens(self) -> int:
        """Tokens per chunk: one per 2x2 window of a frame, whatever the chunk's frame count."""
        return self.frame.grid_h * self.frame.grid_w // 4


def plan_video(num_frames: int, fps: float, width: int, height: int, config: MoonViTConfig) -> VideoPlan:
    """Which of `num_frames` source frames of width x height at `fps` frames a second to sample, and how each is
    resized (SGLang's `_plan_k3_video`, with at most `MAX_FRAMES_PER_VIDEO` frames). ValueError for no frames, a
    frame rate that is not positive, or frames under `MIN_CHUNK_TOKENS` tokens."""
    if num_frames <= 0 or not fps > 0:
        raise ValueError(f"a video needs frames and a positive frame rate, got {num_frames} frames at {fps} fps")
    frame = resize_plan(width, height, frame_config(config))
    chunk_tokens = frame.grid_h * frame.grid_w // 4
    if chunk_tokens < MIN_CHUNK_TOKENS:
        raise ValueError(
            f"{width}x{height} video frames make {chunk_tokens} tokens a chunk, under the minimum of {MIN_CHUNK_TOKENS}"
        )
    p = config.patch_size
    # The patches of the resized frame before its pad, as SGLang counts them for the budget.
    frame_patches = math.ceil(frame.new_w / p) * math.ceil(frame.new_h / p)
    max_frames = min(IN_PATCH_LIMIT_VIDEO // frame_patches, MAX_FRAMES_PER_VIDEO)
    if MAX_NUM_FRAMES_EACH_VIDEO is not None:
        max_frames = min(max_frames, MAX_NUM_FRAMES_EACH_VIDEO)
    sample_fps = min(SAMPLE_FPS, fps)
    count = min(max(round(num_frames * sample_fps / fps), 1), max(max_frames, 1))
    indices = np.linspace(0, num_frames - 1, count).round().astype(int).tolist()
    return VideoPlan(tuple(indices), frame)


def format_timestamp(frame_index: int, fps: float) -> str:
    """The time of source frame `frame_index` at `fps`, as `hh:mm:ss.fff` (`timestamp_mode`), milliseconds rounded
    down from the microsecond (SGLang's `_format_k3_timestamp`)."""
    ms = round(frame_index * 1_000_000 / fps) // 1000
    hours, minutes, secs = ms // 3600000, ms // 60000 % 60, ms // 1000 % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms % 1000:03d}"


@dataclasses.dataclass(frozen=True)
class KimiK3VideoSegment:
    """One chunk of a video's plan: the frames MoonViT encodes as one grid and stores as one value
    The encoder service reads only `frame_indices`, the frames to decode. It holds no pixels, so the prompt comes
    from it alone."""

    frame_indices: tuple[int, ...]
    """The source frames of this segment, ascending: `TEMPORAL_MERGE_KERNEL_SIZE` of them, fewer only in a video's
    last segment."""
    size: tuple[int, int]
    """(width, height) of each frame after its resize and pad, multiples of 28."""
    timestamp: str
    """The segment's start time, its first frame's, as the prompt writes it (`format_timestamp`)."""
    source_size: tuple[int, int]
    """(width, height) of the video's frames before the resize. The prompt of the first segment states it."""
    n_tokens: int
    """The segment's tokens: one per 2x2 window of a frame, whatever its frame count."""
    first: bool
    """The video's first segment: its prompt opens the video."""
    last: bool
    """The video's last segment: its prompt closes the video."""


def plan_segments(
    num_frames: int, fps: float, width: int, height: int, config: MoonViTConfig
) -> list[KimiK3VideoSegment]:
    """The segments of a video of `num_frames` frames of width x height at `fps` frames a second: `plan_video`'s
    sampled frames in chunks of `TEMPORAL_MERGE_KERNEL_SIZE`, in order. ValueError as `plan_video` raises it."""
    plan = plan_video(num_frames, fps, width, height, config)
    size = (plan.frame.new_w + plan.frame.pad_w, plan.frame.new_h + plan.frame.pad_h)
    chunks = plan.chunks
    return [
        KimiK3VideoSegment(
            tuple(chunk),
            size,
            format_timestamp(chunk[0], fps),
            (width, height),
            plan.chunk_tokens,
            n == 0,
            n == len(chunks) - 1,
        )
        for n, chunk in enumerate(chunks)
    ]


def segment_frames(frames: Sequence[np.ndarray], segment: KimiK3VideoSegment, config: MoonViTConfig) -> np.ndarray:
    """A segment's decoded frames, each uint8 RGB [height, width, 3] of the video's source size, in the order of
    `segment.frame_indices` -> the segment's grid, uint8 [t, H, W, 3] with (W, H) = `segment.size`. Each frame is
    resized as `image_prep.resize_array` resizes an image, at the per-frame limit, bit for bit, straight into the
    grid and on the host pool when the frames are large enough (`host_fill.run_split`).

    ValueError for a frame count other than the segment's, or for a frame that is not non-empty uint8 RGB of the
    segment's source size."""
    if len(frames) != len(segment.frame_indices):
        raise ValueError(f"the segment has {len(segment.frame_indices)} frames, got {len(frames)}")
    source_w, source_h = segment.source_size
    for frame in frames:
        if frame.dtype != np.uint8 or frame.shape != (source_h, source_w, 3):
            raise ValueError(
                f"expected uint8 RGB frames [{source_h}, {source_w}, 3], the size the segment was planned for, got"
                f" {frame.dtype} {frame.shape}"
            )
    resize = frame_config(config)
    width, height = segment.size
    grid = np.empty((len(frames), height, width, 3), np.uint8)

    def work(start: int, stop: int) -> None:
        for n in range(start, stop):
            resize_array(frames[n], resize, out=grid[n])

    run_split(len(frames), height * width * 3, work)
    return grid
