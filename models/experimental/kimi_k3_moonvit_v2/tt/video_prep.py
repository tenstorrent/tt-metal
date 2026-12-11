# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Video frames -> resized, padded chunks of up to `TEMPORAL_MERGE_KERNEL_SIZE` frames, each chunk one grid for the
model, and each chunk's start time for the prompt.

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
  * At least `MIN_CHUNK_TOKENS` (39) tokens a chunk; a video of smaller frames is rejected. Kimi's prefill packs
    four 2,560-token chunks into a forward and one page of its media metadata holds 231 refs, 57 a chunk. A
    chunk's 7 timestamp tokens and 39 pads are 46 tokens, so no 2,560-token window overlaps more than 57 chunks;
    at 38 pads it can overlap 58. 176x144 frames (42 tokens) pass, 168x168 (36) and 160x120 (30) do not.

Each chunk becomes `grid_h * grid_w` tokens (the 2x2 merge, the frames averaged); its start time is its first
frame's, from the source frame rate (`format_timestamp`).
"""

from __future__ import annotations

import dataclasses
import math
from typing import NamedTuple

import numpy as np

from .host_fill import run_split
from .image_prep import ResizePlan, resize_array, resize_plan
from .model_config import (
    IN_PATCH_LIMIT_EACH_FRAME,
    IN_PATCH_LIMIT_VIDEO,
    MAX_FRAMES_PER_VIDEO,
    MAX_NUM_FRAMES_EACH_VIDEO,
    MIN_CHUNK_TOKENS,
    SAMPLE_FPS,
    TEMPORAL_MERGE_KERNEL_SIZE,
    MoonViTConfig,
)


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


def chunk_timestamps(plan: VideoPlan, fps: float) -> list[str]:
    """Each chunk's start time: its first frame's, from the source frame index and rate (`format_timestamp`)."""
    return [format_timestamp(chunk[0], fps) for chunk in plan.chunks]


def video_chunks(
    frames: np.ndarray, fps: float, config: MoonViTConfig, plan: VideoPlan | None = None
) -> tuple[list[np.ndarray], list[str], VideoPlan]:
    """A video's decoded frames, uint8 RGB [N, height, width, 3] at `fps` frames a second -> its chunks, each the
    resized and padded frames of one grid, uint8 [t, H, W, 3] with t up to `TEMPORAL_MERGE_KERNEL_SIZE` and H and W
    multiples of 28; each chunk's start time (`format_timestamp`); and the plan. Each frame is resized as
    `image_prep.resize_array` resizes an image, at the per-frame limit, bit for bit, straight into its chunk's array
    and on the host pool when the video is large enough (`host_fill.run_split`).

    Without `plan`, `frames` is every source frame and the plan is made here (`plan_video`). With the `plan` of the
    source video (`plan_video` of its frame count, rate and size), `frames` is only the frames the plan samples,
    `plan.indices`, in that order: a caller that decodes the video keeps no other frame. The result is the same
    either way, timestamps included, which come from the source frame indices.

    ValueError for anything but a non-empty uint8 RGB [N, height, width, 3] array, a frame rate that is not
    positive, frames under `MIN_CHUNK_TOKENS` tokens, or frames that are not the plan's in number or size."""
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[3] != 3 or 0 in frames.shape:
        raise ValueError(
            f"expected non-empty uint8 RGB frames [N, height, width, 3], got {frames.dtype} {frames.shape}"
        )
    resize = frame_config(config)
    if plan is None:
        plan = plan_video(frames.shape[0], fps, frames.shape[2], frames.shape[1], config)
        sampled = plan.indices
    else:
        if not fps > 0:
            raise ValueError(f"a video needs a positive frame rate, got {fps} fps")
        if frames.shape[0] != len(plan.indices):
            raise ValueError(f"the plan samples {len(plan.indices)} frames, got {frames.shape[0]}")
        if resize_plan(frames.shape[2], frames.shape[1], resize) != plan.frame:
            raise ValueError(f"{frames.shape[2]}x{frames.shape[1]} frames are not the size the plan was made for")
        sampled = range(frames.shape[0])
    k = TEMPORAL_MERGE_KERNEL_SIZE
    count = len(sampled)
    frame_shape = (plan.frame.new_h + plan.frame.pad_h, plan.frame.new_w + plan.frame.pad_w, 3)
    chunks = [np.empty((min(k, count - at), *frame_shape), np.uint8) for at in range(0, count, k)]

    def work(start: int, stop: int) -> None:
        for n in range(start, stop):
            resize_array(frames[sampled[n]], resize, out=chunks[n // k][n % k])

    run_split(count, math.prod(frame_shape), work)
    return chunks, chunk_timestamps(plan, fps), plan
