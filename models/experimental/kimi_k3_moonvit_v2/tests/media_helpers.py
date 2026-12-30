# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""What the encoder service gives the media module (`service/media.py`), for `test_media.py` and
`test_media_encoder.py`: its config, a tokenizer, images and videos."""

from __future__ import annotations

import base64
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from models.common.video_info import VideoInfo

# The checkpoint's config.json as the encoder service passes it, that is the
# vision config plus the placeholder token.
MEDIA_PAD = 163605
MEDIA_CONFIG = {
    **json.loads((Path(__file__).parents[1] / "reference" / "config.json").read_text()),
    "media_placeholder_token_id": MEDIA_PAD,
}


def write_synthetic_tokenizer(directory: Path) -> dict:
    """Write a byte-only tokenizer whose named special tokens are the two slots, <|media_pad|> and
    <|media_content|>, and return the matching service config."""
    ranks = [f"{base64.b64encode(bytes([i])).decode('ascii')} {i}\n" for i in range(256)]
    (directory / "tiktoken.model").write_text("".join(ranks))
    pad = len(ranks)
    (directory / "tokenizer_config.json").write_text(
        json.dumps(
            {"added_tokens_decoder": {pad: {"content": "<|media_pad|>"}, pad + 1: {"content": "<|media_content|>"}}}
        )
    )
    return {**MEDIA_CONFIG, "media_placeholder_token_id": pad}


def video_info(num_frames: int, fps: float, width: int, height: int) -> VideoInfo:
    """What the service measures of a video and gives `KimiK3Media.plan_video`."""
    return VideoInfo(num_frames, Fraction(fps), width, height)


def video_segments(media, frames: np.ndarray, fps: float) -> list:
    """A video's segments with their items, as the service makes them: `plan_video` on the video's `VideoInfo`, then
    `prepare_video_segment` on each segment's decoded frames, here RGB `av.VideoFrame`s of `frames`
    [N, height, width, 3]."""
    import av

    segments = media.plan_video(video_info(len(frames), fps, frames.shape[2], frames.shape[1]))
    return [
        (
            segment,
            media.prepare_video_segment(
                [av.VideoFrame.from_ndarray(frames[i], format="rgb24") for i in segment.frame_indices], segment
            ),
        )
        for segment in segments
    ]


def random_array(height: int, width: int, seed: int = 0) -> np.ndarray:
    """A random uint8 RGB image, [height, width, 3], as the service hands it to the media module."""
    return np.random.default_rng(seed).integers(0, 256, (height, width, 3), dtype=np.uint8)
